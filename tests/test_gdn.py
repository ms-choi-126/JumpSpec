"""GDN arithmetic: block form and state capture against the step-by-step recurrence."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from _util import close, setup
from jumpspec.model import gdn as G


def _inputs(HV=3, T=50, Dk=4, Dv=5, lead=(), seed=0, dtype=torch.float64):
    g = torch.Generator().manual_seed(seed)
    Q = G.l2norm(torch.randn(*lead, HV, T, Dk, generator=g, dtype=dtype)) * Dk ** -0.5
    K = G.l2norm(torch.randn(*lead, HV, T, Dk, generator=g, dtype=dtype))
    V = torch.randn(*lead, HV, T, Dv, generator=g, dtype=dtype)
    gg = -torch.rand(*lead, HV, T, generator=g, dtype=dtype) * 2.0
    beta = torch.rand(*lead, HV, T, generator=g, dtype=dtype)
    S0 = torch.randn(*lead, HV, Dk, Dv, generator=g, dtype=dtype)
    return S0, Q, K, V, gg, beta


def test_block_equals_step_recurrence():
    setup()
    for T in (1, 7, 33):
        S0, Q, K, V, g, beta = _inputs(T=T, lead=(2,))
        for s0 in (None, S0):
            ref_o, ref_s = G.scan_reference(s0, Q, K, V, g, beta, keep_states=True)
            o, _ = G.block(s0, Q, K, V, g, beta)
            close(o, ref_o, 1e-11, f"reads T={T}")
            _, sf = G.block(s0, Q, K, V, g, beta, states="final")
            close(sf, ref_s[..., -1, :, :], 1e-11, "final state")
            _, sa = G.block(s0, Q, K, V, g, beta, states="all")
            close(sa, ref_s, 1e-11, "all states")


def test_block_gradients_equal_step_recurrence():
    setup()
    S0, Q, K, V, g, beta = _inputs(T=12)
    w = torch.randn(3, 12, 5, dtype=torch.float64)
    ws = torch.randn(3, 4, 5, dtype=torch.float64)
    grads = []
    for fn in ("ref", "block"):
        leaves = [t.clone().requires_grad_(True) for t in (S0, Q, K, V, g, beta)]
        if fn == "ref":
            o, s = G.scan_reference(*leaves, keep_states=True)
            s = s[..., -1, :, :]
        else:
            o, s = G.block(*leaves, states="final")
        ((o * w).sum() + (s * ws).sum()).backward()
        grads.append([t.grad for t in leaves])
    for a, b, n in zip(grads[1], grads[0], ("S0", "Q", "K", "V", "g", "beta")):
        close(a, b, 1e-10, f"grad {n}")


def test_split_reads():
    setup()
    S0, Q, K, V, g, beta = _inputs(T=16, lead=(4,))
    local, _ = G.scan_reference(None, Q, K, V, g, beta)
    ref = torch.einsum("...hkv,...htk->...htv", S0, Q) + local
    close(G.split_reads(S0, Q, K, V, g, beta), ref, 1e-11, "split reads")


def test_states_at_any_position():
    setup()
    T = 200
    _, Q, K, V, g, beta = _inputs(T=T, seed=3)
    _, states = G.scan_reference(None, Q, K, V, g, beta, keep_states=True)       # [HV, T, Dk, Dv]
    bounds = G.boundary_states(None, K, V, g, beta)
    assert bounds.shape[0] == (T + G.BOUNDARY - 1) // G.BOUNDARY + 1
    pos = torch.tensor([-1, 0, 1, 62, 63, 64, 65, 127, 128, 150, 191, 192, 199])
    got = G.states_at(bounds, K, V, g, beta, pos)
    for j, p in enumerate(pos.tolist()):
        want = torch.zeros_like(states[:, 0]) if p < 0 else states[:, p]
        close(got[j], want, 1e-11, f"state after row {p}")


def test_identity_rows_leave_state():
    setup()
    S0, Q, K, V, g, beta = _inputs(T=10)
    Kp, Vp, gp, bp = G.identity_pad(K, V, g, beta, torch.tensor(6))
    _, s_pad = G.block(S0, Q, Kp, Vp, gp, bp, states="final")
    _, s6 = G.block(S0, Q[:, :6], K[:, :6], V[:, :6], g[:, :6], beta[:, :6], states="final")
    close(s_pad, s6, 1e-12, "padded advance")


def test_causal_conv_and_history():
    setup()
    T, C, kern = 20, 6, 4
    pre = torch.randn(T, C, dtype=torch.float64)
    w = torch.randn(C, kern, dtype=torch.float64)
    seq = torch.cat([pre.new_zeros(kern - 1, C), pre])
    ref = F.silu(F.conv1d(seq.T[None], w[:, None, :], groups=C)[0].T)
    close(G.causal_conv(seq, w), ref, 1e-12, "conv")
    # rows p+1.. computed from the history ending at p equal the full conv
    for p in (-1, 0, 1, 2, 9):
        hist = G.conv_history(pre, torch.tensor([p]), kern)[0]
        part = G.causal_conv(torch.cat([hist, pre[p + 1:]]), w)
        close(part, ref[p + 1:], 1e-12, f"conv from history at {p}")


def test_log_decay_matches_softplus():
    a = torch.linspace(-30, 30, 101, dtype=torch.float64)
    A_log, dt = torch.tensor(0.3, dtype=torch.float64), torch.tensor(0.2, dtype=torch.float64)
    close(G.log_decay(a, A_log, dt), -A_log.exp() * F.softplus(a + dt), 1e-12, "log decay")


def test_rollback_equals_rerun_of_accepted_prefix():
    """Verify R = 16 rows from a committed state, accept a of them (a = 0 .. 15) plus the bonus row: picking the state
    after row a from the per-row states (and the conv window ending there) equals re-running only the accepted rows
    (the reference for any engine's GDN commit by accepted tokens)."""
    setup()
    S0, Q, K, V, g, beta = _inputs(HV=3, T=16, seed=8)
    _, states = G.block(S0, Q, K, V, g, beta, states="all")                     # [HV, 16, Dk, Dv]
    pre = torch.randn(40 + 16, 6, dtype=torch.float64)
    for a in range(16):
        _, again = G.block(S0, Q[:, :a + 1], K[:, :a + 1], V[:, :a + 1], g[:, :a + 1], beta[:, :a + 1],
                           states="final")
        close(states[:, a], again, 1e-12, f"state after accepting {a}")
        hist = G.conv_history(pre, torch.tensor([40 + a]), 4)[0]
        close(hist, pre[40 + a - 2: 40 + a + 1], 0.0, f"conv window after accepting {a}")
