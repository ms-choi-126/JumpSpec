"""The vendored Triton GDN kernels (``jumpspec.model.fla``) under the Triton interpreter (CPU) against the torch
reference of :mod:`jumpspec.model.gdn`.

Each case runs in a child process with ``TRITON_INTERPRET=1`` set before triton is imported (so the rest of the
suite is unaffected). Covered: fla's chunked forward (``context_scan``: reads, the 64-row boundary states, the final
state) and sglang's target-verify kernel (``verify_scan`` with precomputed gates, ``verify_scan_raw`` with the
in-kernel l2norm and gating), and a tiny HybridLM's context pass with the backend. Shapes are small and float32. A case the interpreter cannot run prints ``SKIP`` with
the reason and passes (the GPU smoke plan covers the compiled kernels).
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TIMEOUT = 600


def _child(case: str) -> None:
    import torch

    sys.path.insert(0, str(HERE.parent / "src"))
    sys.path.insert(0, str(HERE))
    try:
        import triton
    except Exception as e:      # no triton in this environment
        print(f"SKIP {case}: triton unavailable ({e})")
        return
    # The interpreter has no benchmarker: a multi-config autotune would try to time its configs. Keep the first
    # config of every autotuned kernel (the tiling changes the summation order only, not the arithmetic).
    original_autotune = triton.autotune

    def first_config(configs, key, **kw):
        return original_autotune(configs=list(configs)[:1], key=key, **kw)

    triton.autotune = first_config
    from _util import close
    from jumpspec.model import gdn as G
    from jumpspec.model.gdn_triton import KERNEL_VERSIONS, TritonGDN

    assert KERNEL_VERSIONS["vendored_from"] == "sglang 0.5.18"
    torch.manual_seed(0)
    gen = torch.Generator().manual_seed(1)
    be = TritonGDN()
    HV, Dk, Dv = 4, 16, 16
    if case == "context":
        for T in (150, 64, 20):
            Q = G.l2norm(torch.randn(HV, T, Dk, generator=gen)) * Dk ** -0.5
            K = G.l2norm(torch.randn(HV, T, Dk, generator=gen))
            V = torch.randn(HV, T, Dv, generator=gen)
            g = -torch.rand(HV, T, generator=gen) * 0.5
            beta = torch.rand(HV, T, generator=gen)
            ref_o, _ = G.scan_reference(None, *(t.double() for t in (Q, K, V, g, beta)))
            ref_b = G.boundary_states(None, *(t.double() for t in (K, V, g, beta)))
            o, bounds = be.context_scan(Q, K, V, g, beta)
            close(o, ref_o, 2e-4, f"context reads T={T}")
            assert bounds.shape == ref_b.shape, (bounds.shape, ref_b.shape)
            close(bounds, ref_b, 2e-4, f"boundary states T={T}")
    elif case == "verify":
        nb, R = 3, 16
        S0 = torch.randn(nb, HV, Dk, Dv, generator=gen) * 0.3
        Q = G.l2norm(torch.randn(nb, HV, R, Dk, generator=gen)) * Dk ** -0.5
        K = G.l2norm(torch.randn(nb, HV, R, Dk, generator=gen))
        V = torch.randn(nb, HV, R, Dv, generator=gen)
        g = -torch.rand(nb, HV, R, generator=gen)
        beta = torch.rand(nb, HV, R, generator=gen)
        S0_before = S0.clone()
        ref_o, ref_s = G.scan_reference(*(t.double() for t in (S0, Q, K, V, g, beta)), keep_states=True)
        o, states = be.verify_scan(S0, Q, K, V, g, beta)
        close(o, ref_o, 1e-5, "verify reads")
        close(states, ref_s, 1e-5, "verify states")
        assert torch.equal(S0, S0_before), "verify_scan modified S0"
    elif case == "verify_raw":
        nb, R, Hk = 2, 8, 2
        S0 = torch.randn(nb, HV, Dk, Dv, generator=gen) * 0.3
        q = torch.randn(nb, R, Hk, Dk, generator=gen)
        k = torch.randn(nb, R, Hk, Dk, generator=gen)
        v = torch.randn(nb, R, HV, Dv, generator=gen)
        a = torch.randn(nb, R, HV, generator=gen) * 3
        a[0, 0, 0] = 30.0                                   # the softplus threshold branch
        b = torch.randn(nb, R, HV, generator=gen)
        A_log = torch.log(torch.rand(HV, generator=gen) * 8 + 0.5)
        dt_bias = torch.rand(HV, generator=gen) * 2 - 1
        geo = G.GDNGeometry(Hk, HV, Dk, Dv)
        Qp, Kp, Vp, gp, bp = G.prepare(q.double(), k.double(), v.double(), a.double(), b.double(), A_log.double(),
                                       dt_bias.double(), geo)
        ref_o, ref_s = G.scan_reference(S0.double(), Qp, Kp, Vp, gp, bp, keep_states=True)
        o, states = be.verify_scan_raw(S0, q, k, v, a, b, A_log, dt_bias)
        close(o, ref_o, 1e-5, "raw verify reads")
        close(states, ref_s, 1e-5, "raw verify states")
    elif case == "model":
        from jumpspec.model.config import HybridConfig
        from jumpspec.model.hybrid import HybridLM

        cfg = HybridConfig.tiny()
        m = HybridLM.random(cfg, seed=4, dtype=torch.float32)
        ids = torch.randint(0, cfg.vocab_size, (130,), generator=gen)
        L = cfg.num_hidden_layers
        ref = m.context(ids, gdn_layers=cfg.gdn_layers, resid_layers=[L])
        got = m.context(ids, gdn_layers=cfg.gdn_layers, resid_layers=[L], gdn_backend=be)
        close(got.resid[L], ref.resid[L], 1e-4, "model output with the Triton GDN backend")
        for i in cfg.gdn_layers:
            close(got.gdn[i].bounds, ref.gdn[i].bounds, 1e-4, f"layer {i} boundary states")
    else:
        raise ValueError(case)
    print(f"OK {case}")


def _run(case: str) -> None:
    env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="")
    r = subprocess.run([sys.executable, str(Path(__file__).resolve()), case], env=env, capture_output=True,
                       text=True, timeout=TIMEOUT)
    out = (r.stdout + r.stderr).strip()
    if r.returncode != 0:
        raise AssertionError(f"child {case} failed:\n{out[-4000:]}")
    last = [ln for ln in r.stdout.splitlines() if ln.startswith(("OK ", "SKIP "))]
    assert last, f"child {case} printed no verdict:\n{out[-2000:]}"
    print("   ", last[-1])


def test_chunked_forward_matches_reference():
    _run("context")


def test_verify_kernel_matches_reference():
    _run("verify")


def test_verify_kernel_raw_gating_matches_reference():
    _run("verify_raw")


def test_hybrid_context_with_triton_backend():
    _run("model")


if __name__ == "__main__":
    _child(sys.argv[1])
