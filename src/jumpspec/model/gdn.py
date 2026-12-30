"""Gated DeltaNet (GDN) arithmetic: the step recurrence (reference), its closed block form, and state capture.

Per value head, with state ``S`` ``[Dk, Dv]`` (the "math layout"; the Triton kernels store ``[Dv, Dk]``):

    S <- alpha S                 alpha = exp(g),  g = -exp(A_log) softplus(a + dt_bias)   (log-decay, <= 0)
    u <- beta (v - S^T k)        beta = sigmoid(b)
    S <- S + k u^T
    o <- S^T q                   read after the update

with q, k l2-normalized (``x / sqrt(sum x^2 + 1e-6)``), q scaled by ``Dk ** -0.5``, and value head h reading
key head ``h // (HV / Hk)``. Everything is computed in ``compute_dtype`` (float32 for bf16 / float32 models,
float64 for float64 models), as HF's torch path, the fla kernels and the verify kernel do.

Block form (the chunkwise delta rule of Yang et al., applied to one block of C rows; ``G_t = g_1 + .. + g_t``):

    S_t = e^{G_t} S_0 + sum_{r <= t} e^{G_t - G_r} k_r u_r^T
    L[t, r] = beta_t e^{G_t - G_r} (k_t . k_r)  (r < t),   P[t, r] = e^{G_t - G_r} (q_t . k_r)  (r <= t)
    U = (I + L)^{-1} [diag(beta) V - diag(beta e^G) K S_0]
    O = diag(e^G) Q S_0 + P U

One unit-lower-triangular solve per (row group, head) and a few batched matmuls, differentiable, no per-step
state. ``e^{G_t - G_r}`` is formed from segment sums (never a difference of two long cumulative sums), and the
entries above the diagonal are ``-inf`` before the ``exp`` (exact zeros, zero gradient).

Identity rows. A row with ``g = 0`` and ``beta = 0`` leaves the state unchanged (alpha = 1, u = 0), so a group
of rows can be padded to a common length: :func:`advance_rows` uses this to advance many states by different
numbers of rows in one batched call (the state capture of the context pass and the late-view memory at the
endpoint e).

JumpSpec's two uses (``mode``):

* ``"scan"``: rows that are target rows (the context pass, the tail verify rows of training, decode's verify
  rows): the true recurrence from the given state.
* ``"split"``: MASK rows (the 27B convention, ``mask_mode: split``): the frozen state is read, never written,
  plus the block's own writes from a zero memory: ``o_t = S_0^T q_t + S_blk,t^T q_t``, causal in the block.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

SOFTPLUS_THRESHOLD = 20.0
BOUNDARY = 64            # context-pass state capture: states kept every BOUNDARY rows, the rest advanced from there


def compute_dtype(dtype: torch.dtype) -> torch.dtype:
    return torch.promote_types(dtype, torch.float32)


def l2norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + eps)


def log_decay(a: torch.Tensor, A_log: torch.Tensor, dt_bias: torch.Tensor) -> torch.Tensor:
    """``g = -exp(A_log) * softplus(a + dt_bias)`` with the kernels' threshold (x above 20 is used as is). The
    argument of ``exp`` is clamped so the unused branch stays finite (no NaN gradient)."""
    x = a + dt_bias
    safe = torch.clamp(x, max=SOFTPLUS_THRESHOLD)
    sp = torch.where(x <= SOFTPLUS_THRESHOLD, torch.log1p(torch.exp(safe)), x)
    return -torch.exp(A_log) * sp


class GDNGeometry:
    """The head geometry of one GDN layer (duck-typed by the arithmetic below)."""

    def __init__(self, k_heads: int, v_heads: int, k_dim: int, v_dim: int) -> None:
        self.num_k_heads, self.num_v_heads, self.head_k_dim, self.head_v_dim = k_heads, v_heads, k_dim, v_dim


def prepare(q, k, v, a, b, A_log, dt_bias, geo):
    """Raw post-conv ``q``, ``k`` ``[.., C, Hk, Dk]``, ``v`` ``[.., C, HV, Dv]``, gate projections ``a``, ``b``
    ``[.., C, HV]`` -> heads-first ``Q``, ``K`` ``[.., HV, C, Dk]``, ``V`` ``[.., HV, C, Dv]``, ``g``, ``beta``
    ``[.., HV, C]`` in the compute dtype."""
    cdt = compute_dtype(v.dtype)
    rep = geo.num_v_heads // geo.num_k_heads
    qn = l2norm(q.to(cdt)) * geo.head_k_dim ** -0.5
    kn = l2norm(k.to(cdt))
    if rep > 1:
        qn, kn = qn.repeat_interleave(rep, dim=-2), kn.repeat_interleave(rep, dim=-2)
    g = log_decay(a.to(cdt), A_log.to(cdt), dt_bias.to(cdt))
    beta = torch.sigmoid(b.to(cdt))
    return qn.transpose(-2, -3), kn.transpose(-2, -3), v.to(cdt).transpose(-2, -3), g.transpose(-1, -2), \
        beta.transpose(-1, -2)


# --------------------------------------------------------------------------------------------------
# Reference: the step recurrence


def step(S: torch.Tensor, k: torch.Tensor, v: torch.Tensor, alpha: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
    """One delta-rule step on ``S`` ``[.., Dk, Dv]`` with ``k`` ``[.., Dk]``, ``v`` ``[.., Dv]``, scalars ``[..]``."""
    S = S * alpha[..., None, None]
    pred = (S.transpose(-1, -2) @ k[..., None])[..., 0]
    u = beta[..., None] * (v - pred)
    return S + k[..., :, None] * u[..., None, :]


def scan_reference(S0, Q, K, V, g, beta, keep_states: bool = False):
    """The step loop over C rows (heads-first inputs as :func:`prepare` returns). ``S0`` ``[.., HV, Dk, Dv]`` or None
    (zero). Returns (reads ``[.., HV, C, Dv]``, states ``[.., HV, C, Dk, Dv]`` after each row or None)."""
    lead = Q.shape[:-2]
    S = Q.new_zeros(*lead, Q.shape[-1], V.shape[-1]) if S0 is None else S0.to(Q.dtype)
    reads, states = [], []
    for t in range(Q.shape[-2]):
        S = step(S, K[..., t, :], V[..., t, :], torch.exp(g[..., t]), beta[..., t])
        reads.append((S.transpose(-1, -2) @ Q[..., t, :, None])[..., 0])
        if keep_states:
            states.append(S)
    o = torch.stack(reads, dim=-2) if reads else Q.new_zeros(*lead, 0, V.shape[-1])
    return o, (torch.stack(states, dim=-3) if keep_states and states else None)


# --------------------------------------------------------------------------------------------------
# The block form


_MASKS: dict = {}


def _masks(C: int, device):
    key = (C, str(device))
    if key not in _MASKS:
        i = torch.arange(C, device=device)
        _MASKS[key] = (i[:, None] > i[None, :], i[None, :] > i[:, None])
    return _MASKS[key]


def _decays(g: torch.Tensor):
    """(``decay`` ``[.., C, C]`` = e^{G_t - G_r} for r <= t, 0 above; ``G`` ``[.., C]``)."""
    C = g.shape[-1]
    strict, above = _masks(C, g.device)
    seg = torch.cumsum(g[..., :, None] * strict, dim=-2)          # [t, r] = sum_{r < j <= t} g_j
    return torch.exp(seg.masked_fill(above, float("-inf"))), torch.cumsum(g, dim=-1)


def block(S0, Q, K, V, g, beta, *, states: str = "none"):
    """The block form of :func:`scan_reference` (same inputs). ``states``: "none", "final" (the state after the last
    row, ``[.., HV, Dk, Dv]``) or "all" (after every row, ``[.., HV, C, Dk, Dv]``). Returns (reads, states or None).
    Differentiable in every input; ``S0`` None is the zero memory (split's block-local part)."""
    C = Q.shape[-2]
    if C == 0:
        out = Q.new_zeros(*Q.shape[:-1], V.shape[-1])
        if states == "none":
            return out, None
        Z = Q.new_zeros(*Q.shape[:-2], Q.shape[-1], V.shape[-1]) if S0 is None else S0.to(Q.dtype)
        return out, (Z if states == "final" else Z.new_zeros(*Z.shape[:-2], 0, *Z.shape[-2:]))
    decay, G = _decays(g)
    L = (beta[..., :, None] * (K @ K.mT) * decay).tril(-1)
    P = (Q @ K.mT) * decay
    rhs = beta[..., None] * V
    eG = torch.exp(G)
    if S0 is not None:
        S0c = S0.to(Q.dtype)
        rhs = rhs - (beta * eG)[..., None] * (K @ S0c)
    U = torch.linalg.solve_triangular(L, rhs, upper=False, unitriangular=True)
    out = P @ U
    if S0 is not None:
        out = out + eG[..., None] * (Q @ S0c)
    if states == "none":
        return out, None
    base = 0 if S0 is None else S0c
    if states == "final":
        w = (decay[..., -1, :])[..., None] * K                      # e^{G_C - G_r} k_r   [.., C, Dk]
        S = w.mT @ U
        return out, S + (eG[..., -1, None, None] * base if S0 is not None else 0)
    # all: S_t = e^{G_t} S0 + sum_r decay[t, r] k_r u_r^T
    S = torch.einsum("...tr,...rk,...rv->...tkv", decay, K, U)
    if S0 is not None:
        S = S + eG[..., :, None, None] * base[..., None, :, :]
    return out, S


def split_reads(S0, Q, K, V, g, beta) -> torch.Tensor:
    """MASK rows in split mode: ``S0^T q_t`` (the frozen memory, never written) plus the block's own causal writes
    from a zero memory."""
    local, _ = block(None, Q, K, V, g, beta)
    return Q @ S0.to(Q.dtype) + local


def identity_pad(K, V, g, beta, n: torch.Tensor):
    """Rows at index >= ``n`` (``[..]`` per group, broadcast over heads) become identity steps (k = v = 0,
    g = 0, beta = 0)."""
    C = g.shape[-1]
    live = torch.arange(C, device=g.device) < n[..., None, None]          # [.., 1, C]
    return (K * live[..., None], V * live[..., None], torch.where(live, g, torch.zeros_like(g)),
            torch.where(live, beta, torch.zeros_like(beta)))


# --------------------------------------------------------------------------------------------------
# Context-pass state capture: boundary states plus a short advance


def boundary_states(S0, K, V, g, beta, every: int = BOUNDARY) -> torch.Tensor:
    """States after rows 0, every, 2 every, ... (index i = after i * every rows; index 0 = ``S0`` or zero) of one
    sequence (heads-first ``[HV, T, ..]`` inputs, no leading batch). Sequential blocks of ``every`` rows in the
    block form. Returns ``[ceil(T / every) + 1, HV, Dk, Dv]`` (the last entry is the state after all T rows)."""
    HV, T, Dk = K.shape
    S = K.new_zeros(HV, Dk, V.shape[-1]) if S0 is None else S0.to(K.dtype)
    out = [S]
    for lo in range(0, T, every):
        hi = min(lo + every, T)
        Qb = K[:, lo:hi]            # reads are not needed; any Q of the right shape
        _, S = block(S, Qb, K[:, lo:hi], V[:, lo:hi], g[:, lo:hi], beta[:, lo:hi], states="final")
        out.append(S)
    return torch.stack(out)


def advance_rows(S: torch.Tensor, K, V, g, beta, start: torch.Tensor, n: torch.Tensor, width: int) -> torch.Tensor:
    """For each group j: ``S[j]`` advanced over the ``n[j]`` rows ``start[j] .. start[j] + n[j] - 1`` of one
    sequence (heads-first ``[HV, T, ..]`` inputs), ``n[j] <= width``. Rows past ``n[j]`` (or past T) are identity
    steps. Returns ``[A, HV, Dk, Dv]``."""
    HV, T, Dk = K.shape
    idx = start[:, None] + torch.arange(width, device=K.device)[None, :]           # [A, W]
    safe = idx.clamp(max=max(T - 1, 0))
    Kr, Vr = K[:, safe].transpose(0, 1), V[:, safe].transpose(0, 1)                # [A, HV, W, ..]
    gr, br = g[:, safe].transpose(0, 1), beta[:, safe].transpose(0, 1)             # [A, HV, W]
    Kr, Vr, gr, br = identity_pad(Kr, Vr, gr, br, n)
    _, out = block(S, Kr, Kr, Vr, gr, br, states="final")
    return out


def states_at(bounds: torch.Tensor, K, V, g, beta, positions: torch.Tensor, every: int = BOUNDARY) -> torch.Tensor:
    """The state after row ``p`` (inclusive; p = -1 is the start state) for every ``p`` in ``positions`` ``[A]``, from
    :func:`boundary_states` ``bounds``: the nearest boundary at or below p + 1, then at most ``every - 1`` rows."""
    n_rows = positions + 1
    i = n_rows // every
    start = i * every
    return advance_rows(bounds[i], K, V, g, beta, start, n_rows - start, every)


def conv_history(pre: torch.Tensor, positions: torch.Tensor, kern: int) -> torch.Tensor:
    """The ``kern - 1`` pre-conv rows ending at each position (inclusive), zero before row 0: ``pre`` ``[T, C]`` ->
    ``[A, kern - 1, C]``."""
    idx = positions[:, None] - (kern - 2) + torch.arange(kern - 1, device=pre.device)[None, :]
    rows = pre[idx.clamp(min=0)]
    return torch.where((idx >= 0)[..., None], rows, torch.zeros((), dtype=pre.dtype, device=pre.device))


def causal_conv(seq: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Depthwise causal conv + SiLU over ``seq`` ``[.., L + kern - 1, C]`` (history first), ``weight`` ``[C, kern]``;
    returns ``[.., L, C]`` in ``seq``'s dtype. Taps summed in a fixed order (row results do not depend on how many
    rows run together)."""
    kern = weight.shape[-1]
    n = seq.shape[-2] - kern + 1
    cdt = compute_dtype(seq.dtype)
    s, w = seq.to(cdt), weight.to(cdt)
    acc = s[..., 0:n, :] * w[:, 0]
    for t in range(1, kern):
        acc = acc + s[..., t:t + n, :] * w[:, t]
    return F.silu(acc).to(seq.dtype)
