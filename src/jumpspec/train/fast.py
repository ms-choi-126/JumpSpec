"""The training step's hot paths in faster, mathematically equal forms (config ``speed_opts``, default none).

    gdn_shared   the GDN state after row p: one triangular solve per 64-row stretch of the context, kept on the
                 sequence's context record and shared by every anchor that ends in it (gdn.states_at solves the
                 stretch again for every anchor). Bit-equal gradient on the 27B
    compiled     each layer of HybridLM.rows as one ``torch.compile``d function, so its small float32 steps fuse
    accept_fused the 2k sums of drv_loss.accept_dense in one compiled pass over the vocabulary
    hc_unique    jumpspec_step: each distinct accepted end of the HC fork once, with its count

``use(opts)`` switches the process; ``use(())`` restores the plain code. The plain code is not changed by this file.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from jumpspec.model import gdn as G
from jumpspec.model import hybrid as HY
from jumpspec.train import drv_loss as DRV

OPTS = ("gdn_shared", "compiled", "accept_fused", "hc_unique")
W = G.BOUNDARY
ORIG = dict(state=HY.gdn_state_at, rows=HY.HybridLM.rows, accept=DRV.accept_dense)


# ---- states
@torch.no_grad()
def solved(mod, r):
    if getattr(r, "_solved", None) is None:
        _, K, V, g, beta = mod.prepare(r.k, r.k, r.v, r.a, r.b)                    # [HV, T, ..]
        T = K.shape[1]
        n = -(-T // W)
        pad = n * W - T
        cut = lambda x: F.pad(x, (0, 0, 0, pad) if x.dim() == 3 else (0, pad)).unflatten(1, (n, W)).transpose(0, 1)   # noqa: E731
        K, V, g, beta = cut(K), cut(V), cut(g), cut(beta)                          # [n, HV, W, ..]; padded rows are identity steps
        decay, Gs = G._decays(g)
        L = (beta[..., :, None] * (K @ K.mT) * decay).tril(-1)
        eG = torch.exp(Gs)
        rhs = beta[..., None] * V - (beta * eG)[..., None] * (K @ r.bounds[:n])
        r._solved = (decay, eG, K, torch.linalg.solve_triangular(L, rhs, upper=False, unitriangular=True), n)
    return r._solved


@torch.no_grad()
def state_at(mod, r, ends):
    decay, eG, K, U, n = solved(mod, r)
    rows = ends + 1
    i, off = rows // W, rows % W
    c, t = i.clamp(max=n - 1), (off - 1).clamp(min=0)
    live = (off > 0).to(K.dtype)
    w = decay[c, :, t] * live[:, None, None]                                        # [A, HV, W]
    e = torch.where(off[:, None] > 0, eG[c, :, t], torch.ones((), dtype=eG.dtype, device=eG.device))
    S = torch.baddbmm((r.bounds[i] * e[..., None, None]).flatten(0, 1), (w[..., None] * K[c]).flatten(0, 1).mT, U[c].flatten(0, 1))
    return S.unflatten(0, w.shape[:2]), G.conv_history(r.pre, ends, mod.kern)


# ---- layers
def lin(x, w):
    y = F.linear(x, w[0])
    return y if len(w) == 1 else y + (x @ w[1].T) @ w[2].T * w[3]


def mlp(x, w, eps):
    h = HY.rms_norm(x, w[0], eps)
    return x + lin(F.silu(lin(h, w[1])) * lin(h, w[2]), w[3])


def attn_layer(x, cos, sin, kc, vc, ends, w, m, H, Hkv, D, eps):
    lead = x.shape[:-1]
    h = HY.rms_norm(x, w[0], eps)
    q, gate = lin(h, w[1]).view(*lead, H, 2 * D).chunk(2, dim=-1)
    k, v = lin(h, w[2]).view(*lead, Hkv, D), lin(h, w[3]).view(*lead, Hkv, D)
    q = HY.apply_rotary(HY.rms_norm(q, w[5], eps), cos, sin)
    k = HY.apply_rotary(HY.rms_norm(k, w[6], eps), cos, sin)
    o = HY.branch_attention(q, kc, vc, ends, k, v, D ** -0.5, None)
    x = x + lin(o.reshape(*lead, H * D) * torch.sigmoid(gate.reshape(*lead, H * D)), w[4])
    return mlp(x, m, eps)


def gdn_layer(x, S0, hist, strict, above, w, m, geo, split, eps):
    Hk, HV, Dk, Dv = geo
    lead = x.shape[:-1]
    h = HY.rms_norm(x, w[0], eps)
    pre, z = lin(h, w[1]), lin(h, w[2]).view(*lead, HV, Dv)
    a, b = F.linear(h, w[3]), F.linear(h, w[4])
    mixed = G.causal_conv(torch.cat([hist, pre], dim=1), w[5])
    kd = Hk * Dk
    f = lambda y: G.l2norm(y.reshape(*lead, Hk, Dk).float()).repeat_interleave(HV // Hk, dim=-2).transpose(-2, -3)       # noqa: E731
    Q, K = f(mixed[..., :kd]) * Dk ** -0.5, f(mixed[..., kd:2 * kd])
    V = mixed[..., 2 * kd:].reshape(*lead, HV, Dv).float().transpose(-2, -3)
    g = G.log_decay(a.float(), w[6].float(), w[7].float()).transpose(-1, -2)
    beta = torch.sigmoid(b.float()).transpose(-1, -2)
    decay = torch.exp(torch.cumsum(g[..., :, None] * strict, dim=-2).masked_fill(above, float("-inf")))
    eG = torch.exp(torch.cumsum(g, dim=-1))
    L = (beta[..., :, None] * (K @ K.mT) * decay).tril(-1)
    P = (Q @ K.mT) * decay
    rhs = beta[..., None] * V
    if not split:
        rhs = rhs - (beta * eG)[..., None] * (K @ S0)
    o = P @ torch.linalg.solve_triangular(L, rhs, upper=False, unitriangular=True)
    o = o + (Q @ S0 if split else eG[..., None] * (Q @ S0))
    y = HY.gated_rms_norm(o.transpose(-2, -3).to(x.dtype), z, w[8], eps)
    return mlp(x + lin(y.reshape(*lead, HV * Dv), w[9]), m, eps)


FN = {}


def weights(m, lora):
    p = lambda l: (l.weight, l.lora_a, l.lora_b, l.scale) if lora and isinstance(l, HY.LoRALinear) else (l.weight,)       # noqa: E731
    return p


def rows(self, x, layers, positions, ctx, *, gdn_mode, lora, collect=None, hook=None):
    # one branch (a last chunk of 1): torch.compile makes a separate program for size 1, not worth it mid-run
    if collect is not None or hook is not None or x.shape[0] == 1 or self.dtype != torch.bfloat16 and self.dtype != torch.float32:
        return ORIG["rows"](self, x, layers, positions, ctx, gdn_mode=gdn_mode, lora=lora, collect=collect, hook=hook)
    cos, sin = self.cos_sin(positions)
    eps, p = self.config.rms_norm_eps, weights(self, lora)
    for i in layers:
        l = self.layers[i]
        m = (l.post_attention_layernorm.weight, p(l.mlp.gate_proj), p(l.mlp.up_proj), p(l.mlp.down_proj))
        if l.kind == HY.ATTN:
            t = l.self_attn
            kc, vc, ends, bound = ctx.attn(i)
            w = (l.input_layernorm.weight, p(t.q_proj), p(t.k_proj), p(t.v_proj), p(t.o_proj), t.q_norm.weight, t.k_norm.weight)
            x = FN["now"]["attn"](x, cos, sin, kc[:bound], vc[:bound], ends, w, m, t.H, t.Hkv, t.D, eps)
        else:
            t = l.linear_attn
            S0, hist = ctx.gdn(i)
            w = (l.input_layernorm.weight, p(t.in_proj_qkv), p(t.in_proj_z), t.in_proj_a.weight, t.in_proj_b.weight,
                 t.conv1d.weight[:, 0, :], t.A_log, t.dt_bias, t.norm.weight, p(t.out_proj))
            strict, above = G._masks(x.shape[1], x.device)
            x = FN["now"]["gdn"](x, S0, hist.to(x.dtype), strict, above, w, m, (t.num_k_heads, t.num_v_heads, t.head_k_dim, t.head_v_dim),
                          gdn_mode == "split", eps)
    return x


# ---- accept
def max_sums(p, q, t):
    return torch.stack([torch.maximum(p, t[:, j:j + 1] * q).sum(-1) for j in range(t.shape[1])], -1), torch.minimum(p, q).sum(-1)


def accept_dense(p, q, kp, kq):
    s, first = DRV.candidate_union(kp, kq)
    px, qx = p.gather(-1, s), q.gather(-1, s)
    ok, t = DRV.accept_terms(px, qx, first)
    f, both = FN["now"]["accept"](p, q, t)
    A = torch.where(ok, px / torch.where(ok, f, torch.ones_like(f)), torch.zeros_like(px)).sum(-1)
    return A, (both - torch.where(ok, torch.minimum(px, qx), torch.zeros_like(px)).sum(-1)).clamp_min(0.0)


ENV = "JUMPSPEC_SPEED"
SETS = {"off": {"speed_opts": []}, "on": {"speed_opts": list(OPTS), "mask_chunk": 256, "propose_chunk": 512, "tail_chunk": 512},
        "nocompile": {"speed_opts": ["gdn_shared", "hc_unique"], "mask_chunk": 256,
                      "propose_chunk": 512, "tail_chunk": 512}}


def from_env(value) -> dict:
    """JUMPSPEC_SPEED: the config keys it sets. The written config stays as it is, and a resume may change them."""
    if value in (None, ""):
        return {}
    if value not in SETS:
        raise ValueError(f"{ENV} must be one of {sorted(SETS)}, not {value!r}")
    return dict(SETS[value])


def check(opts) -> tuple:
    if not isinstance(opts, (list, tuple)) or any(o not in OPTS for o in opts) or len(set(opts)) != len(opts):
        raise ValueError(f"speed_opts must be a list of distinct names of {list(OPTS)}, not {opts!r}")
    return tuple(opts)


def use(opts, compile: bool = True) -> None:
    opts = check(opts)
    compile = compile and ("compiled" in opts or "accept_fused" in opts)
    if compile not in FN:
        if compile:                                # rows, context length, grad / no grad, LoRA / none: more than the
            torch._dynamo.config.recompile_limit = max(64, torch._dynamo.config.recompile_limit)     # default 8
        c = torch.compile if compile else (lambda f: f)
        FN[compile] = dict(attn=c(attn_layer), gdn=c(gdn_layer), accept=c(max_sums))
    FN["now"] = FN[compile]
    HY.gdn_state_at = state_at if "gdn_shared" in opts else ORIG["state"]
    HY.HybridLM.rows = rows if "compiled" in opts else ORIG["rows"]
    DRV.accept_dense = accept_dense if "accept_fused" in opts else ORIG["accept"]
