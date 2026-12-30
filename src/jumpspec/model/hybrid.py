"""Our forward of the hybrid target (HF ``qwen3_5_text``: Qwen3.5 / 3.6 / 3.8) over its own weights.

Each layer computes what HF transformers' ``modeling_qwen3_5.py`` computes, in the compute dtype where HF
computes in float32 (norms, rotary angles, GDN core):

* decoder layer: ``x + mixer(input_layernorm(x))``, then ``+ mlp(post_attention_layernorm(x))`` (SwiGLU); final
  ``norm``; ``lm_head``. Every RMSNorm scales by ``(1 + weight)``; the GDN output norm by ``weight``.
* full attention: ``q_proj`` emits ``[q | gate]`` per head; per-head ``q_norm`` / ``k_norm``; partial RoPE on the
  first ``rotary_dim`` dims; GQA; output times ``sigmoid(gate)``; ``o_proj``.
* GDN: ``in_proj_qkv`` -> depthwise causal conv + SiLU -> q, k, v; ``in_proj_z`` gates the output; ``in_proj_a`` /
  ``in_proj_b`` give the decay and the delta-rule gate (:mod:`jumpspec.model.gdn`); ``RMSNormGated(o, z)``;
  ``out_proj``. ``A_log`` is held in float32 (as SGLang holds it).

Two kinds of passes, used by training and by the engine:

* :meth:`HybridLM.context` runs one sequence causally (no grad) and records what later rows read: K/V of the
  attention layers; per GDN layer the boundary states (every ``gdn.BOUNDARY`` rows), the post-conv k, v and the
  gate projections of every row (from which the state after any row is advanced: :func:`gdn.states_at`) and the
  pre-conv rows (conv history); the residual entering chosen layers; the last layer's output at chosen rows.
* :meth:`HybridLM.rows` runs ``nb`` groups ("branches") of R rows through a range of layers. Branch j's rows sit at
  ``positions[j]``; at an attention layer they read the context keys ``0 .. ends[j]`` plus their own branch's
  earlier rows (causal); at a GDN layer they start from the branch's state and conv history (:class:`RowContext`)
  and either continue the true recurrence (``gdn_mode="scan"``: target rows) or read the frozen state plus their
  own block-local writes (``gdn_mode="split"``: JumpSpec's MASK rows). ``lora=True`` turns the adapters on (MASK rows
  only; target rows never see one).

No module is shared with transformers: :func:`load_hybrid` reads the safetensors shards of the text model.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from jumpspec.model import gdn as G
from jumpspec.model.config import ATTN, GDN, HybridConfig

LORA_TARGETS_ATTN = ("q_proj", "k_proj", "v_proj", "o_proj")
LORA_TARGETS_GDN = ("in_proj_qkv", "in_proj_z", "out_proj")
LORA_TARGETS_MLP = ("gate_proj", "up_proj", "down_proj")
LORA_TARGETS = LORA_TARGETS_ATTN + LORA_TARGETS_GDN + LORA_TARGETS_MLP


# --------------------------------------------------------------------------------------------------
# Row-wise arithmetic


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """``Qwen3_5RMSNorm``: ``x * rsqrt(mean(x^2) + eps) * (1 + weight)`` in the compute dtype."""
    cdt = G.compute_dtype(x.dtype)
    h = x.to(cdt)
    h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps)
    return (h * (1.0 + weight.to(cdt))).to(x.dtype)


def gated_rms_norm(o: torch.Tensor, z: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """``Qwen3_5RMSNormGated``: the norm in the compute dtype, ``weight`` in the model dtype, then ``silu(z)``."""
    cdt = G.compute_dtype(o.dtype)
    h = o.to(cdt)
    h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps)
    h = weight * h.to(o.dtype)
    return (h * F.silu(z.to(cdt))).to(o.dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """HF's ``apply_rotary_pos_emb`` on ``x`` ``[.., heads, D]`` with ``cos``/``sin`` ``[.., rot]`` (partial RoPE)."""
    rot = cos.shape[-1]
    c, s = cos[..., None, :], sin[..., None, :]
    x_rot, x_pass = x[..., :rot], x[..., rot:]
    return torch.cat([x_rot * c + _rotate_half(x_rot) * s, x_pass], dim=-1)


def branch_attention(q, kc, vc, ends, kb, vb, scale: float, ctx_len: int | None = None) -> torch.Tensor:
    """Grouped attention of ``nb`` branches: ``q`` ``[nb, R, H, D]`` reads the context keys ``kc``/``vc``
    ``[T, Hkv, D]`` up to ``ends[j]`` (inclusive; -1 = none) and its own branch's rows ``kb``/``vb`` ``[nb, R, Hkv, D]``
    causally (row r sees rows 0..r). Scores, softmax and sums in the compute dtype; output in ``q``'s dtype.
    ``ctx_len``: only the first ``ctx_len`` context keys are read (a host bound >= max(ends) + 1; default all)."""
    nb, R, H, D = q.shape
    Hkv = kb.shape[2]
    rep = H // Hkv
    cdt = G.compute_dtype(q.dtype)
    T = (0 if kc is None else kc.shape[0]) if ctx_len is None else int(ctx_len)
    qg = q.reshape(nb, R, Hkv, rep, D).permute(0, 2, 3, 1, 4).reshape(nb, Hkv, rep * R, D).to(cdt)
    s_blk = torch.einsum("bgrd,bjgd->bgrj", qg, kb.to(cdt)) * scale             # [nb, Hkv, rep*R, R]
    row = torch.arange(rep * R, device=q.device) % R
    causal = torch.arange(R, device=q.device)[None, :] <= row[:, None]          # [rep*R, R]
    s_blk = s_blk.masked_fill(~causal, float("-inf"))
    if T > 0:
        k_ = kc[:T].to(cdt).permute(1, 0, 2)                                     # [Hkv, T, D]
        s_ctx = torch.einsum("bgrd,gtd->bgrt", qg, k_) * scale
        seen = torch.arange(T, device=q.device)[None, :] <= ends[:, None]       # [nb, T]
        s_ctx = s_ctx.masked_fill(~seen[:, None, None, :], float("-inf"))
        p = torch.softmax(torch.cat([s_ctx, s_blk], dim=-1), dim=-1)
        o = torch.einsum("bgrt,gtd->bgrd", p[..., :T], vc[:T].to(cdt).permute(1, 0, 2)) + \
            torch.einsum("bgrj,bjgd->bgrd", p[..., T:], vb.to(cdt))
    else:
        p = torch.softmax(s_blk, dim=-1)
        o = torch.einsum("bgrj,bjgd->bgrd", p, vb.to(cdt))
    return o.reshape(nb, Hkv, rep, R, D).permute(0, 3, 1, 2, 4).reshape(nb, R, H, D).to(q.dtype)


# --------------------------------------------------------------------------------------------------
# Modules (parameter names follow HF's, so a checkpoint loads by name)


class LoRALinear(nn.Linear):
    """``nn.Linear`` plus a low-rank correction ``(x A^T) B^T * scale`` used only when ``forward(x, lora=True)``
    (MASK rows). A ``[r, in]`` from ``kaiming_uniform_(a=sqrt(5))``, B ``[out, r]`` = 0, so an untrained adapter adds
    an exact zero."""

    lora_a: nn.Parameter
    lora_b: nn.Parameter
    scale: float

    def forward(self, x: torch.Tensor, lora: bool = False) -> torch.Tensor:  # type: ignore[override]
        out = F.linear(x, self.weight)
        if lora:
            out = out + (x @ self.lora_a.T) @ self.lora_b.T * self.scale
        return out


def lin(m: nn.Linear, x: torch.Tensor, lora: bool) -> torch.Tensor:
    return m(x, lora) if isinstance(m, LoRALinear) else F.linear(x, m.weight)


def add_lora(m: nn.Linear, rank: int, alpha: float, dtype=None, lora_a: torch.Tensor | None = None) -> None:
    """Turn ``m`` into a :class:`LoRALinear` in place. ``lora_a`` [rank, in]: A's initial value (default: drawn with
    ``kaiming_uniform_(a=sqrt(5))`` from the global RNG of ``m``'s device); B = 0."""
    w = m.weight
    dt = dtype or w.dtype
    if lora_a is None:
        lora_a = torch.empty(rank, w.shape[1], dtype=dt, device=w.device)
        nn.init.kaiming_uniform_(lora_a, a=math.sqrt(5))
    if tuple(lora_a.shape) != (rank, w.shape[1]):
        raise ValueError(f"lora_a shape {tuple(lora_a.shape)} != {(rank, w.shape[1])}")
    m.__class__ = LoRALinear
    m.lora_a = nn.Parameter(lora_a.to(device=w.device, dtype=dt))
    m.lora_b = nn.Parameter(torch.zeros(w.shape[0], rank, dtype=dt, device=w.device))
    m.scale = float(alpha) / float(rank)


class Norm(nn.Module):
    def __init__(self, dim: int, dtype, device, init: float = 0.0) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.full((dim,), init, dtype=dtype, device=device))


def _linear(i: int, o: int, dtype, device) -> nn.Linear:
    return nn.Linear(i, o, bias=False, dtype=dtype, device=device)


class Attention(nn.Module):
    def __init__(self, cfg: HybridConfig, dtype, device) -> None:
        super().__init__()
        H, Hkv, D, Hd = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, cfg.hidden_size
        self.q_proj = _linear(Hd, H * D * 2, dtype, device)
        self.k_proj = _linear(Hd, Hkv * D, dtype, device)
        self.v_proj = _linear(Hd, Hkv * D, dtype, device)
        self.o_proj = _linear(H * D, Hd, dtype, device)
        self.q_norm = Norm(D, dtype, device)
        self.k_norm = Norm(D, dtype, device)
        self.H, self.Hkv, self.D, self.eps = H, Hkv, D, cfg.rms_norm_eps
        self.scaling = D ** -0.5

    def qkv(self, x: torch.Tensor, cos, sin, lora: bool):
        """(q ``[.., H, D]`` normed + RoPE, gate ``[.., H * D]``, k ``[.., Hkv, D]`` normed + RoPE, v)."""
        lead = x.shape[:-1]
        q, gate = lin(self.q_proj, x, lora).view(*lead, self.H, 2 * self.D).chunk(2, dim=-1)
        k = lin(self.k_proj, x, lora).view(*lead, self.Hkv, self.D)
        v = lin(self.v_proj, x, lora).view(*lead, self.Hkv, self.D)
        q = apply_rotary(rms_norm(q, self.q_norm.weight, self.eps), cos, sin)
        k = apply_rotary(rms_norm(k, self.k_norm.weight, self.eps), cos, sin)
        return q, gate.reshape(*lead, self.H * self.D), k, v

    def out(self, o: torch.Tensor, gate: torch.Tensor, lora: bool) -> torch.Tensor:
        lead = o.shape[:-2]
        o = o.reshape(*lead, self.H * self.D) * torch.sigmoid(gate)
        return lin(self.o_proj, o, lora)


class Conv(nn.Module):
    def __init__(self, channels: int, kern: int, dtype, device) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(channels, 1, kern, dtype=dtype, device=device))


class GatedDeltaNet(nn.Module):
    def __init__(self, cfg: HybridConfig, dtype, device) -> None:
        super().__init__()
        Hd = cfg.hidden_size
        self.num_k_heads, self.num_v_heads = cfg.linear_num_key_heads, cfg.linear_num_value_heads
        self.head_k_dim, self.head_v_dim = cfg.linear_key_head_dim, cfg.linear_value_head_dim
        self.key_dim = self.num_k_heads * self.head_k_dim
        self.value_dim = self.num_v_heads * self.head_v_dim
        self.kern = cfg.linear_conv_kernel_dim
        conv_dim = 2 * self.key_dim + self.value_dim
        self.in_proj_qkv = _linear(Hd, conv_dim, dtype, device)
        self.in_proj_z = _linear(Hd, self.value_dim, dtype, device)
        self.in_proj_b = _linear(Hd, self.num_v_heads, dtype, device)
        self.in_proj_a = _linear(Hd, self.num_v_heads, dtype, device)
        self.conv1d = Conv(conv_dim, self.kern, dtype, device)
        self.register_buffer("A_log", torch.zeros(self.num_v_heads, dtype=torch.float32, device=device))
        self.dt_bias = nn.Parameter(torch.zeros(self.num_v_heads, dtype=dtype, device=device))
        self.norm = Norm(self.head_v_dim, dtype, device, init=1.0)
        self.out_proj = _linear(self.value_dim, Hd, dtype, device)
        self.eps = cfg.rms_norm_eps

    def project(self, x: torch.Tensor, lora: bool):
        """(pre-conv rows ``[.., conv_dim]``, z ``[.., HV, Dv]``, a ``[.., HV]``, b ``[.., HV]``)."""
        pre = lin(self.in_proj_qkv, x, lora)
        z = lin(self.in_proj_z, x, lora).view(*x.shape[:-1], self.num_v_heads, self.head_v_dim)
        return pre, z, F.linear(x, self.in_proj_a.weight), F.linear(x, self.in_proj_b.weight)

    def split(self, mixed: torch.Tensor):
        lead = mixed.shape[:-1]
        q = mixed[..., : self.key_dim].reshape(*lead, self.num_k_heads, self.head_k_dim)
        k = mixed[..., self.key_dim: 2 * self.key_dim].reshape(*lead, self.num_k_heads, self.head_k_dim)
        v = mixed[..., 2 * self.key_dim:].reshape(*lead, self.num_v_heads, self.head_v_dim)
        return q, k, v

    def conv(self, seq: torch.Tensor) -> torch.Tensor:
        return G.causal_conv(seq, self.conv1d.weight[:, 0, :])

    def prepare(self, q, k, v, a, b):
        return G.prepare(q, k, v, a, b, self.A_log, self.dt_bias, self)

    def finish(self, o: torch.Tensor, z: torch.Tensor, lora: bool) -> torch.Tensor:
        """``o`` ``[.., HV, Dv]`` (row-major, model dtype) -> the layer's output."""
        y = gated_rms_norm(o, z, self.norm.weight, self.eps)
        return lin(self.out_proj, y.reshape(*y.shape[:-2], self.value_dim), lora)


class MLP(nn.Module):
    def __init__(self, cfg: HybridConfig, dtype, device) -> None:
        super().__init__()
        self.gate_proj = _linear(cfg.hidden_size, cfg.intermediate_size, dtype, device)
        self.up_proj = _linear(cfg.hidden_size, cfg.intermediate_size, dtype, device)
        self.down_proj = _linear(cfg.intermediate_size, cfg.hidden_size, dtype, device)

    def forward(self, x: torch.Tensor, lora: bool = False) -> torch.Tensor:  # type: ignore[override]
        return lin(self.down_proj, F.silu(lin(self.gate_proj, x, lora)) * lin(self.up_proj, x, lora), lora)


class Layer(nn.Module):
    def __init__(self, cfg: HybridConfig, kind: str, dtype, device) -> None:
        super().__init__()
        self.kind = kind
        if kind == ATTN:
            self.self_attn = Attention(cfg, dtype, device)
        else:
            self.linear_attn = GatedDeltaNet(cfg, dtype, device)
        self.mlp = MLP(cfg, dtype, device)
        self.input_layernorm = Norm(cfg.hidden_size, dtype, device)
        self.post_attention_layernorm = Norm(cfg.hidden_size, dtype, device)
        self.eps = cfg.rms_norm_eps

    def norm1(self, x):
        return rms_norm(x, self.input_layernorm.weight, self.eps)

    def norm2(self, x):
        return rms_norm(x, self.post_attention_layernorm.weight, self.eps)


# --------------------------------------------------------------------------------------------------
# What passes record and read


@dataclass
class GDNRecord:
    """One GDN layer of a context pass: boundary states, post-conv k / v and gate projections of every row (the
    inputs :func:`gdn.states_at` advances from) and the pre-conv rows (conv history)."""

    bounds: torch.Tensor          # [ceil(T / BOUNDARY) + 1, HV, Dk, Dv] compute dtype
    k: torch.Tensor               # [T, Hk, Dk] model dtype
    v: torch.Tensor               # [T, HV, Dv]
    a: torch.Tensor               # [T, HV]
    b: torch.Tensor               # [T, HV]
    pre: torch.Tensor             # [T, conv_dim]


@dataclass
class ContextRecord:
    """What :meth:`HybridLM.context` keeps (filled for the requested layers)."""

    length: int
    kv: dict = field(default_factory=dict)          # attention layer -> (K [T, Hkv, D], V [T, Hkv, D])
    gdn: dict = field(default_factory=dict)         # GDN layer -> GDNRecord
    resid: dict = field(default_factory=dict)       # layer i -> residual entering layer i, [T, H]
    last: torch.Tensor | None = None                # the last layer's output at ``last_rows`` [n, H]


class RowContext:
    """What the rows of :meth:`HybridLM.rows` read, per layer."""

    def attn(self, i: int):
        """(K ``[T, Hkv, D]`` or None, V, ends ``[nb]`` (inclusive; device int64), host bound on max(ends) + 1)."""
        raise NotImplementedError

    def gdn(self, i: int):
        """(state ``[nb, HV, Dk, Dv]`` compute dtype, conv history ``[nb, kern - 1, conv_dim]``)."""
        raise NotImplementedError


class CaptureContext(RowContext):
    """Rows reading a context record at per-branch end positions: attention keys ``0 .. ends[j]``; at GDN layers the
    state after row ``ends[j]`` and the conv rows ending there (advanced from the record when asked)."""

    def __init__(self, model: "HybridLM", rec: ContextRecord, ends_host) -> None:
        ends_host = np.asarray(ends_host, dtype=np.int64)
        self.model, self.rec = model, rec
        self.ends = torch.as_tensor(ends_host, device=model.device)
        self.bound = int(ends_host.max()) + 1 if ends_host.size else 0
        self._gdn: dict = {}

    def attn(self, i: int):
        k, v = self.rec.kv[i]
        return k, v, self.ends, self.bound

    def gdn(self, i: int):
        if i not in self._gdn:   # computed once per layer (several forwards may read the same ends)
            self._gdn[i] = gdn_state_at(self.model.layers[i].linear_attn, self.rec.gdn[i], self.ends)
        return self._gdn[i]


def gdn_state_at(mod: GatedDeltaNet, r: GDNRecord, ends: torch.Tensor):
    """(states after rows ``ends`` ``[A, HV, Dk, Dv]``, conv histories ending there ``[A, kern - 1, C]``)."""
    with torch.no_grad():
        _, K, V, g, beta = mod.prepare(r.k, r.k, r.v, r.a, r.b)
        S = G.states_at(r.bounds, K, V, g, beta, ends)
    return S, G.conv_history(r.pre, ends, mod.kern)


def _inv_freq(cfg: HybridConfig, device) -> torch.Tensor:
    rot = cfg.rotary_dim
    return (1.0 / (cfg.rope_theta ** (torch.arange(0, rot, 2, dtype=torch.int64).to(torch.float32) / rot))).to(device)


# --------------------------------------------------------------------------------------------------
# The model


class HybridLM(nn.Module):
    """The hybrid target. Build with :func:`load_hybrid` (real weights) or :meth:`random` (tests)."""

    def __init__(self, cfg: HybridConfig, dtype=torch.bfloat16, device="cpu") -> None:
        super().__init__()
        self.config = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size, dtype=dtype, device=device)
        self.layers = nn.ModuleList(Layer(cfg, kind, dtype, device) for kind in cfg.layer_types)
        self.norm = Norm(cfg.hidden_size, dtype, device)
        self.lm_head = _linear(cfg.hidden_size, cfg.vocab_size, dtype, device)
        self.register_buffer("inv_freq", _inv_freq(cfg, device), persistent=False)

    @property
    def dtype(self) -> torch.dtype:
        return self.embed_tokens.weight.dtype

    @property
    def device(self) -> torch.device:
        return self.embed_tokens.weight.device

    @property
    def n_layers(self) -> int:
        return len(self.layers)

    def cos_sin(self, positions: torch.Tensor):
        """HF's rotary cos / sin (float32 angles; cast to the model dtype) for ``positions`` ``[..]``."""
        ang = positions.to(torch.float32)[..., None] * self.inv_freq
        emb = torch.cat([ang, ang], dim=-1)
        return emb.cos().to(self.dtype), emb.sin().to(self.dtype)

    def final_norm(self, x: torch.Tensor) -> torch.Tensor:
        return rms_norm(x, self.norm.weight, self.config.rms_norm_eps)

    def logits(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(self.final_norm(x), self.lm_head.weight)

    # ---------------------------------------------------------------- the context pass

    @torch.no_grad()
    def context(self, ids: torch.Tensor, *, kv_layers=(), gdn_layers=(), resid_layers=(), last_rows=None,
                gdn_backend=None) -> ContextRecord:
        """One causal pass over ``ids`` ``[T]`` through every layer. Records K/V of ``kv_layers``, a
        :class:`GDNRecord` of each of ``gdn_layers``, the residual entering each layer in ``resid_layers`` (``n_layers``
        = the last layer's output) and the last layer's output at ``last_rows``. ``gdn_backend`` (optional, GPU): has
        ``context_scan(Q, K, V, g, beta)`` -> (reads ``[HV, T, Dv]``, boundary states); default the block form."""
        T = int(ids.shape[0])
        rec = ContextRecord(T)
        x = self.embed_tokens(ids)
        cos, sin = self.cos_sin(torch.arange(T, device=self.device))
        kv_layers, gdn_layers, resid_layers = set(kv_layers), set(gdn_layers), set(resid_layers)
        scan = _reference_context_scan if gdn_backend is None else gdn_backend.context_scan
        for i, layer in enumerate(self.layers):
            if i in resid_layers:
                rec.resid[i] = x
            h = layer.norm1(x)
            if layer.kind == ATTN:
                at = layer.self_attn
                q, gate, k, v = at.qkv(h, cos, sin, False)
                o = causal_attention(q, k, v, at.scaling)
                mix = at.out(o, gate, False)
                if i in kv_layers:
                    rec.kv[i] = (k, v)
            else:
                m = layer.linear_attn
                pre, z, a, b = m.project(h, False)
                qc, kc, vc = m.split(m.conv(torch.cat([pre.new_zeros(m.kern - 1, pre.shape[-1]), pre])))
                o, bounds = scan(*m.prepare(qc, kc, vc, a, b))
                mix = m.finish(o.transpose(0, 1).to(h.dtype), z, False)
                if i in gdn_layers:
                    rec.gdn[i] = GDNRecord(bounds, kc, vc, a, b, pre)
            x = x + mix
            x = x + layer.mlp(layer.norm2(x))
        if self.n_layers in resid_layers:
            rec.resid[self.n_layers] = x
        if last_rows is not None:
            rec.last = x[last_rows]
        return rec

    # ---------------------------------------------------------------- branch rows

    def rows(self, x: torch.Tensor, layers: range, positions: torch.Tensor, ctx: RowContext, *, gdn_mode: str,
             lora: bool, collect: dict | None = None, hook: Callable | None = None) -> torch.Tensor:
        """``nb`` branches of R rows (``x`` ``[nb, R, H]``, the residual entering ``layers[0]``) through ``layers``.
        ``positions`` ``[nb, R]`` (RoPE). ``gdn_mode`` "scan" (target rows) or "split" (MASK rows). ``collect``
        (optional dict) receives ``("kv", i)`` = (k, v) of the rows at attention layers, ``("gdn", i)`` = (states
        after every row ``[nb, HV, R, Dk, Dv]``, pre-conv rows ``[nb, R, C]``) at GDN layers (scan mode), and
        ``("resid", i)`` for i in ``collect["resid_layers"]``. ``hook(i, x)`` may replace the residual entering layer
        i (the late bonus). Returns the residual after the last layer."""
        if gdn_mode not in ("scan", "split"):
            raise ValueError(f"gdn_mode {gdn_mode!r}")
        cos, sin = self.cos_sin(positions)
        want = set(collect.get("resid_layers", ())) if collect is not None else set()
        for i in layers:
            if hook is not None:
                x = hook(i, x)
            if i in want:
                collect[("resid", i)] = x
            layer = self.layers[i]
            h = layer.norm1(x)
            if layer.kind == ATTN:
                at = layer.self_attn
                q, gate, k, v = at.qkv(h, cos, sin, lora)
                kc, vc, ends, bound = ctx.attn(i)
                o = branch_attention(q, kc, vc, ends, k, v, at.scaling, bound)
                mix = at.out(o, gate, lora)
                if collect is not None:
                    collect[("kv", i)] = (k, v)
            else:
                m = layer.linear_attn
                pre, z, a, b = m.project(h, lora)
                S0, hist = ctx.gdn(i)
                qc, kc, vc = m.split(m.conv(torch.cat([hist.to(pre.dtype), pre], dim=1)))
                Q, K, V, g, beta = m.prepare(qc, kc, vc, a, b)
                if gdn_mode == "split":
                    o = G.split_reads(S0, Q, K, V, g, beta)
                else:
                    o, states = G.block(S0, Q, K, V, g, beta, states="all" if collect is not None else "none")
                    if collect is not None:
                        collect[("gdn", i)] = (states, pre)
                mix = m.finish(o.transpose(-2, -3).to(h.dtype), z, lora)
            x = x + mix
            x = x + layer.mlp(layer.norm2(x), lora)
        if layers.stop in want:
            collect[("resid", layers.stop)] = x
        return x

    # ---------------------------------------------------------------- construction

    @classmethod
    def random(cls, cfg: HybridConfig, seed: int = 0, dtype=torch.float64, device="cpu") -> "HybridLM":
        """Random weights for tests (deterministic in ``seed``), gates and decays in a realistic range."""
        model = cls(cfg, dtype=dtype, device=device)
        g = torch.Generator().manual_seed(seed)

        def rnd(shape, s):
            return (torch.randn(shape, generator=g, dtype=torch.float64) * s).to(dtype)

        with torch.no_grad():
            for name, p in model.named_parameters():
                if name.endswith("dt_bias"):
                    p.copy_((torch.rand(p.shape, generator=g, dtype=torch.float64) * 2 - 1).to(dtype))
                elif name.endswith("linear_attn.norm.weight"):
                    p.copy_(1.0 + rnd(p.shape, 0.1))
                elif name.endswith("norm.weight"):
                    p.copy_(rnd(p.shape, 0.1))
                elif name.endswith("conv1d.weight"):
                    p.copy_(rnd(p.shape, 0.5))
                elif name.endswith("embed_tokens.weight"):
                    p.copy_(rnd(p.shape, 1.0))
                else:
                    p.copy_(rnd(p.shape, 1.0 / math.sqrt(p.shape[-1])))
            for layer in model.layers:
                if layer.kind == GDN:
                    m = layer.linear_attn
                    m.A_log.copy_(torch.log(torch.rand(m.A_log.shape, generator=g, dtype=torch.float64) * 8 + 0.5))
        for p in model.parameters():
            p.requires_grad_(False)
        return model


def causal_attention(q, k, v, scale: float) -> torch.Tensor:
    """Causal GQA attention of one sequence, ``q`` ``[T, H, D]``, ``k``/``v`` ``[T, Hkv, D]`` (torch SDPA)."""
    rep = q.shape[1] // k.shape[1]
    kk = k.repeat_interleave(rep, dim=1) if rep > 1 else k
    vv = v.repeat_interleave(rep, dim=1) if rep > 1 else v
    o = F.scaled_dot_product_attention(q.transpose(0, 1)[None], kk.transpose(0, 1)[None], vv.transpose(0, 1)[None],
                                       is_causal=True, scale=scale)
    return o[0].transpose(0, 1)


def _reference_context_scan(Q, K, V, g, beta):
    """Reads of every row and the boundary states, by the block form over sequential chunks of ``gdn.BOUNDARY``."""
    HV, T, _ = Q.shape
    S = Q.new_zeros(HV, Q.shape[-1], V.shape[-1])
    outs, bounds = [], [S]
    for lo in range(0, T, G.BOUNDARY):
        hi = min(lo + G.BOUNDARY, T)
        o, S = G.block(S, Q[:, lo:hi], K[:, lo:hi], V[:, lo:hi], g[:, lo:hi], beta[:, lo:hi], states="final")
        outs.append(o)
        bounds.append(S)
    o = torch.cat(outs, dim=1) if outs else Q.new_zeros(HV, 0, V.shape[-1])
    return o, torch.stack(bounds)


# --------------------------------------------------------------------------------------------------
# Checkpoint I/O


def _target_name(key: str) -> str | None:
    if key == "lm_head.weight":
        return key
    if key.startswith("model.visual.") or key.startswith("mtp."):
        return None
    for p in ("model.language_model.", "model."):
        if key.startswith(p):
            return key[len(p):]
    return None


def load_hybrid(snapshot, dtype=torch.bfloat16, device="cpu") -> HybridLM:
    """The text model of a Qwen3.5-family snapshot (config.json + ``*.safetensors``), weights by name, frozen. The
    vision tower and the MTP layer are skipped; ``A_log`` is held in float32. Refuses a missing tensor."""
    from safetensors import safe_open

    snap = Path(snapshot)
    cfg = HybridConfig.from_file(snap / "config.json")
    model = HybridLM(cfg, dtype=dtype, device="meta")
    own = set(model.state_dict().keys())
    seen: dict[str, torch.Tensor] = {}
    files = sorted(snap.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"no *.safetensors under {snap}")
    dev = torch.device(device)
    for f in files:
        with safe_open(str(f), framework="pt", device=str(dev) if dev.type != "cpu" else "cpu") as fh:
            for key in fh.keys():
                name = _target_name(key)
                if name is None or name not in own:
                    continue
                want = torch.float32 if name.endswith("A_log") else dtype
                seen[name] = fh.get_tensor(key).to(device=dev, dtype=want)
    if cfg.tie_word_embeddings and "lm_head.weight" not in seen and "embed_tokens.weight" in seen:
        seen["lm_head.weight"] = seen["embed_tokens.weight"]
    missing = sorted(own - set(seen))
    if missing:
        raise KeyError(f"{snap}: {len(missing)} missing tensors, e.g. {missing[:5]}")
    model.load_state_dict(seen, strict=True, assign=True)
    model.inv_freq = _inv_freq(cfg, dev)
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def save_hf_snapshot(model: HybridLM, out_dir) -> None:
    """Write ``model`` as an HF-layout snapshot (config.json + one safetensors file); used by the loader tests."""
    from safetensors.torch import save_file

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg = model.config
    text = {"model_type": "qwen3_5_text", "vocab_size": cfg.vocab_size, "hidden_size": cfg.hidden_size,
            "intermediate_size": cfg.intermediate_size,
            "layer_types": ["full_attention" if k == ATTN else "linear_attention" for k in cfg.layer_types],
            "num_attention_heads": cfg.num_attention_heads, "num_key_value_heads": cfg.num_key_value_heads,
            "head_dim": cfg.head_dim, "rms_norm_eps": cfg.rms_norm_eps, "hidden_act": "silu",
            "attn_output_gate": True,
            "rope_parameters": {"rope_type": "default", "rope_theta": cfg.rope_theta,
                                "partial_rotary_factor": cfg.partial_rotary_factor},
            "linear_num_key_heads": cfg.linear_num_key_heads, "linear_num_value_heads": cfg.linear_num_value_heads,
            "linear_key_head_dim": cfg.linear_key_head_dim, "linear_value_head_dim": cfg.linear_value_head_dim,
            "linear_conv_kernel_dim": cfg.linear_conv_kernel_dim, "num_hidden_layers": cfg.num_hidden_layers,
            "max_position_embeddings": 8192, "eos_token_id": list(cfg.eos_token_ids), "tie_word_embeddings": False}
    (out / "config.json").write_text(json.dumps({"architectures": ["Qwen3_5ForConditionalGeneration"],
                                                 "model_type": "qwen3_5", "text_config": text,
                                                 "tie_word_embeddings": False}, indent=1))
    state = {}
    for n, t in model.state_dict().items():
        state[n if n == "lm_head.weight" else "model.language_model." + n] = t.detach().contiguous().clone()
    save_file(state, str(out / "model.safetensors"))
