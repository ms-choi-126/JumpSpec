"""Naive references for the JumpSpec tests: one block at a time, explicit loops, no state capture.

The only shared pieces with the code under test are the per-row projections of a layer (q/k/v/o, GDN projections,
norms, MLP) and the causal context pass ``HybridLM.context`` (itself checked against HF transformers). Everything
the branch machinery adds (context end masks, state capture at arbitrary positions, conv history, block forms,
batching over branches and chunks) is recomputed here the slow way.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from jumpspec.model import gdn as G
from jumpspec.model.config import ATTN


def prefix_state(m, r):
    """The GDN state after the whole recorded prefix, by the step loop."""
    _, K, V, g, beta = m.prepare(r.k, r.k, r.v, r.a, r.b)
    S = K.new_zeros(K.shape[0], K.shape[-1], V.shape[-1])
    for t in range(K.shape[1]):
        S = G.step(S, K[:, t], V[:, t], torch.exp(g[:, t]), beta[:, t])
    return S


def naive_rows(target, prefix_ids: torch.Tensor, x0: torch.Tensor, layers: range, *, lora: bool, mode: str):
    """R rows (``x0`` [R, H], the residual entering ``layers[0]``) right after ``prefix_ids`` (positions len(prefix)
    + r), causal among themselves, through ``layers``. ``mode``: "scan" or "split" (GDN)."""
    cfg = target.config
    end = int(prefix_ids.shape[0]) - 1
    rec = target.context(prefix_ids, kv_layers=cfg.attention_layers, gdn_layers=cfg.gdn_layers)
    R = x0.shape[0]
    pos = end + 1 + torch.arange(R)
    cos, sin = target.cos_sin(pos)
    x = x0
    for i in layers:
        layer = target.layers[i]
        h = layer.norm1(x)
        if layer.kind == ATTN:
            at = layer.self_attn
            q, gate, k, v = at.qkv(h, cos, sin, lora)
            Kc, Vc = rec.kv[i]
            Kall, Vall = torch.cat([Kc, k]), torch.cat([Vc, v])
            rep = at.H // at.Hkv
            outs = []
            for r in range(R):
                n_keys = end + 2 + r
                kk = Kall[:n_keys].repeat_interleave(rep, dim=1)          # [n, H, D]
                vv = Vall[:n_keys].repeat_interleave(rep, dim=1)
                s = torch.einsum("hd,nhd->hn", q[r], kk) * at.scaling
                outs.append(torch.einsum("hn,nhd->hd", torch.softmax(s, -1), vv))
            mix = at.out(torch.stack(outs), gate, lora)
        else:
            m = layer.linear_attn
            pre, z, a, b = m.project(h, lora)
            r_ = rec.gdn[i]
            hist = r_.pre[max(0, end - (m.kern - 2)):]
            hist = torch.cat([hist.new_zeros(m.kern - 1 - hist.shape[0], hist.shape[1]), hist])
            seq = torch.cat([hist, pre])
            w = m.conv1d.weight                                            # [C, 1, kern]
            conv = F.silu(F.conv1d(seq.T[None], w, groups=w.shape[0])[0].T)
            qc, kc, vc = m.split(conv)
            Q, K, V, g, beta = m.prepare(qc, kc, vc, a, b)                 # [HV, R, ..]
            S0 = prefix_state(m, r_)
            S, local = S0.clone(), torch.zeros_like(S0)
            outs = []
            for r in range(R):
                if mode == "scan":
                    S = G.step(S, K[:, r], V[:, r], torch.exp(g[:, r]), beta[:, r])
                    outs.append((S.transpose(-1, -2) @ Q[:, r, :, None])[..., 0])
                else:
                    local = G.step(local, K[:, r], V[:, r], torch.exp(g[:, r]), beta[:, r])
                    outs.append(((S0 + local).transpose(-1, -2) @ Q[:, r, :, None])[..., 0])
            o = torch.stack(outs, dim=1)                                   # [HV, R, Dv]
            mix = m.finish(o.transpose(0, 1).to(h.dtype), z, lora)
        x = x + mix
        x = x + layer.mlp(layer.norm2(x), lora)
    return x


def naive_block(model, ids: torch.Tensor, end: int, join_state: torch.Tensor, bonus: int, block: int | None = None):
    """A drafted block after ``ids[:end + 1]``: x0 = join_state + slot_embed + bonus vector, from the join layer on."""
    B = model.block if block is None else block
    x0 = join_state[None, :] + model.slot_embed[:B] + model.bonus_vectors(torch.tensor([bonus]))[0][None, :]
    return naive_rows(model.target, ids[:end + 1], x0, range(model.join_layer, model.n), lora=True, mode=model.gdn_mode)


def naive_join_state(model, tokens: torch.Tensor) -> torch.Tensor:
    """the join-layer state of the last row of a plain causal pass over ``tokens``."""
    rec = model.target.context(tokens, resid_layers=[model.join_layer])
    return rec.resid[model.join_layer][-1]
