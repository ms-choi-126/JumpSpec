"""The hybrid forward against HF transformers (tiny random config), the loader, and branch rows vs the context."""

from __future__ import annotations

import contextlib

import numpy as np
import torch

from _util import close, setup
from jumpspec.model.config import HybridConfig
from jumpspec.model.hybrid import CaptureContext, HybridLM, load_hybrid, save_hf_snapshot


def _hf_model(snap):
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig
    import json

    text = json.loads((snap / "config.json").read_text())["text_config"]
    cfg = Qwen3_5TextConfig(**{k: v for k, v in text.items() if k != "model_type"})
    hf = Qwen3_5ForCausalLM(cfg).to(torch.float32).eval()
    from safetensors.torch import load_file

    sd = load_file(str(snap / "model.safetensors"))
    sd = {k.replace("model.language_model.", "model."): v.float() for k, v in sd.items()}
    missing, unexpected = hf.load_state_dict(sd, strict=False)
    assert not unexpected, unexpected
    assert all("rotary" in m for m in missing), missing
    return hf


@contextlib.contextmanager
def _fp32_as_fp64():
    """Lift transformers' explicit fp32 casts (``.float()``, ``.to(torch.float32)``) to fp64 for one call."""
    to, flt = torch.Tensor.to, torch.Tensor.float

    def to64(self, *a, **k):
        a = tuple(torch.float64 if x is torch.float32 else x for x in a)
        if k.get("dtype") is torch.float32:
            k["dtype"] = torch.float64
        return to(self, *a, **k)

    torch.Tensor.to, torch.Tensor.float = to64, lambda self, *a, **k: self.double()
    try:
        yield
    finally:
        torch.Tensor.to, torch.Tensor.float = to, flt


def test_forward_matches_transformers(tmp_path):
    setup()
    cfg = HybridConfig.tiny()
    ours = HybridLM.random(cfg, seed=1, dtype=torch.float32)
    save_hf_snapshot(ours, tmp_path)
    hf = _hf_model(tmp_path)
    ids = torch.randint(0, cfg.vocab_size, (1, 150), generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        ref = hf(input_ids=ids, use_cache=False).logits[0]
    L = cfg.num_hidden_layers
    with torch.no_grad():
        got = ours.logits(ours.context(ids[0], resid_layers=[L]).resid[L]).double()
        o64 = load_hybrid(tmp_path, dtype=torch.float64)   # the same weights, the exact (fp64) reference
        exact = o64.logits(o64.context(ids[0], resid_layers=[L]).resid[L])
    # (1) The math, version-independent: transformers' forward run fully in fp64 (its fp32 islands, the rotary block
    # and the GDN chunk rule's ``.to(float32)``, are lifted to fp64 for this call) against ours in fp64. Measured
    # 8.4e-7 under both 5.12.1 and 5.17.0 (the rest is its inv_freq, computed in fp32 at init); a real mismatch
    # (a wrong norm, gate or rotary layout) is ~1e-1.
    hf64 = _hf_model(tmp_path).double()
    with torch.no_grad(), _fp32_as_fp64():
        ref64 = hf64(input_ids=ids, use_cache=False).logits[0].double()
    scale = exact.abs().max().item()
    err64 = (ref64 - exact).abs().max().item()
    assert err64 <= 1e-5 * max(1.0, scale), f"transformers fp64 vs ours fp64: {err64:.3e} (scale {scale:.3e})"
    # (2) The fp32 forward: a fixed tolerance mistakes fp32 rounding for a mismatch (transformers versions differ in
    # where they upcast; 5.17 moves its fp32 result by ~3.7x our own fp32 error). So the bound is the measured fp32
    # noise floor, ours fp32 vs fp64: transformers' fp32 logits must sit within 5x of it from the exact ones.
    floor = max((got - exact).abs().max().item(), 1e-6)
    err_hf_exact = (ref.double() - exact).abs().max().item()
    assert floor <= 1e-3 * max(1.0, scale), f"ours fp32 vs fp64 {floor:.3e} (scale {scale:.3e})"
    assert err_hf_exact <= 5 * floor, f"transformers fp32 vs exact: {err_hf_exact:.3e} > 5 x fp32 floor {floor:.3e}"


def test_loader_roundtrip(tmp_path):
    setup()
    cfg = HybridConfig.tiny()
    ours = HybridLM.random(cfg, seed=2, dtype=torch.float32)
    save_hf_snapshot(ours, tmp_path)
    back = load_hybrid(tmp_path, dtype=torch.float32)
    for (n, a), (_, b) in zip(sorted(ours.state_dict().items()), sorted(back.state_dict().items())):
        assert torch.equal(a, b), n
    assert back.layers[0].linear_attn.A_log.dtype == torch.float32
    assert torch.equal(back.inv_freq, ours.inv_freq)


def test_branch_rows_continue_the_context():
    """Target rows run as branches from per-branch ends (scan mode) equal the full causal pass."""
    setup()
    cfg = HybridConfig.tiny()
    m = HybridLM.random(cfg, seed=3)
    T = 140
    ids = torch.randint(0, cfg.vocab_size, (T,), generator=torch.Generator().manual_seed(1))
    L = cfg.num_hidden_layers
    rec = m.context(ids, kv_layers=cfg.attention_layers, gdn_layers=cfg.gdn_layers, resid_layers=range(L + 1))
    ends = np.array([-1, 0, 5, 63, 64, 100, 120])
    R = 6
    pos = torch.as_tensor(ends)[:, None] + 1 + torch.arange(R)[None, :]
    x = m.embed_tokens(ids[pos])
    out = m.rows(x, range(L), pos, CaptureContext(m, rec, ends), gdn_mode="scan", lora=False)
    close(out, rec.resid[L][pos], 1e-10, "branch rows vs context")
    # starting mid-stack from the recorded residual
    mid = 4
    out2 = m.rows(rec.resid[mid][pos], range(mid, L), pos, CaptureContext(m, rec, ends), gdn_mode="scan", lora=False)
    close(out2, rec.resid[L][pos], 1e-10, "mid-stack branch rows")


def test_real_target_config():
    from pathlib import Path

    cfg = HybridConfig.from_file(Path(__file__).parent / "data" / "qwen38_27b_37561816_config.json")
    assert cfg.num_hidden_layers == 64 and cfg.hidden_size == 5120 and cfg.vocab_size == 248320
    assert cfg.attention_layers == list(range(3, 64, 4)) and len(cfg.gdn_layers) == 48
    assert (cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, cfg.rotary_dim) == (24, 4, 256, 64)
    assert (cfg.linear_num_key_heads, cfg.linear_num_value_heads, cfg.linear_key_head_dim) == (16, 48, 128)
    assert cfg.rope_theta == 1e7 and not cfg.tie_word_embeddings
