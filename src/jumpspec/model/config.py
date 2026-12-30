"""Geometry of the hybrid target (HF ``qwen3_5_text``), read from a config.json, plus tiny test configs.

Qwen/Qwen3.8-27B @ 37561816e66b (``Qwen3_5ForConditionalGeneration``): 64 layers, hidden 5120, MLP 17408,
full attention at layers 3, 7, ..., 63 (24 query / 4 KV heads x 256, output gate, partial RoPE 0.25,
theta 1e7), Gated DeltaNet (GDN) everywhere else (16 key / 48 value heads x 128, conv 4), vocab 248320,
untied head. The multimodal RoPE of the checkpoint (``mrope_section`` [11, 11, 10], interleaved) reduces
to plain 1-D RoPE for text-only positions (all three axes carry the same position), which is all JumpSpec
sees. ``output_gate_type: swish`` names the GDN output gate (``RMSNormGated`` with SiLU), the same as before.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

ATTN, GDN = "attention", "gdn"
_HF_KINDS = {"full_attention": ATTN, "linear_attention": GDN}

TARGET_REPO = "Qwen/Qwen3.8-27B"
TARGET_REVISION = "37561816e66b5b9153b1b64c10968c18c1e6f4a0"


@dataclass
class HybridConfig:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    layer_types: list = field(default_factory=list)      # ATTN / GDN per layer
    num_attention_heads: int = 24
    num_key_value_heads: int = 4
    head_dim: int = 256
    partial_rotary_factor: float = 0.25
    rope_theta: float = 1e7
    rms_norm_eps: float = 1e-6
    linear_num_key_heads: int = 16
    linear_num_value_heads: int = 48
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_conv_kernel_dim: int = 4
    tie_word_embeddings: bool = False
    eos_token_ids: tuple = (248046, 248044)

    @property
    def num_hidden_layers(self) -> int:
        return len(self.layer_types)

    @property
    def rotary_dim(self) -> int:
        return int(self.head_dim * self.partial_rotary_factor)

    @property
    def gdn_layers(self) -> list[int]:
        return [i for i, t in enumerate(self.layer_types) if t == GDN]

    @property
    def attention_layers(self) -> list[int]:
        return [i for i, t in enumerate(self.layer_types) if t == ATTN]

    @property
    def conv_dim(self) -> int:
        return 2 * self.linear_num_key_heads * self.linear_key_head_dim + \
            self.linear_num_value_heads * self.linear_value_head_dim

    def to_dict(self) -> dict:
        d = asdict(self)
        d["eos_token_ids"] = list(self.eos_token_ids)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "HybridConfig":
        d = dict(d)
        d["eos_token_ids"] = tuple(d.get("eos_token_ids", (248046, 248044)))
        return cls(**d)

    @classmethod
    def from_hf(cls, hf: dict) -> "HybridConfig":
        """From an HF config dict (``Qwen3_5ForConditionalGeneration`` with ``text_config``, or a text config)."""
        t = hf.get("text_config", hf)
        if t.get("model_type") not in ("qwen3_5_text", "qwen3_5", None):
            raise ValueError(f"unsupported model_type {t.get('model_type')!r}")
        kinds = [_HF_KINDS[k] for k in t["layer_types"]]
        rope = t.get("rope_parameters") or {}
        prf = rope.get("partial_rotary_factor", t.get("partial_rotary_factor", 0.25))
        theta = rope.get("rope_theta", t.get("rope_theta", 1e7))
        if rope.get("rope_type", "default") != "default":
            raise ValueError(f"rope_type {rope.get('rope_type')!r}: only 'default' (text-only mrope) is supported")
        if t.get("hidden_act", "silu") != "silu":
            raise ValueError("only SiLU MLPs are supported")
        if t.get("attn_output_gate", True) is not True:
            raise ValueError("the attention output gate is required (Qwen3.5 family)")
        if t.get("output_gate_type", "swish") not in ("swish", "silu", None):
            raise ValueError(f"GDN output gate {t.get('output_gate_type')!r} is not SiLU")
        eos = t.get("eos_token_id", 248044)
        return cls(vocab_size=t["vocab_size"], hidden_size=t["hidden_size"], intermediate_size=t["intermediate_size"],
                   layer_types=kinds, num_attention_heads=t["num_attention_heads"],
                   num_key_value_heads=t["num_key_value_heads"], head_dim=t["head_dim"],
                   partial_rotary_factor=float(prf), rope_theta=float(theta), rms_norm_eps=float(t["rms_norm_eps"]),
                   linear_num_key_heads=t["linear_num_key_heads"], linear_num_value_heads=t["linear_num_value_heads"],
                   linear_key_head_dim=t["linear_key_head_dim"], linear_value_head_dim=t["linear_value_head_dim"],
                   linear_conv_kernel_dim=t["linear_conv_kernel_dim"],
                   tie_word_embeddings=bool(hf.get("tie_word_embeddings", t.get("tie_word_embeddings", False))),
                   eos_token_ids=(248046, eos) if isinstance(eos, int) else tuple(eos))

    @classmethod
    def from_file(cls, path) -> "HybridConfig":
        return cls.from_hf(json.loads(Path(path).read_text()))

    @classmethod
    def tiny(cls, layers: str = "ggga" * 2, *, vocab: int = 97, hidden: int = 32, inter: int = 48, heads: int = 4,
             kv_heads: int = 2, head_dim: int = 8, k_heads: int = 2, v_heads: int = 4, k_dim: int = 4, v_dim: int = 6,
             conv: int = 4, partial: float = 0.5) -> "HybridConfig":
        """A small random-weight config with the 27B's structure: ``layers`` spells the kinds, 'g' = GDN, 'a' =
        attention (default 8 layers, attention at 3 and 7, as the 27B's every fourth layer)."""
        kinds = [GDN if c == "g" else ATTN for c in layers]
        return cls(vocab_size=vocab, hidden_size=hidden, intermediate_size=inter, layer_types=kinds,
                   num_attention_heads=heads, num_key_value_heads=kv_heads, head_dim=head_dim,
                   partial_rotary_factor=partial, rope_theta=10000.0, rms_norm_eps=1e-6, linear_num_key_heads=k_heads,
                   linear_num_value_heads=v_heads, linear_key_head_dim=k_dim, linear_value_head_dim=v_dim,
                   linear_conv_kernel_dim=conv, eos_token_ids=(vocab - 1,))
