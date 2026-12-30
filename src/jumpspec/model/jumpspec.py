"""JumpSpec on the hybrid target: the frozen target plus MASK-row adapters, the late bonus, slot embeddings and R_LC.

The final recipe (``L0 = n - k``, here n = 64, k = 32): the MASK rows of a block run the target's own layers L0 .. n - 1
only, with LoRA on those rows (``LORA_TARGETS``: q/k/v/o, GDN in_proj_qkv / in_proj_z / out_proj, gate/up/down), and
read the target's context through its KV cache (attention) and its GDN state (recurrent memory). A block's rows:

    x_m = fork + slot_embed[m] + B (A e(bonus))            (the residual entering layer L0)

``fork`` is the residual entering L0 of the row the block forks from, ``e(bonus)`` the target's frozen input embedding
of the bonus token, B (A .) the late bonus (rank 64). Slot m sits at position ``end + 1 + m`` and predicts the token
after it; the context is positions <= ``end``. Its final residual (before the final norm) feeds the LM head
(backbone logits) and the R_LC head (refined scores over the backbone's top-16).

GDN mode of the MASK rows (``gdn_mode``): ``"scan"`` continues the true recurrence from the state after ``end``
through the block's rows (what a target-verify kernel computes for these rows; nothing is committed), ``"split"``
reads that state frozen plus the block's own writes from a zero memory . Training and inference
must use the same mode; the config records it.

Init order (deterministic, device independent: every draw happens on the CPU, then moves): ``torch.manual_seed(seed)``;
``slot_embed ~ N(0, 0.02)``; LoRA A per adapted projection in module order (``kaiming_uniform_(a=sqrt(5))``), B = 0;
the late bonus A from its own stream [0x1B0, seed] (U(+-1/sqrt(H))), B = 0; R_LC from its own streams
(:mod:`jumpspec.model.rlc`). Adapter checkpoint: ``adapters.pt`` (see :func:`save_adapters`).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from jumpspec.model import rlc as RLC
from jumpspec.model.hybrid import (LORA_TARGETS, CaptureContext, ContextRecord, HybridLM, LoRALinear, RowContext,
                                 add_lora)

LATE_BONUS_TAG = 0x1B0
GDN_MODES = ("scan", "split")
ADAPTER_FORMAT = "jumpspec-hybrid-adapters-v1"


def late_bonus_seed(seed: int) -> int:
    return int(np.random.default_rng([LATE_BONUS_TAG, int(seed)]).integers(0, 2 ** 63 - 1))


class LateBonus(nn.Module):
    """``B (A e)``: ``lora_a`` [r, H], ``lora_b`` [H, r] (``lora_b`` joins the LoRA+ group)."""

    def __init__(self, hidden: int, rank: int, dtype, device) -> None:
        super().__init__()
        self.hidden, self.rank = int(hidden), int(rank)
        self.lora_a = nn.Parameter(torch.zeros(rank, hidden, dtype=dtype, device=device))
        self.lora_b = nn.Parameter(torch.zeros(hidden, rank, dtype=dtype, device=device))

    @torch.no_grad()
    def initialize(self, seed: int) -> None:
        g = torch.Generator().manual_seed(late_bonus_seed(seed))
        bound = 1.0 / math.sqrt(self.hidden)
        draw = (torch.rand(self.lora_a.shape, generator=g, dtype=torch.float64) * 2.0 - 1.0) * bound
        self.lora_a.copy_(draw.to(self.lora_a.dtype))
        self.lora_b.zero_()

    def forward(self, e: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        return F.linear(F.linear(e, self.lora_a), self.lora_b)


class JumpSpec(nn.Module):
    """The drafter around a frozen :class:`HybridLM`. ``k`` late layers (L0 = n - k), ``block`` drafted slots
    (``max_block`` slot embeddings), LoRA ``rank`` / ``alpha``, late bonus ``bonus_rank``, R_LC head (``r_lc``
    kwargs for :func:`jumpspec.model.rlc.attach`; None = no head, tests only)."""

    def __init__(self, target: HybridLM, *, k: int, block: int = 15, max_block: int = 16, rank: int = 128,
                 alpha: float = 90.50966799187809, bonus_rank: int = 64, targets=LORA_TARGETS, seed: int = 20260923,
                 gdn_mode: str = "scan", r_lc: dict | None = None, adapter_dtype=None, r_lc_state: dict | None = None) -> None:
        super().__init__()
        n = target.n_layers
        if not 1 <= k <= n - 1:
            raise ValueError(f"k {k} must be in 1..{n - 1}")
        if gdn_mode not in GDN_MODES:
            raise ValueError(f"gdn_mode {gdn_mode!r} not in {GDN_MODES}")
        if not 1 <= block <= max_block:
            raise ValueError("block must be in 1..max_block")
        unknown = set(targets) - set(LORA_TARGETS)
        if unknown:
            raise ValueError(f"unknown LoRA targets {sorted(unknown)}")
        self.target = target
        for p in target.parameters():
            p.requires_grad_(False)
        self.k, self.L0, self.n = int(k), n - int(k), n
        self.block, self.max_block = int(block), int(max_block)
        self.gdn_mode, self.seed = gdn_mode, int(seed)
        self.rank, self.alpha, self.targets = int(rank), float(alpha), tuple(t for t in LORA_TARGETS if t in targets)
        dt = adapter_dtype or target.dtype
        dev, H = target.device, target.config.hidden_size
        # every draw on the CPU from the seeded global RNG, then moved (device independent)
        torch.manual_seed(self.seed)
        slot = torch.empty(max_block, H, dtype=torch.float64).normal_(0.0, 0.02)
        self.slot_embed = nn.Parameter(slot.to(device=dev, dtype=dt))
        self._lora_modules: list[tuple[str, LoRALinear]] = []
        for i in range(self.L0, n):
            for name, m in target.layers[i].named_modules():
                leaf = name.split(".")[-1]
                if isinstance(m, nn.Linear) and leaf in self.targets:
                    a = torch.empty(self.rank, m.weight.shape[1], dtype=torch.float64)
                    nn.init.kaiming_uniform_(a, a=math.sqrt(5))
                    add_lora(m, self.rank, self.alpha, dtype=dt, lora_a=a)
                    self._lora_modules.append((f"target.layers.{i}.{name}", m))
        self.late_bonus = LateBonus(H, bonus_rank, dt, dev)
        self.late_bonus.initialize(self.seed)
        self.r_lc = None
        if r_lc is not None:
            head = target.lm_head.weight
            if r_lc_state is None:
                self.r_lc = RLC.attach(head, self.seed, refine_layer=n - 1, dtype=dt, **r_lc)
            else:
                self.r_lc = RLC.attach_from_checkpoint(head, self.seed, r_lc_state["state"], r_lc_state["meta"],
                                                       refine_layer=n - 1, dtype=dt)

    # ---------------------------------------------------------------- parameters

    def trainable(self) -> dict[str, nn.Parameter]:
        """The trainable tensors by name, in a fixed order: slot_embed, LoRA (module order), late bonus, R_LC."""
        out = {"slot_embed": self.slot_embed}
        for name, m in self._lora_modules:
            out[name + ".lora_a"] = m.lora_a
            out[name + ".lora_b"] = m.lora_b
        out["late_bonus.lora_a"] = self.late_bonus.lora_a
        out["late_bonus.lora_b"] = self.late_bonus.lora_b
        if self.r_lc is not None:
            for n_, p in self.r_lc.named_parameters():
                out["r_lc." + n_] = p
        for p in out.values():
            p.requires_grad_(True)
        return out

    # ---------------------------------------------------------------- forwards

    def bonus_vectors(self, bonus_ids: torch.Tensor) -> torch.Tensor:
        return self.late_bonus(self.target.embed_tokens(bonus_ids))

    def mask_block(self, fork: torch.Tensor, ends, bonus_ids: torch.Tensor, ctx: RowContext,
                   block: int | None = None) -> torch.Tensor:
        """The final residual (before the final norm) of ``nb`` blocks: ``fork`` [nb, H] (the residual entering L0 of
        the fork row), context <= ``ends`` (host ints, inclusive; positions ends + 1 + m), ``bonus_ids`` [nb], ``ctx``
        reading the target's context at ``ends``. Returns [nb, block, H]."""
        B = self.block if block is None else int(block)
        t = self.target
        ends_t = torch.as_tensor(np.asarray(ends, dtype=np.int64), device=t.device)
        pos = ends_t[:, None] + 1 + torch.arange(B, device=t.device)[None, :]
        x = fork[:, None, :].to(self.slot_embed.dtype) + self.slot_embed[:B][None]
        x = (x + self.bonus_vectors(bonus_ids)[:, None, :]).to(t.dtype)
        return t.rows(x, range(self.L0, self.n), pos, ctx, gdn_mode=self.gdn_mode, lora=True)

    def logits(self, pre: torch.Tensor) -> torch.Tensor:
        return self.target.logits(pre)

    @torch.no_grad()
    def verify_rows_fork(self, tokens: torch.Tensor, ends, ctx: RowContext) -> torch.Tensor:
        """Target rows ``tokens`` [nb, R] at positions ends + 1 .. ends + R (frozen layers 0 .. L0 - 1, no LoRA, the true
        recurrence from the state after ``ends``): the residual entering L0 of every row, [nb, R, H]."""
        t = self.target
        ends_t = torch.as_tensor(np.asarray(ends, dtype=np.int64), device=t.device)
        pos = ends_t[:, None] + 1 + torch.arange(tokens.shape[1], device=t.device)[None, :]
        return t.rows(t.embed_tokens(tokens), range(0, self.L0), pos, ctx, gdn_mode="scan", lora=False)

    def context(self, ids: torch.Tensor, last_rows=None, gdn_backend=None) -> ContextRecord:
        """The context pass JumpSpec's rows read: K/V and GDN records of every layer, x_L0 at every position
        (``rec.resid[L0]``), the last layer's output at ``last_rows`` (teacher rows)."""
        cfg = self.target.config
        return self.target.context(ids, kv_layers=cfg.attention_layers, gdn_layers=cfg.gdn_layers,
                                   resid_layers=[self.L0], last_rows=last_rows, gdn_backend=gdn_backend)

    def capture(self, rec: ContextRecord, ends) -> CaptureContext:
        return CaptureContext(self.target, rec, ends)

    # ---------------------------------------------------------------- checkpoints

    def meta(self) -> dict:
        m = {"format": ADAPTER_FORMAT, "k": self.k, "L0": self.L0, "n_layers": self.n, "block": self.block,
             "max_block": self.max_block, "rank": self.rank, "alpha": self.alpha, "targets": list(self.targets),
             "late_bonus_rank": self.late_bonus.rank, "gdn_mode": self.gdn_mode, "seed": self.seed}
        if self.r_lc is not None:
            m.update(self.r_lc.meta())
        return m

    def adapter_state(self) -> dict:
        out = {"meta": self.meta(),
               "params": {n: p.detach().cpu().clone() for n, p in self.trainable().items()
                          if not n.startswith("r_lc.")}}
        if self.r_lc is not None:
            out["r_lc"] = self.r_lc.checkpoint_state()
        return out


def save_adapters(model: JumpSpec, path, extra: dict | None = None) -> None:
    """``adapters.pt``: meta, slot_embed / LoRA / late bonus tensors by name, R_LC's checkpoint state, ``extra``."""
    state = model.adapter_state()
    if extra:
        state["extra"] = extra
    tmp = Path(str(path) + ".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def load_adapters(target: HybridLM, path, adapter_dtype=None) -> JumpSpec:
    """Rebuild an :class:`JumpSpec` around ``target`` from ``adapters.pt`` (meta, tensors, R_LC with its saved basis)."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    meta = state["meta"]
    if meta.get("format") != ADAPTER_FORMAT:
        raise ValueError(f"{path}: not an {ADAPTER_FORMAT} checkpoint")
    if meta["n_layers"] != target.n_layers:
        raise ValueError(f"{path}: trained for {meta['n_layers']} layers, target has {target.n_layers}")
    r_lc = None
    if "r_lc" in state:
        r_lc = {"state": state["r_lc"], "meta": {k: meta[k] for k in ("r_lc_topk", "r_lc_rank", "r_lc_message",
                                                                       "r_lc_readout_init")}}
    model = JumpSpec(target, k=meta["k"], block=meta["block"], max_block=meta["max_block"], rank=meta["rank"],
                   alpha=meta["alpha"], bonus_rank=meta["late_bonus_rank"], targets=meta["targets"],
                   seed=meta["seed"], gdn_mode=meta["gdn_mode"], r_lc={} if r_lc else None,
                   adapter_dtype=adapter_dtype, r_lc_state=r_lc)
    own = {n: p for n, p in model.trainable().items() if not n.startswith("r_lc.")}
    if sorted(own) != sorted(state["params"]):
        raise KeyError(f"{path}: adapter tensors differ from the model's")
    with torch.no_grad():
        for n, p in own.items():
            if tuple(state["params"][n].shape) != tuple(p.shape):
                raise ValueError(f"{path}: {n} {tuple(state['params'][n].shape)} vs {tuple(p.shape)}")
            p.copy_(state["params"][n].to(device=p.device, dtype=p.dtype))
    return model
