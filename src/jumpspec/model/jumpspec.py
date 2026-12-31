"""JumpSpec: the frozen target with the adapters that let its last k layers draft.

A drafted block is a row of mask tokens. They run only the layers from the join layer n - k on, with LoRA, and read the
target's context from its KV cache and its GDN states. Mask token m enters the join layer as

    x_m = join_state + slot_embed[m] + B (A e(bonus))

where ``join_state`` is the hidden state that enters the join layer at the row the block starts from, and e(bonus) the
target's embedding of the bonus token. Mask token m sits at position end + 1 + m and predicts the token after it. The LM
head reads its final state, and the refinement head rescores the 16 most likely tokens.

``gdn_mode`` says how the mask tokens use the GDN state after ``end``: ``"scan"`` continues the recurrence through the
block, ``"split"`` reads the state unchanged plus the block's own writes. The servers use ``"scan"``.

All initial values are drawn on the CPU from ``seed``, so they do not depend on the device.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from jumpspec.model import refinement_head as HEAD
from jumpspec.model.hybrid import (LORA_TARGETS, CaptureContext, ContextRecord, HybridLM, LoRALinear, RowContext,
                                 add_lora)

BONUS_TAG = 0x1B0
GDN_MODES = ("scan", "split")
ADAPTER_FORMAT = "jumpspec-hybrid-adapters-v2"


def bonus_seed(seed: int) -> int:
    return int(np.random.default_rng([BONUS_TAG, int(seed)]).integers(0, 2 ** 63 - 1))


class BonusProjection(nn.Module):
    """``B (A e)``: ``lora_a`` [r, H], ``lora_b`` [H, r] (``lora_b`` joins the LoRA+ group)."""

    def __init__(self, hidden: int, rank: int, dtype, device) -> None:
        super().__init__()
        self.hidden, self.rank = int(hidden), int(rank)
        self.lora_a = nn.Parameter(torch.zeros(rank, hidden, dtype=dtype, device=device))
        self.lora_b = nn.Parameter(torch.zeros(hidden, rank, dtype=dtype, device=device))

    @torch.no_grad()
    def initialize(self, seed: int) -> None:
        g = torch.Generator().manual_seed(bonus_seed(seed))
        bound = 1.0 / math.sqrt(self.hidden)
        draw = (torch.rand(self.lora_a.shape, generator=g, dtype=torch.float64) * 2.0 - 1.0) * bound
        self.lora_a.copy_(draw.to(self.lora_a.dtype))
        self.lora_b.zero_()

    def forward(self, e: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        return F.linear(F.linear(e, self.lora_a), self.lora_b)


class JumpSpec(nn.Module):
    """The drafter around a frozen :class:`HybridLM`. The last ``k`` layers draft ``block`` slots (``max_block`` slot
    embeddings), with LoRA of ``rank`` and ``alpha`` and a bonus-token projection of rank ``bonus_rank``. ``refine_head``
    holds the arguments of :func:`jumpspec.model.refinement_head.attach` (None: no head, tests only)."""

    def __init__(self, target: HybridLM, *, k: int, block: int = 15, max_block: int = 16, rank: int = 128,
                 alpha: float = 90.50966799187809, bonus_rank: int = 64, targets=LORA_TARGETS, seed: int = 20260923,
                 gdn_mode: str = "scan", refine_head: dict | None = None, adapter_dtype=None,
                 refine_head_state: dict | None = None) -> None:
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
        self.k, self.join_layer, self.n = int(k), n - int(k), n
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
        for i in range(self.join_layer, n):
            for name, m in target.layers[i].named_modules():
                leaf = name.split(".")[-1]
                if isinstance(m, nn.Linear) and leaf in self.targets:
                    a = torch.empty(self.rank, m.weight.shape[1], dtype=torch.float64)
                    nn.init.kaiming_uniform_(a, a=math.sqrt(5))
                    add_lora(m, self.rank, self.alpha, dtype=dt, lora_a=a)
                    self._lora_modules.append((f"target.layers.{i}.{name}", m))
        self.bonus_projection = BonusProjection(H, bonus_rank, dt, dev)
        self.bonus_projection.initialize(self.seed)
        self.refine_head = None
        if refine_head is not None:
            head = target.lm_head.weight
            if refine_head_state is None:
                self.refine_head = HEAD.attach(head, self.seed, refine_layer=n - 1, dtype=dt, **refine_head)
            else:
                self.refine_head = HEAD.attach_from_checkpoint(head, self.seed, refine_head_state["state"],
                                                               refine_head_state["meta"], refine_layer=n - 1, dtype=dt)

    # ---------------------------------------------------------------- parameters

    def trainable(self) -> dict[str, nn.Parameter]:
        """The trainable tensors by name, in a fixed order: slot_embed, LoRA (module order), the bonus-token projection, the
        refinement head."""
        out = {"slot_embed": self.slot_embed}
        for name, m in self._lora_modules:
            out[name + ".lora_a"] = m.lora_a
            out[name + ".lora_b"] = m.lora_b
        out["bonus_projection.lora_a"] = self.bonus_projection.lora_a
        out["bonus_projection.lora_b"] = self.bonus_projection.lora_b
        if self.refine_head is not None:
            for n_, p in self.refine_head.named_parameters():
                out["refine_head." + n_] = p
        for p in out.values():
            p.requires_grad_(True)
        return out

    # ---------------------------------------------------------------- forwards

    def bonus_vectors(self, bonus_ids: torch.Tensor) -> torch.Tensor:
        return self.bonus_projection(self.target.embed_tokens(bonus_ids))

    def mask_block(self, join_state: torch.Tensor, ends, bonus_ids: torch.Tensor, ctx: RowContext,
                   block: int | None = None) -> torch.Tensor:
        """The final residual (before the final norm) of ``nb`` blocks: ``join_state`` [nb, H], context <=
        ``ends`` (host ints, inclusive; positions ends + 1 + m), ``bonus_ids`` [nb], ``ctx`` reading the target's context
        at ``ends``. Returns [nb, block, H]."""
        B = self.block if block is None else int(block)
        t = self.target
        ends_t = torch.as_tensor(np.asarray(ends, dtype=np.int64), device=t.device)
        pos = ends_t[:, None] + 1 + torch.arange(B, device=t.device)[None, :]
        x = join_state[:, None, :].to(self.slot_embed.dtype) + self.slot_embed[:B][None]
        x = (x + self.bonus_vectors(bonus_ids)[:, None, :]).to(t.dtype)
        return t.rows(x, range(self.join_layer, self.n), pos, ctx, gdn_mode=self.gdn_mode, lora=True)

    def logits(self, pre: torch.Tensor) -> torch.Tensor:
        return self.target.logits(pre)

    @torch.no_grad()
    def verify_rows_state(self, tokens: torch.Tensor, ends, ctx: RowContext) -> torch.Tensor:
        """Target rows ``tokens`` [nb, R] at positions ends + 1 .. ends + R  through the layers before the
        join layer, without LoRA: the join-layer state of every row, [nb, R, H]."""
        t = self.target
        ends_t = torch.as_tensor(np.asarray(ends, dtype=np.int64), device=t.device)
        pos = ends_t[:, None] + 1 + torch.arange(tokens.shape[1], device=t.device)[None, :]
        return t.rows(t.embed_tokens(tokens), range(0, self.join_layer), pos, ctx, gdn_mode="scan", lora=False)

    def context(self, ids: torch.Tensor, last_rows=None, gdn_backend=None) -> ContextRecord:
        """The context that JumpSpec's rows read: K/V and GDN records of every layer, the join-layer states
        (``rec.resid[join_layer]``), the last layer's output at ``last_rows`` (teacher rows)."""
        cfg = self.target.config
        return self.target.context(ids, kv_layers=cfg.attention_layers, gdn_layers=cfg.gdn_layers,
                                   resid_layers=[self.join_layer], last_rows=last_rows, gdn_backend=gdn_backend)

    def capture(self, rec: ContextRecord, ends) -> CaptureContext:
        return CaptureContext(self.target, rec, ends)

    # ---------------------------------------------------------------- checkpoints

    def meta(self) -> dict:
        m = {"format": ADAPTER_FORMAT, "k": self.k, "join_layer": self.join_layer, "n_layers": self.n, "block": self.block,
             "max_block": self.max_block, "rank": self.rank, "alpha": self.alpha, "targets": list(self.targets),
             "bonus_rank": self.bonus_projection.rank, "gdn_mode": self.gdn_mode, "seed": self.seed}
        if self.refine_head is not None:
            m.update(self.refine_head.meta())
        return m

    def adapter_state(self) -> dict:
        out = {"meta": self.meta(),
               "params": {n: p.detach().cpu().clone() for n, p in self.trainable().items()
                          if not n.startswith("refine_head.")}}
        if self.refine_head is not None:
            out["refine_head"] = self.refine_head.checkpoint_state()
        return out


def save_adapters(model: JumpSpec, path, extra: dict | None = None) -> None:
    """``adapters.pt``: the settings, the trained tensors by name, the state of the refinement head, and ``extra``."""
    state = model.adapter_state()
    if extra:
        state["extra"] = extra
    tmp = Path(str(path) + ".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def check_format(meta: dict) -> None:
    if meta.get("format") != ADAPTER_FORMAT:
        raise ValueError(f"the checkpoint has format {meta.get('format')}, this version reads {ADAPTER_FORMAT}. "
                         "Load or export it with the version that saved it.")


def load_adapters(target: HybridLM, path, adapter_dtype=None) -> JumpSpec:
    """Rebuild a :class:`JumpSpec` around ``target`` from ``adapters.pt``."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    meta = state["meta"]
    check_format(meta)
    if meta["n_layers"] != target.n_layers:
        raise ValueError(f"{path}: trained for {meta['n_layers']} layers, target has {target.n_layers}")
    refine_head = None
    if "refine_head" in state:
        refine_head = {"state": state["refine_head"], "meta": {k: meta[k] for k in HEAD.META_KEYS}}
    model = JumpSpec(target, k=meta["k"], block=meta["block"], max_block=meta["max_block"], rank=meta["rank"],
                   alpha=meta["alpha"], bonus_rank=meta["bonus_rank"], targets=meta["targets"],
                   seed=meta["seed"], gdn_mode=meta["gdn_mode"], refine_head={} if refine_head else None,
                   adapter_dtype=adapter_dtype, refine_head_state=refine_head)
    own = {n: p for n, p in model.trainable().items() if not n.startswith("refine_head.")}
    if sorted(own) != sorted(state["params"]):
        raise KeyError(f"{path}: adapter tensors differ from the model's")
    with torch.no_grad():
        for n, p in own.items():
            if tuple(state["params"][n].shape) != tuple(p.shape):
                raise ValueError(f"{path}: {n} {tuple(state['params'][n].shape)} vs {tuple(p.shape)}")
            p.copy_(state["params"][n].to(device=p.device, dtype=p.dtype))
    return model
