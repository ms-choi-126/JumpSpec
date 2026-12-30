"""One training sequence of the final recipe on the hybrid target: LC-b ("draft tail") + HC fork + R_LC + DRV.

The committed block starts at the true round endpoint, for L0 = n - k (the MASK rows run only the late layers,
so the lower MASK view is empty). Per sequence ``ids`` (prompt_len P, length T):

1. Anchors: ``A`` round starts u, uniform over the valid anchors (the step's child seed). u = P - 1 is a start round.
2. Context pass (no grad): the target over ``ids``; it records K/V and GDN state inputs of every layer, x_L0 (the
   residual entering L0) at every position, and the last layer's output at every row u + 1 .. u + V + block (the
   teacher's candidate rows).
3. Proposer (no grad, current weights): for u > P - 1 the block at anchor u - 1 (fork x_L0[u - 1], context <= u - 1,
   positions u + m, bonus ids[u]); drafts d_1 .. d_V = the backbone argmax of its slots. a = the leading matches
   d_j == ids[u + j]; e = u + a. Start rounds: a = 0, e = u.
4. Verify rows (no grad, no adapters): d_1 .. d_V at positions u + 1 .. u + V through the frozen layers 0 .. L0 - 1,
   context <= u, causal among themselves, GDN recurrence from the state after u. The committed block forks from the
   last row (u + V): its x_L0. Start rounds fork from x_L0[u].
5. Committed block (grad), in chunks of ``mask_chunk`` anchors: fork + slot_embed + bonus B(A e(ids[e + 1])), layers
   L0 .. n - 1 with LoRA, positions e + 1 + m, context <= e (attention keys and the GDN state after e). Labels
   ids[e + 2 + m]; teacher = the target's logits at rows e + 1 + m (context pass); senders ids[e + 1 + m]. DRV loss
   (backbone + R_LC refined terms) with the ``drv_norm`` normaliser.
6. HC fork (grad): the same block with fork x_L0[e] (context pass), the same labels / teacher / senders, its own
   normaliser ``drv_norm_hc``, weight ``hc_fork_weight``.

Every chunk's loss SUM is backpropagated into the same gradient (``after_backward`` moves it into the masters); the
trainer scales the step's gradient by 1 /  the committed block's valid-slot count over all ranks.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from jumpspec.model.jumpspec import JumpSpec
from jumpspec.train import drv_loss as DRV
from jumpspec.train.data import IGNORE, block_labels, check_anchors, sample_anchors

N_LC = 4 + 16   # late-commit counters: rounds, start rounds, sum of a, sum of a^2, then the histogram of a (0 .. 15)


@dataclass
class StepConfig:
    block: int = 15
    anchors: int = 512
    mask_chunk: int = 64
    propose_chunk: int = 128
    tail_chunk: int = 128
    hc_forks: int = 1
    hc_fork_weight: float = 1.0
    pi: tuple = (0.5, 0.5)
    accept_topk: int = 16
    refine_weight: float = 2.262235
    mass_threshold: float = 1e-4
    hc_unique: bool = False          # speed_opts hc_unique: each distinct end e of the HC fork once, counted

    @classmethod
    def from_cfg(cls, cfg: dict) -> "StepConfig":
        return cls(block=int(cfg["block"]), anchors=int(cfg["anchors"]), mask_chunk=int(cfg["mask_chunk"]),
                   propose_chunk=int(cfg.get("propose_chunk", 128)), tail_chunk=int(cfg.get("tail_chunk", 128)),
                   hc_forks=int(cfg.get("hc_forks", 1)), hc_fork_weight=float(cfg.get("hc_fork_weight", 1.0)),
                   pi=tuple(cfg.get("drv_temperature_mix", (0.5, 0.5))),
                   accept_topk=int(cfg.get("drv_accept_topk", 16)),
                   refine_weight=float(cfg.get("r_lc_refine_weight", 2.262235)),
                   mass_threshold=float(cfg.get("r_lc_mass_threshold", 1e-4)),
                   hc_unique="hc_unique" in cfg.get("speed_opts", ()))


@dataclass
class SeqOut:
    stats: DRV.BlockStats
    sums: torch.Tensor
    hc_stats: DRV.BlockStats | None
    hc_sums: torch.Tensor | None
    lc: np.ndarray
    plan: dict = field(default_factory=dict)      # u, a, e, drafts (host), for tests and logs


def accepted(drafts: np.ndarray, ids: np.ndarray, starts: np.ndarray) -> np.ndarray:
    d = np.asarray(drafts, dtype=np.int64)
    pos = np.asarray(starts, dtype=np.int64)[:, None] + 1 + np.arange(d.shape[1], dtype=np.int64)[None, :]
    return np.cumprod(d == ids[pos], axis=1).sum(axis=1).astype(np.int64)


def _chunks(n: int, size: int):
    return [slice(i, min(i + size, n)) for i in range(0, n, max(1, size))]


def lc_counters(a: np.ndarray, start: np.ndarray, block: int) -> np.ndarray:
    out = np.zeros(N_LC, dtype=np.float64)
    out[0], out[1], out[2], out[3] = len(a), start.sum(), a.sum(), (a.astype(np.float64) ** 2).sum()
    live = a[~start]
    out[4:4 + block + 1] = np.bincount(live, minlength=block + 1)[:block + 1]
    return out


@torch.no_grad()
def propose(model: JumpSpec, rec, xl0: torch.Tensor, ids: np.ndarray, starts: np.ndarray, chunk: int) -> np.ndarray:
    """Drafts [A, block] for rounds u (> P - 1): the block at anchor u - 1, bonus ids[u], backbone argmax."""
    dev = xl0.device
    prev = np.asarray(starts, dtype=np.int64) - 1
    out = []
    for sl in _chunks(len(prev), chunk):
        p = prev[sl]
        ctx = model.capture(rec, p)
        bonus = torch.as_tensor(ids[p + 1], device=dev)
        pre = model.mask_block(xl0[torch.as_tensor(p, device=dev)], p, bonus, ctx)
        out.append(model.logits(pre).argmax(-1))
    if not out:
        return np.zeros((0, model.block), dtype=np.int64)
    return torch.cat(out).cpu().numpy().astype(np.int64)


@torch.no_grad()
def tail_forks(model: JumpSpec, rec, drafts: np.ndarray, starts: np.ndarray, chunk: int) -> torch.Tensor:
    """x_L0 of the last verify row u + V for rounds u, verify rows = drafts at u + 1 .. u + V."""
    dev = model.target.device
    out = []
    for sl in _chunks(len(starts), chunk):
        u = starts[sl]
        tok = torch.as_tensor(drafts[sl], device=dev)
        out.append(model.verify_rows_fork(tok, u, model.capture(rec, u))[:, -1])
    return torch.cat(out) if out else torch.zeros(0, model.target.config.hidden_size, device=dev)


def sequence(model: JumpSpec, ids, prompt_len: int, rng: np.random.Generator, cfg: StepConfig, rho: tuple,
             rho_hc: tuple | None, *, after_backward=None, gdn_backend=None, grad: bool = True) -> SeqOut:
    """One sequence's forward and backward (see the module docstring). ``rho`` / ``rho_hc``: the normalisers in use
    (``drv_loss.norm_used`` of the states before the step). ``after_backward()`` runs after every backward (the
    trainer moves the gradient into its masters there). ``grad=False``: no backward (eval)."""
    ids = np.asarray(ids, dtype=np.int64)
    T, B, V = len(ids), cfg.block, cfg.block
    t = model.target
    dev = t.device
    if B != model.block:
        raise ValueError(f"step block {B} != model block {model.block}")
    u = sample_anchors(rng, prompt_len, T, cfg.anchors, ns=B)
    check_anchors(u, prompt_len, T, B)
    A = len(u)
    start = u == prompt_len - 1
    span = np.arange(B, dtype=np.int64)[None, :]
    cand = np.unique(np.clip(u[:, None] + 1 + np.arange(V + B, dtype=np.int64)[None, :], 0, T - 1))
    ids_t = torch.as_tensor(ids, device=dev)
    rec = model.context(ids_t, last_rows=torch.as_tensor(cand, device=dev), gdn_backend=gdn_backend)
    xl0 = rec.resid[model.L0]

    drafts = np.zeros((A, V), dtype=np.int64)
    live = ~start
    a = np.zeros(A, dtype=np.int64)
    if live.any():
        drafts[live] = propose(model, rec, xl0, ids, u[live], cfg.propose_chunk)
        a[live] = accepted(drafts[live], ids, u[live])
    e = u + a
    fork = xl0[torch.as_tensor(u, device=dev)].clone()
    if live.any():
        fork[torch.as_tensor(np.flatnonzero(live), device=dev)] = tail_forks(model, rec, drafts[live], u[live],
                                                                              cfg.tail_chunk)
    # teacher rows e + 1 + m (the context pass's last layer), labels, senders
    pos = np.clip(e[:, None] + 1 + span, 0, T - 1)
    rows = np.unique(pos)
    with torch.no_grad():
        h = rec.last[torch.as_tensor(np.searchsorted(cand, rows), device=dev)]
        teacher = DRV.make_teacher(t.logits(h), k=cfg.accept_topk)
    t_index = np.searchsorted(rows, pos).reshape(A, B)
    labels = block_labels(ids, prompt_len, e, B)
    senders = ids[pos]
    del rec.last

    stats, sums = DRV.BlockStats.zeros(B, dev), DRV.zero_sums(dev)
    hc_on = cfg.hc_forks > 0
    hc_stats = DRV.BlockStats.zeros(B, dev) if hc_on else None
    hc_sums = DRV.zero_sums(dev) if hc_on else None
    head, W = model.r_lc, t.lm_head.weight
    # the HC fork x_L0[e] depends on e alone, and so do its bonus, context, labels and teacher rows: anchors that
    # accept up to the same end have the same HC block. hc_unique computes it once and counts it (drv_loss.chunk_loss)
    todo = [(sl, None) for sl in _chunks(A, cfg.mask_chunk)]
    split_hc = hc_on and cfg.hc_unique
    if split_hc:
        _, first, count = np.unique(e, return_index=True, return_counts=True)
        todo += [(first[sl], count[sl]) for sl in _chunks(len(first), cfg.mask_chunk)]
    for sl, cnt in todo:
        ec = e[sl]
        ctx = model.capture(rec, ec)
        bonus = torch.as_tensor(ids[ec + 1], device=dev)
        lab = torch.as_tensor(labels[sl], device=dev)
        snd = torch.as_tensor(senders[sl], device=dev)
        ti = torch.as_tensor(t_index[sl].reshape(-1), device=dev)
        forks = [(fork[sl], rho, 1.0, False)] if cnt is None else []
        if hc_on and (cnt is not None or not split_hc):
            forks.append((xl0[torch.as_tensor(ec, device=dev)], rho_hc, cfg.hc_fork_weight, True))
        num = None if cnt is None else torch.as_tensor(cnt, device=dev)
        for fk, r, w, is_hc in forks:
            with torch.set_grad_enabled(grad):
                pre = model.mask_block(fk, ec, bonus, ctx)
                logits = model.logits(pre)
                loss, st, sm = DRV.chunk_loss(logits, lab, teacher, ti, r, head=head, pre=pre, senders=snd,
                                              lm_head_weight=W, final_norm=t.final_norm, pi=cfg.pi,
                                              accept_topk=cfg.accept_topk, refine_weight=cfg.refine_weight,
                                              mass_threshold=cfg.mass_threshold, count=num)
                if grad:
                    (loss * w if w != 1.0 else loss).backward()
                    if after_backward is not None:
                        after_backward()
            if is_hc:
                hc_stats = hc_stats + st
                DRV.accumulate(hc_sums, sm)
            else:
                stats = stats + st
                DRV.accumulate(sums, sm)
            del pre, logits, loss
    return SeqOut(stats, sums, hc_stats, hc_sums, lc_counters(a, start, B),
                  {"u": u, "a": a, "e": e, "drafts": drafts, "labels": labels})


def labels_valid(labels: np.ndarray) -> int:
    return int((labels != IGNORE).sum())
