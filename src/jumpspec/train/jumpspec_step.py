"""The loss of one training sequence.

A sequence ``ids`` gives up to ``anchors`` rounds. The join layer n - k is the first of the k layers that draft, and the
join-layer state of a row is the hidden state that enters it. For each round:

1. Sample the round start u. The target runs once over ``ids`` without gradient and records its attention keys and
   values, its GDN states, the join-layer states and the teacher's outputs.
2. Simulate the verification of the previous round's draft: draft the block after u - 1 with the current weights and
   compare it with ``ids``. With a matching tokens, the accepted boundary is e = u + a. The first round of a response
   has no earlier draft, so e = u.
3. Run the drafted tokens through the layers before the join layer. The main block starts from the join-layer state of
   the last one, in the first round from the state at u.
4. Main block: ``block`` mask tokens at positions e + 1 + m run the layers from the join layer on, with the adapters and
   the context up to e. Slot m predicts ids[e + 2 + m], and its teacher is the target at position e + 1 + m.
5. Auxiliary block: the same block, but it starts from the join-layer state at e. It has the same labels and teacher,
   and its own normalizer.

Both blocks use the loss of :mod:`jumpspec.train.distill_loss`. Anchors run in chunks of ``mask_chunk``, and the
gradient of every chunk's loss sum is added up.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from jumpspec.model.jumpspec import JumpSpec
from jumpspec.train import distill_loss as LOSS
from jumpspec.train.data import IGNORE, block_labels, check_anchors, sample_anchors

N_ROUND = 4 + 16   # rounds, first rounds, sum of a, sum of a^2, then the histogram of a (0 .. 15)


@dataclass
class StepConfig:
    block: int = 15
    anchors: int = 512
    mask_chunk: int = 64
    propose_chunk: int = 128
    verify_chunk: int = 128
    aux_weight: float = 1.0
    pi: tuple = (0.5, 0.5)
    accept_topk: int = 16
    refine_weight: float = 2.262235
    mass_threshold: float = 1e-4
    aux_unique: bool = False          # speed_opts: each distinct auxiliary block once

    @classmethod
    def from_cfg(cls, cfg: dict) -> "StepConfig":
        return cls(block=int(cfg["block"]), anchors=int(cfg["anchors"]), mask_chunk=int(cfg["mask_chunk"]),
                   propose_chunk=int(cfg.get("propose_chunk", 128)), verify_chunk=int(cfg.get("verify_chunk", 128)),
                   aux_weight=float(cfg.get("aux_weight", 1.0)),
                   pi=tuple(cfg.get("temperature_weights", (0.5, 0.5))),
                   accept_topk=int(cfg.get("accept_topk", 16)),
                   refine_weight=float(cfg.get("refine_head_loss_weight", 2.262235)),
                   mass_threshold=float(cfg.get("refine_head_mass_threshold", 1e-4)),
                   aux_unique="aux_unique" in cfg.get("speed_opts", ()))


@dataclass
class SeqOut:
    stats: LOSS.BlockStats
    sums: torch.Tensor
    aux_stats: LOSS.BlockStats
    aux_sums: torch.Tensor
    rounds: np.ndarray
    plan: dict = field(default_factory=dict)      # u, a, e, drafts (host), for tests and logs


def accepted(drafts: np.ndarray, ids: np.ndarray, starts: np.ndarray) -> np.ndarray:
    d = np.asarray(drafts, dtype=np.int64)
    pos = np.asarray(starts, dtype=np.int64)[:, None] + 1 + np.arange(d.shape[1], dtype=np.int64)[None, :]
    return np.cumprod(d == ids[pos], axis=1).sum(axis=1).astype(np.int64)


def _chunks(n: int, size: int):
    return [slice(i, min(i + size, n)) for i in range(0, n, max(1, size))]


def round_counters(a: np.ndarray, start: np.ndarray, block: int) -> np.ndarray:
    out = np.zeros(N_ROUND, dtype=np.float64)
    out[0], out[1], out[2], out[3] = len(a), start.sum(), a.sum(), (a.astype(np.float64) ** 2).sum()
    live = a[~start]
    out[4:4 + block + 1] = np.bincount(live, minlength=block + 1)[:block + 1]
    return out


@torch.no_grad()
def propose(model: JumpSpec, rec, join_states: torch.Tensor, ids: np.ndarray, starts: np.ndarray,
            chunk: int) -> np.ndarray:
    """Drafts [A, block] for rounds u (> P - 1): the block at anchor u - 1, bonus ids[u], backbone argmax."""
    dev = join_states.device
    prev = np.asarray(starts, dtype=np.int64) - 1
    out = []
    for sl in _chunks(len(prev), chunk):
        p = prev[sl]
        ctx = model.capture(rec, p)
        bonus = torch.as_tensor(ids[p + 1], device=dev)
        pre = model.mask_block(join_states[torch.as_tensor(p, device=dev)], p, bonus, ctx)
        out.append(model.logits(pre).argmax(-1))
    if not out:
        return np.zeros((0, model.block), dtype=np.int64)
    return torch.cat(out).cpu().numpy().astype(np.int64)


@torch.no_grad()
def verified_states(model: JumpSpec, rec, drafts: np.ndarray, starts: np.ndarray, chunk: int) -> torch.Tensor:
    """The join-layer state of the last drafted token of rounds u (drafts at u + 1 .. u + V)."""
    dev = model.target.device
    out = []
    for sl in _chunks(len(starts), chunk):
        u = starts[sl]
        tok = torch.as_tensor(drafts[sl], device=dev)
        out.append(model.verify_rows_state(tok, u, model.capture(rec, u))[:, -1])
    return torch.cat(out) if out else torch.zeros(0, model.target.config.hidden_size, device=dev)


def sequence(model: JumpSpec, ids, prompt_len: int, rng: np.random.Generator, cfg: StepConfig, rho: tuple,
             aux_rho: tuple, *, after_backward=None, gdn_backend=None, grad: bool = True) -> SeqOut:
    """One sequence's forward and backward (see the module docstring). ``rho`` / ``aux_rho``: the normalisers in use
    (``distill_loss.norm_used`` of the states before the step). ``after_backward()`` runs after every backward (the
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
    join_states = rec.resid[model.join_layer]

    drafts = np.zeros((A, V), dtype=np.int64)
    live = ~start
    a = np.zeros(A, dtype=np.int64)
    if live.any():
        drafts[live] = propose(model, rec, join_states, ids, u[live], cfg.propose_chunk)
        a[live] = accepted(drafts[live], ids, u[live])
    e = u + a
    join_state = join_states[torch.as_tensor(u, device=dev)].clone()
    if live.any():
        rows_live = torch.as_tensor(np.flatnonzero(live), device=dev)
        join_state[rows_live] = verified_states(model, rec, drafts[live], u[live], cfg.verify_chunk)
    # teacher rows e + 1 + m (the context pass's last layer), labels, senders
    pos = np.clip(e[:, None] + 1 + span, 0, T - 1)
    rows = np.unique(pos)
    with torch.no_grad():
        h = rec.last[torch.as_tensor(np.searchsorted(cand, rows), device=dev)]
        teacher = LOSS.make_teacher(t.logits(h), k=cfg.accept_topk)
    t_index = np.searchsorted(rows, pos).reshape(A, B)
    labels = block_labels(ids, prompt_len, e, B)
    senders = ids[pos]
    del rec.last

    stats, sums = LOSS.BlockStats.zeros(B, dev), LOSS.zero_sums(dev)
    aux_stats, aux_sums = LOSS.BlockStats.zeros(B, dev), LOSS.zero_sums(dev)
    head, W = model.refine_head, t.lm_head.weight
    # The auxiliary block depends on e alone, so rounds with the same accepted boundary have the same one. With aux_unique
    # it is computed once and counted that often (distill_loss.chunk_loss).
    todo = [(sl, None) for sl in _chunks(A, cfg.mask_chunk)]
    if cfg.aux_unique:
        _, first, count = np.unique(e, return_index=True, return_counts=True)
        todo += [(first[sl], count[sl]) for sl in _chunks(len(first), cfg.mask_chunk)]
    for sl, cnt in todo:
        ec = e[sl]
        ctx = model.capture(rec, ec)
        bonus = torch.as_tensor(ids[ec + 1], device=dev)
        lab = torch.as_tensor(labels[sl], device=dev)
        snd = torch.as_tensor(senders[sl], device=dev)
        ti = torch.as_tensor(t_index[sl].reshape(-1), device=dev)
        blocks = [(join_state[sl], rho, 1.0, False)] if cnt is None else []
        if cnt is not None or not cfg.aux_unique:
            blocks.append((join_states[torch.as_tensor(ec, device=dev)], aux_rho, cfg.aux_weight, True))
        num = None if cnt is None else torch.as_tensor(cnt, device=dev)
        for x0, r, w, is_aux in blocks:
            with torch.set_grad_enabled(grad):
                pre = model.mask_block(x0, ec, bonus, ctx)
                logits = model.logits(pre)
                loss, st, sm = LOSS.chunk_loss(logits, lab, teacher, ti, r, head=head, pre=pre, senders=snd,
                                              lm_head_weight=W, final_norm=t.final_norm, pi=cfg.pi,
                                              accept_topk=cfg.accept_topk, refine_weight=cfg.refine_weight,
                                              mass_threshold=cfg.mass_threshold, count=num)
                if grad:
                    (loss * w if w != 1.0 else loss).backward()
                    if after_backward is not None:
                        after_backward()
            if is_aux:
                aux_stats = aux_stats + st
                LOSS.accumulate(aux_sums, sm)
            else:
                stats = stats + st
                LOSS.accumulate(sums, sm)
            del pre, logits, loss
    return SeqOut(stats, sums, aux_stats, aux_sums, round_counters(a, start, B),
                  {"u": u, "a": a, "e": e, "drafts": drafts, "labels": labels})


def labels_valid(labels: np.ndarray) -> int:
    return int((labels != IGNORE).sum())
