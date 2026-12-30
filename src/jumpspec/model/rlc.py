"""R_LC: the top-K refinement head on the committed block's last-layer output (a refine-only transfer module).

Adapted from DSpine's refinement head in SpecForge (``specforge/modeling/draft/dspine.py``:
``initialize_transfer_space``, ``AdjacentInjection``, ``refine``, ``transition_scores``, ``select_cached``).
Copyright (c) 2025 sgl-project, MIT License, see ``THIRD_PARTY_NOTICES.md``.
Only what JumpSpec's final recipe uses is here: no forward injection sites, no teacher-forced replacement, no bonus
broadcast, readout init ``"pca"`` only.

Arithmetic (``H`` hidden, ``R`` rank, ``M`` message, ``L`` the refinement layer = the target's last layer):

    f       = sqrt(R) * normalize(readout_L h)                    (normalized in float32, cast to h's dtype)
    p       = sqrt(R) * code[sender]                              (sender: ids[e + 1 + m]; slot 0 = the bonus)
    gate    = sigmoid(G_r f + G_p p + b)
    refined = final_norm(h + rms(h) * W_L(gate * (A p)))          (rms in float32: ||h|| / sqrt(H))
    score_j = <refined, head row of cand_j>                       (the product in the model dtype, then float32)

Transfer codes. :func:`build_transfer_basis`: n_v = w_v / ||w_v|| over the LM head rows, mu = mean n_v,
S = sum n_v n_v^T - V mu mu^T (float64, row chunks on the head's device), eigendecomposition on the CPU; the ``rank``
largest eigenpairs in descending order, each eigenvector flipped so its largest-|entry| component is positive.
:func:`transfer_codes`: code_v = normalize(((n_v - mu) U) / sqrt(lambda)). A checkpoint keeps the basis (float64)
and ``CHECK_ROWS`` check rows; loading recomputes the codes from the target head with the stored basis and refuses
a head whose check rows differ by more than ``CHECK_TOL``.

Init: readouts U^T, writes 0, predecessor gate 0, bias 0;
message and receiver gate U(-1/sqrt(R), 1/sqrt(R)) from a CPU float64 ``torch.Generator`` seeded by
``init_seed(r_lc_seed(run seed))``, then cast. No tensor is drawn from the global RNG, so attaching the head does
not move the LoRA / slot-embedding init stream. At init the write is zero, so ``refine(h, .) == final_norm(h)``.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

TRANSFER_TAG = 0x7F5        # SeedSequence entropy [tag, seed]: the module's init stream (message, receiver gate)
R_LC_TAG = 0x2C1C           # SeedSequence entropy [tag, run seed]: R_LC's seed
CHECK_ROWS = 1024           # head rows whose codes a checkpoint keeps for the reload check
CHECK_TOL = 1e-5            # max |recomputed - saved| on the check rows (float32 saved codes)
EIG_RTOL = 1e-12            # a kept eigenvalue <= EIG_RTOL x the largest is float64 noise: refused
READOUT_INITS: tuple[str, ...] = ("pca",)


# --------------------------------------------------------------------------------------------------
# The transfer space


@dataclass
class TransferBasis:
    """U [H, R], lambda [R] (descending) and mu [H], all float64 on the CPU."""

    directions: torch.Tensor
    values: torch.Tensor
    mean: torch.Tensor

    @property
    def rank(self) -> int:
        return int(self.directions.shape[1])

    def state(self) -> dict:
        return {"directions": self.directions.clone(), "values": self.values.clone(), "mean": self.mean.clone()}

    @classmethod
    def from_state(cls, state: dict) -> "TransferBasis":
        if sorted(state) != ["directions", "mean", "values"]:
            raise KeyError(f"transfer basis keys {sorted(state)}")
        return cls(*(torch.as_tensor(state[k]).detach().to("cpu", torch.float64)
                     for k in ("directions", "values", "mean")))


def build_transfer_basis(head_weight: torch.Tensor, rank: int, chunk: int = 8192) -> TransferBasis:
    """The whitening basis of the normalized head rows, in float64 (module docstring). Refused: a kept eigenvalue
    that is not finite or not above ``EIG_RTOL`` x the largest."""
    w = head_weight.detach()
    V, H = w.shape
    if isinstance(rank, bool) or not isinstance(rank, int) or not 1 <= rank <= min(H, V - 1):
        raise ValueError(f"transfer rank {rank!r} must be in [1, min(hidden {H}, vocab - 1 = {V - 1})]")
    cov = torch.zeros(H, H, dtype=torch.float64, device=w.device)
    total = torch.zeros(H, dtype=torch.float64, device=w.device)
    for start in range(0, V, chunk):
        n = F.normalize(w[start:start + chunk].to(torch.float64), dim=-1)
        total += n.sum(0)
        cov += n.T @ n
    mean = total / V
    cov -= V * torch.outer(mean, mean)
    values, vectors = torch.linalg.eigh(cov.cpu())
    values = values.flip(0)[:rank].contiguous()
    vectors = vectors.flip(1)[:, :rank]
    top = float(values[0])
    if not bool(torch.isfinite(values).all()) or not top > 0 or bool((values <= EIG_RTOL * top).any()):
        raise ValueError(f"the target head has fewer than {rank} positive principal directions "
                         f"(kept eigenvalues {values[-3:].tolist()} at the bottom, largest {top})")
    pick = vectors.abs().argmax(0)
    sign = torch.sign(vectors[pick, torch.arange(rank)])
    return TransferBasis((vectors * sign[None, :]).contiguous(), values, mean.cpu())


def transfer_codes(head_weight: torch.Tensor, basis: TransferBasis, rows=None, out: torch.Tensor | None = None,
                   chunk: int = 8192) -> torch.Tensor:
    """code_v = normalize(((n_v - mu) U) / sqrt(lambda)), float64 on the head's device. ``rows`` (token ids): those
    rows' codes ``[len(rows), R]`` float64. Otherwise every row's, written into ``out`` ``[V, R]`` (cast to its dtype)
    chunk by chunk, and ``out`` is returned."""
    w = head_weight.detach()
    dev = w.device
    U, root, mu = basis.directions.to(dev), basis.values.sqrt().to(dev), basis.mean.to(dev)
    if rows is not None:
        idx = torch.as_tensor(np.asarray(rows, dtype=np.int64), device=dev)
        n = F.normalize(w[idx].to(torch.float64), dim=-1)
        return F.normalize((n - mu) @ U / root, dim=-1)
    if out is None or tuple(out.shape) != (w.shape[0], basis.rank):
        raise ValueError(f"out must be [{w.shape[0]}, {basis.rank}]")
    with torch.no_grad():
        for start in range(0, w.shape[0], chunk):
            n = F.normalize(w[start:start + chunk].to(torch.float64), dim=-1)
            out[start:start + chunk] = F.normalize((n - mu) @ U / root, dim=-1).to(out.dtype)
    return out


def check_ids(vocab: int, n: int = CHECK_ROWS) -> np.ndarray:
    """The token ids whose codes a checkpoint keeps: ``n`` (at most the vocabulary) drawn without replacement from
    ``np.random.default_rng(0)``, sorted."""
    return np.sort(np.random.default_rng(0).choice(vocab, size=min(n, vocab), replace=False)).astype(np.int64)


def r_lc_seed(run_seed: int) -> int:
    """R_LC's seed for a run seed ."""
    return int(np.random.default_rng([R_LC_TAG, int(run_seed)]).integers(0, 2 ** 62))


def init_seed(seed: int, tag: int = TRANSFER_TAG) -> int:
    """The torch.Generator seed of the module's random init (message, receiver gate) for ``seed`` (= r_lc_seed)."""
    return int(np.random.default_rng([tag, int(seed)]).integers(0, 2 ** 63 - 1))


def _linear(fan_in: int, fan_out: int, dtype, device) -> nn.Linear:
    """An ``nn.Linear`` without bias whose construction draws nothing from the global RNG (filled by ``initialize``)."""
    return torch.nn.utils.skip_init(nn.Linear, fan_in, fan_out, bias=False, dtype=dtype,
                                    device=torch.device("cpu") if device is None else device)


# --------------------------------------------------------------------------------------------------
# The module


class TransferModule(nn.Module):
    """Refine-only transfer module: the readout and write of the refinement layer, the message, receiver gate,
    predecessor gate and bias, and the fixed token codes (a non-persistent buffer: checkpoints keep the basis).
    Parameter names: (``readouts.<L>``, ``writes.<L>``, ``message``, ``receiver_gate``,
    ``predecessor_gate``, ``bias``)."""

    def __init__(self, hidden: int, vocab: int, rank: int, message: int, *, refine_layer: int, refine_topk: int,
                 dtype=torch.float32, device=None) -> None:
        super().__init__()
        self.rank, self.message_size, self.hidden = int(rank), int(message), int(hidden)
        self.refine_layer, self.refine_topk = int(refine_layer), int(refine_topk)
        L = str(self.refine_layer)
        self.readouts = nn.ModuleDict({L: _linear(hidden, rank, dtype, device)})
        self.writes = nn.ModuleDict({L: _linear(message, hidden, dtype, device)})
        self.message = _linear(rank, message, dtype, device)
        self.receiver_gate = _linear(rank, message, dtype, device)
        self.predecessor_gate = _linear(rank, message, dtype, device)
        self.bias = nn.Parameter(torch.zeros(message, dtype=dtype, device=device))
        self.register_buffer("codes", torch.zeros(vocab, rank, dtype=dtype, device=device), persistent=False)
        self.basis: TransferBasis | None = None
        self.readout_init: str | None = None
        self.check: tuple | None = None   # (ids, float32 codes)

    @torch.no_grad()
    def initialize(self, basis: TransferBasis, seed: int, readout_init: str = "pca") -> None:
        """Readouts U^T, writes 0, predecessor gate and bias 0; message and receiver gate U(-1/sqrt(R), 1/sqrt(R))
        from a CPU float64 generator seeded by ``init_seed(seed)`` (``seed`` = r_lc_seed), then cast."""
        if readout_init not in READOUT_INITS:
            raise ValueError(f"readout init {readout_init!r} is not one of {READOUT_INITS}")
        u = basis.directions.T
        for lin in self.readouts.values():
            lin.weight.copy_(u.to(lin.weight.dtype))
        for lin in self.writes.values():
            lin.weight.zero_()
        g = torch.Generator().manual_seed(init_seed(seed))
        bound = 1.0 / math.sqrt(self.rank)
        for lin in (self.message, self.receiver_gate):
            draw = (torch.rand(lin.weight.shape, generator=g, dtype=torch.float64) * 2.0 - 1.0) * bound
            lin.weight.copy_(draw.to(lin.weight.dtype))
        self.predecessor_gate.weight.zero_()
        self.bias.zero_()

    def feature(self, h: torch.Tensor) -> torch.Tensor:
        """sqrt(R) * normalize(readout_L h), normalized in float32, cast to h's dtype."""
        projected = self.readouts[str(self.refine_layer)](h)
        return (math.sqrt(self.rank) * F.normalize(projected.float(), dim=-1)).to(h.dtype)

    def write(self, h: torch.Tensor, receiver: torch.Tensor, predecessor: torch.Tensor) -> torch.Tensor:
        """h + rms(h) * W_L(sigmoid(G_r r + G_p p + b) * (A p)), rms in float32."""
        predecessor = predecessor.to(receiver.dtype)
        gate = torch.sigmoid(self.receiver_gate(receiver) + self.predecessor_gate(predecessor) + self.bias)
        delta = self.writes[str(self.refine_layer)](gate * self.message(predecessor))
        scale = (torch.linalg.vector_norm(h.float(), dim=-1, keepdim=True) / math.sqrt(h.shape[-1])).to(h.dtype)
        return h + scale * delta

    def code_vectors(self, ids: torch.Tensor) -> torch.Tensor:
        """sqrt(R) * code[ids]."""
        return math.sqrt(self.rank) * F.embedding(ids, self.codes)

    def refine(self, h: torch.Tensor, sender_ids: torch.Tensor, norm: Callable) -> torch.Tensor:
        """``norm(write(h, feature(h), sqrt(R) code[sender]))``; ``norm`` is the target's final norm. ``h``
        ``[..., H]``, ``sender_ids`` ``[...]``."""
        return norm(self.write(h, self.feature(h), self.code_vectors(sender_ids)))

    # ------------------------------------------------------------------ checkpoints

    def checkpoint_state(self) -> dict:
        """The trained tensors (no codes), the basis and the check rows."""
        ids, codes = self.check
        return {"params": {k: v.detach().cpu().clone() for k, v in self.state_dict().items()},
                "basis": self.basis.state(), "check_ids": torch.as_tensor(ids, dtype=torch.int64),
                "check_codes": codes.detach().cpu().to(torch.float32)}

    def meta(self) -> dict:
        return {"r_lc_topk": self.refine_topk, "r_lc_rank": self.rank, "r_lc_message": self.message_size,
                "r_lc_readout_init": self.readout_init}

    @torch.no_grad()
    def load_params(self, params: dict) -> None:
        """Load saved tensors (cast to this module's dtype); keys and shapes must match exactly."""
        own = self.state_dict()
        if sorted(params) != sorted(own):
            raise KeyError(f"R_LC keys {sorted(params)} do not match the module's {sorted(own)}")
        for k, p in own.items():
            if tuple(params[k].shape) != tuple(p.shape):
                raise ValueError(f"R_LC {k}: saved {tuple(params[k].shape)}, model {tuple(p.shape)}")
            p.copy_(params[k].to(device=p.device, dtype=p.dtype))


def attach(head_weight: torch.Tensor, run_seed: int, *, refine_layer: int, rank: int = 1024, message: int = 512,
           topk: int = 16, readout_init: str = "pca", basis: TransferBasis | dict | None = None,
           check: tuple | None = None, dtype=None) -> TransferModule:
    """A fresh R_LC head from the target's LM head ``head_weight`` ``[V, H]``. ``refine_layer`` = the target's last layer index.

    Fresh (``basis`` None): the basis from the head, the check rows' codes recorded. Reload (``basis`` and
    ``check`` = (ids, float32 codes) from :meth:`TransferModule.checkpoint_state`): the codes are recomputed from the
    head with that basis and the check rows compared (ValueError beyond ``CHECK_TOL``). The parameters get the init
    either way (load a checkpoint's tensors over them with ``load_params``). ``dtype``: the module's dtype (default
    the head's). Parameters are trainable."""
    V, H = head_weight.shape
    if isinstance(message, bool) or not isinstance(message, int) or message < 1:
        raise ValueError("message must be a positive integer")
    if isinstance(topk, bool) or not isinstance(topk, int) or not 1 <= topk <= V:
        raise ValueError(f"topk must be in [1, vocab {V}]")
    if readout_init not in READOUT_INITS:
        raise ValueError(f"readout init {readout_init!r} is not one of {READOUT_INITS}")
    if isinstance(basis, dict):
        basis = TransferBasis.from_state(basis)
    if basis is None:
        basis = build_transfer_basis(head_weight, rank)
    elif basis.rank != rank or tuple(basis.directions.shape) != (H, rank):
        raise ValueError(f"the saved transfer basis is {tuple(basis.directions.shape)}, not ({H}, {rank})")
    dt = head_weight.dtype if dtype is None else dtype
    module = TransferModule(H, V, rank, message, refine_layer=refine_layer, refine_topk=topk, dtype=dt,
                            device=head_weight.device)
    transfer_codes(head_weight, basis, out=module.codes)
    if check is None:
        ids = check_ids(V)
        check = (ids, transfer_codes(head_weight, basis, rows=ids).to("cpu", torch.float32))
    else:
        ids = np.asarray(torch.as_tensor(check[0]).cpu().numpy(), dtype=np.int64)
        saved = torch.as_tensor(check[1]).to("cpu", torch.float64)
        got = transfer_codes(head_weight, basis, rows=ids).cpu()
        err = float((got - saved).abs().max()) if len(ids) else 0.0
        if not err <= CHECK_TOL:
            raise ValueError(f"the transfer codes recomputed from this head differ from the checkpoint's check rows by "
                             f"{err:.3e} (> {CHECK_TOL}): another target head, or the head in another dtype")
        check = (ids, saved.to(torch.float32))
    module.basis, module.readout_init, module.check = basis, readout_init, check
    module.initialize(basis, r_lc_seed(run_seed), readout_init)
    for p in module.parameters():
        p.requires_grad_(True)
    return module


def attach_from_checkpoint(head_weight: torch.Tensor, run_seed: int, state: dict, meta: dict, *, refine_layer: int,
                           dtype=None) -> TransferModule:
    """Rebuild a saved head: ``state`` = :meth:`TransferModule.checkpoint_state`, ``meta`` = :meth:`TransferModule.meta`."""
    module = attach(head_weight, run_seed, refine_layer=refine_layer, rank=int(meta["r_lc_rank"]),
                    message=int(meta["r_lc_message"]), topk=int(meta["r_lc_topk"]),
                    readout_init=meta["r_lc_readout_init"], basis=state["basis"],
                    check=(state["check_ids"], state["check_codes"]), dtype=dtype)
    module.load_params(state["params"])
    return module


# --------------------------------------------------------------------------------------------------
# Candidates, scores and the greedy chain


def candidate_scores(refined: torch.Tensor, cand: torch.Tensor, head_weight: torch.Tensor) -> torch.Tensor:
    """<refined, head row of each candidate>: ``[..., H]`` x ``[..., K]`` -> ``[..., K]`` float32 (the product in the
    model dtype, as the LM head computes it)."""
    return torch.einsum("...h,...kh->...k", refined, F.embedding(cand, head_weight)).float()


def transition_scores(module: TransferModule, pre: torch.Tensor, senders: torch.Tensor, cand: torch.Tensor,
                      head_weight: torch.Tensor, norm: Callable) -> torch.Tensor:
    """``pre`` ``[..., P, H]``, ``senders`` ``[..., P, S]``, ``cand`` ``[..., P, K]`` -> ``[..., P, S, K]`` float32,
    entry (i, s, j) = <refine(pre_i, senders_(i, s)), head row of cand_(i, j)>."""
    S = senders.shape[-1]
    hidden = pre.unsqueeze(-2).expand(*pre.shape[:-1], S, pre.shape[-1])
    refined = module.refine(hidden, senders, norm)
    return torch.einsum("...ikh,...ijh->...ikj", refined, F.embedding(cand, head_weight)).float()


def select_chain(scores: torch.Tensor, cand: torch.Tensor, first: torch.Tensor | None = None) -> torch.Tensor:
    """The greedy walk over ``scores`` ``[..., P, S, K]`` starting in sender lane 0 (or ``first`` ``[...]``), each
    position's choice the next position's sender lane. Returns the chosen ids ``[..., P]``."""
    index = torch.zeros(cand.shape[:-2], dtype=torch.long, device=cand.device) if first is None else first
    out = []
    for pos in range(cand.shape[-2]):
        row = scores[..., pos, :, :].gather(-2, index[..., None, None].expand(*index.shape, 1, scores.shape[-1]))
        index = row.squeeze(-2).argmax(-1)
        out.append(cand[..., pos, :].gather(-1, index[..., None]).squeeze(-1))
    return torch.stack(out, dim=-1)


def chain_lanes(bonus: torch.Tensor, cand: torch.Tensor) -> torch.Tensor:
    """Decode's sender lanes: position 0 is sent by the bonus only, position i >= 1 by any candidate of position
    i - 1 (lane j = cand[i - 1, j]). ``bonus`` ``[...]``, ``cand`` ``[..., P, K]`` -> ``[..., P, K]`` (lane 0 of
    position 0 is the bonus; its other lanes repeat it and are never selected, since the walk starts in lane 0)."""
    first = bonus[..., None, None].expand(*cand.shape[:-2], 1, cand.shape[-1])
    return torch.cat([first, cand[..., :-1, :]], dim=-2)


def topk_candidates(logits: torch.Tensor, k: int) -> torch.Tensor:
    """``logits.topk(k)`` ids with the argmax first: on an exact tie at the top, ``topk``'s order is unspecified, so
    the argmax (the plain draft) is swapped into position 0. The list stays sorted by value."""
    cand = logits.topk(k, dim=-1).indices
    am = logits.argmax(-1)
    hit = cand == am[..., None]
    has = hit.any(-1)
    j = hit.long().argmax(-1)
    first = cand[..., 0].clone()
    cand = cand.scatter(-1, j[..., None], torch.where(has, first, cand.gather(-1, j[..., None])[..., 0])[..., None])
    cand[..., 0] = am
    return cand
