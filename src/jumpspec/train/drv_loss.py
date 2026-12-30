"""The DRV loss of JumpSpec's final recipe (backbone terms + R_LC's refined terms) and its step normaliser.

The released recipe: T = 1 term "soft_ce", agreement top-k 16 per
side, refinement by the R_LC head (top-16 candidates of the block's own logits, senders ids[e + 1 + m]), refined
weight 2.262235, mass threshold 1e-4, mix pi = (0.5, 0.5). Other switches (the "tv" T = 1 term, R1's
aligned candidates, the bonus broadcast, the DSpine loss form, the eval-only W1 / calibration) are not ported.

Notation (anchor = round endpoint e, slot m): p = the frozen target's softmax at row e + 1 + m (the teacher),
y = ids[e + 2 + m] (the label), q = softmax(z) of the MASK logits z.

    l0 = -log q(y)        l1 = H(p, q) = -sum_x p_x log q_x
    a0 = q(y)             a1 = A(p, q) = sum_{x in S} p_x / F(p_x / q_x),  F(t) = sum_y max(p_y, t q_y)
                          S = topk(p, 16) U topk(q, 16) (an x with p_x = 0 or q_x <= 1e-30 adds 0)
    r0_m = prod_{i<m} a0_i,  r1_m = prod_{i<m} a1_i      reach (detached) times the supervision mask
    row loss = c0 l0 + c1 l1,  c_t = (pi_t / rho_t) r_t

The backbone's gradient with respect to z is formed in the forward (a custom autograd function):
d loss / d z_v = (c0 + c1 sum p) q_v - c1 p_v - c0 [v = y].

Refined terms (``refine_terms``, float64 over the K candidates C = top-K of z): q~ = softmax of the refined scores
over C; l0~ = -log q~(y) where y is in C ("covered"), l1~ = H(p^, q~) with p^ the teacher renormalised over C where
the teacher's full mass on C exceeds the threshold ("eligible"); a0~ = q~(y) (0 if not covered), a1~ = A(p, q~)
exact (q~ is 0 outside C); their own reach weights; coefficients (w pi_t / rho_{t+2}) r~_t times cov / elig.

Normalisation (what the caller scales by). :func:`chunk_loss` returns a SUM over its rows. The trainer
backpropagates every chunk's sum (committed block and HC fork alike) into the same gradient and, after the step,
multiplies the summed gradient by 1 / N, N = the step's valid-slot count of the COMMITTED block, all ranks (``stats.n_valid``
all-reduced; the HC fork's slots are the committed block's slots and are not counted again). rho per term comes from
:func:`norm_used` of the normaliser state BEFORE the step (``drv_norm`` for the committed block, ``drv_norm_hc`` for
the HC fork), and after the step :func:`norm_update` moves each state with its own all-reduced sums and its own n_valid.

Sums layout (one float64 vector per chunk, add over chunks and all-reduce with SUM; the last ``N_MAX`` entries are
maxima, reduce them with MAX): ``BASE_NAMES`` (supervised slots, covered slots, anchors), then ``SUM_NAMES`` (the
DRV sums), then ``N_MAX`` = 1 (the largest truncation bound). :func:`accumulate` adds a chunk into a step's
totals, :func:`step_record` makes the logged record.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import torch

IGNORE = -100
WEIGHT_REPORT_SLOTS: tuple[int, ...] = (0, 7, 14)     # the slots whose mean reach weight a record reports

# The final recipe (anything else is refused by check_recipe)
RECIPE: dict = {"loss_form": "drv", "drv_temperature_mix": [0.5, 0.5], "drv_accept_topk": 16, "drv_t1_term": "soft_ce",
                "r_lc_topk": 16, "r_lc_refine_weight": 2.262235, "r_lc_mass_threshold": 1e-4}

INITIAL_NORM: tuple[float, ...] = (1.0, 1.0, 1.0, 1.0)   # rho before a term's first mass: bb T=0, T=1, ref T=0, T=1
NORM_DECAY = 0.9
NORM_CLAMP = (0.5, 2.0)
NORM_FLOOR = 0.01
NORM_TERMS: tuple[str, ...] = ("R0", "R1", "Rr0", "Rr1")
Q_MIN = 1e-30
SLICE_ROWS = 1024           # rows per float32 slice of the backbone terms (whole anchors)
TEACHER_CHUNK = 1024        # rows per logsumexp / top-k slice of the teacher logits

BASE_NAMES: tuple[str, ...] = ("sup_slots", "covered", "anchors")
SUM_NAMES: tuple[str, ...] = (
    "R0", "S0", "R1", "S1", "a0", "a1", "bound", "n_sup", "G", "h",
    *(f"r0_slot{m}" for m in WEIGHT_REPORT_SLOTS), *(f"r1_slot{m}" for m in WEIGHT_REPORT_SLOTS),
    "Rr0", "Sr0", "Rr1", "Sr1", "ra0", "ra1", "Gr", "n_elig",
    *(f"rr0_slot{m}" for m in WEIGHT_REPORT_SLOTS), *(f"rr1_slot{m}" for m in WEIGHT_REPORT_SLOTS))
N_BASE = len(BASE_NAMES)
N_DRV_SUMS = len(SUM_NAMES)
N_SUMS = N_BASE + N_DRV_SUMS        # entries reduced with SUM
N_MAX = 1                           # then entries reduced with MAX
SUM_INDEX = {n: N_BASE + i for i, n in enumerate(SUM_NAMES)}
BASE_INDEX = {n: i for i, n in enumerate(BASE_NAMES)}


def check_recipe(cfg: dict) -> None:
    """Refuse a config whose loss keys differ from the final recipe (the only one implemented)."""
    for k, v in RECIPE.items():
        got = cfg.get(k, v)
        if isinstance(v, list):
            same = isinstance(got, (list, tuple)) and [float(x) for x in got] == [float(x) for x in v]
        elif isinstance(v, float):
            same = float(got) == v
        else:
            same = got == v
        if not same:
            raise ValueError(f"{k} = {got!r}: only {v!r} is implemented")


# --------------------------------------------------------------------------------------------------
# Supervision, block statistics


def supervised(labels: torch.Tensor) -> torch.Tensor:
    """``[A, B]`` bool: the valid slots up to the first invalid one (cumulative product of labels != IGNORE)."""
    return (labels != IGNORE).to(torch.int64).cumprod(dim=-1).bool()


def leading_run(correct: torch.Tensor) -> torch.Tensor:
    return correct.to(torch.int64).cumprod(dim=-1).sum(dim=-1)


@dataclass
class BlockStats:
    """Sums over blocks (plain CE and argmax accuracy); add across chunks and ranks, then :func:`summarize`."""

    loss_sum: torch.Tensor
    n_valid: torch.Tensor
    n_blocks: torch.Tensor
    run_sum: torch.Tensor
    correct: torch.Tensor       # [B]
    valid: torch.Tensor         # [B]

    def vector(self) -> torch.Tensor:
        head = torch.stack([self.loss_sum, self.n_valid, self.n_blocks, self.run_sum]).to(torch.float64)
        return torch.cat([head, self.correct.to(torch.float64), self.valid.to(torch.float64)])

    @classmethod
    def from_vector(cls, vec: torch.Tensor) -> "BlockStats":
        B = (vec.shape[0] - 4) // 2
        return cls(vec[0], vec[1], vec[2], vec[3], vec[4:4 + B], vec[4 + B:])

    @classmethod
    def zeros(cls, block: int, device=None) -> "BlockStats":
        z = torch.zeros((), dtype=torch.float64, device=device)
        v = torch.zeros(block, dtype=torch.float64, device=device)
        return cls(z, z.clone(), z.clone(), z.clone(), v, v.clone())

    def __add__(self, other: "BlockStats") -> "BlockStats":
        return BlockStats.from_vector(self.vector() + other.vector())


def stats_from_rows(ce: torch.Tensor, argmax: torch.Tensor, labels: torch.Tensor, count=None) -> BlockStats:
    A, B = labels.shape
    with torch.no_grad():
        if count is not None:                      # block i stands for count[i] identical blocks
            c = count.to(torch.float64)
            valid = labels != IGNORE
            correct = (argmax.view(A, B) == labels) & valid
            return BlockStats(loss_sum=(ce.view(A, B).to(torch.float64) * valid * c[:, None]).sum(),
                              n_valid=(valid * c[:, None]).sum(), n_blocks=c.sum(),
                              run_sum=(leading_run(correct) * c).sum(),
                              correct=(correct * c[:, None]).sum(0), valid=(valid * c[:, None]).sum(0))
        valid = labels != IGNORE
        correct = (argmax.view(A, B) == labels) & valid
        return BlockStats(loss_sum=(ce.view(A, B).to(torch.float64) * valid).sum(),
                          n_valid=valid.sum().to(torch.float64),
                          n_blocks=torch.full((), float(A), dtype=torch.float64, device=labels.device),
                          run_sum=leading_run(correct).sum().to(torch.float64),
                          correct=correct.sum(0).to(torch.float64), valid=valid.sum(0).to(torch.float64))


def summarize(stats: BlockStats) -> dict:
    n_valid, n_blocks = float(stats.n_valid), float(stats.n_blocks)
    run = float(stats.run_sum) / n_blocks if n_blocks else float("nan")
    return {"loss": float(stats.loss_sum) / n_valid if n_valid else float("nan"),
            "slot_acc": [c / v if v else None for c, v in zip(stats.correct.tolist(), stats.valid.tolist())],
            "accept_run": run, "mean_block_run_plus_1": run + 1.0, "n_blocks": int(n_blocks), "n_slots": int(n_valid)}


# --------------------------------------------------------------------------------------------------
# Teacher rows


class Teacher(NamedTuple):
    """The frozen target's logits at unique rows: ``logits`` ``[U, V]`` (model dtype), ``lse`` ``[U]`` and ``top``
    ``[U, k]`` (top-k ids of the float32 upcast). Slots map to rows with a ``teacher_index`` ``[N]``."""

    logits: torch.Tensor
    lse: torch.Tensor
    top: torch.Tensor


@torch.no_grad()
def make_teacher(logits: torch.Tensor, k: int = 16) -> Teacher:
    """logsumexp and top-k of each teacher row, in promote(dtype, float32), ``TEACHER_CHUNK`` rows at a time."""
    cdt = torch.promote_types(logits.dtype, torch.float32)
    lse, top = [], []
    for i in range(0, logits.shape[0], TEACHER_CHUNK):
        z = logits[i:i + TEACHER_CHUNK].to(cdt)
        lse.append(torch.logsumexp(z, -1))
        top.append(z.topk(k, dim=-1).indices)
    if not lse:
        return Teacher(logits, logits.new_zeros(0, dtype=cdt), torch.zeros(0, k, dtype=torch.int64,
                                                                           device=logits.device))
    return Teacher(logits, torch.cat(lse), torch.cat(top))


# --------------------------------------------------------------------------------------------------
# Agreement probability and reach


def exclusive_reach(acc: torch.Tensor, sup: torch.Tensor) -> torch.Tensor:
    """``[a, B]``: r_m = prod_{i<m} acc_i (r_0 = 1) times the supervision mask; acc clamped to [0, 1] and zeroed where
    the slot is not supervised."""
    keep = acc.clamp(0.0, 1.0) * sup
    r = torch.ones_like(keep)
    if keep.shape[1] > 1:
        r[:, 1:] = keep[:, :-1].cumprod(-1)
    return r * sup


def candidate_union(kp: torch.Tensor, kq: torch.Tensor):
    """(ids [n, 2k] sorted, first [n, 2k] bool): S = kp U kq, each id once (``first`` marks its first copy)."""
    s = torch.cat([kp, kq], -1).sort(-1).values
    first = torch.ones_like(s, dtype=torch.bool)
    first[:, 1:] = s[:, 1:] != s[:, :-1]
    return s, first


def accept_terms(px: torch.Tensor, qx: torch.Tensor, first: torch.Tensor):
    """(ok, thresholds): the x that contribute (first copy, p_x > 0, q_x > ``Q_MIN``) and t_x = p_x / q_x there."""
    ok = first & (px > 0) & (qx > Q_MIN)
    t = torch.where(ok, px / torch.where(ok, qx, torch.ones_like(qx)), torch.zeros_like(px))
    return ok, t


def accept_dense(p: torch.Tensor, q: torch.Tensor, kp: torch.Tensor, kq: torch.Tensor):
    """(A [n], bound [n]) for full-vocabulary rows p, q [n, V]: x over S = kp U kq, F over the whole vocabulary."""
    s, first = candidate_union(kp, kq)
    px, qx = p.gather(-1, s), q.gather(-1, s)
    ok, t = accept_terms(px, qx, first)
    f = torch.stack([torch.maximum(p, t[:, j:j + 1] * q).sum(-1) for j in range(s.shape[1])], -1)
    A = torch.where(ok, px / torch.where(ok, f, torch.ones_like(f)), torch.zeros_like(px)).sum(-1)
    inside = torch.where(ok, torch.minimum(px, qx), torch.zeros_like(px)).sum(-1)
    bound = (torch.minimum(p, q).sum(-1) - inside).clamp_min(0.0)
    return A, bound


def accept_support(pc: torch.Tensor, qc: torch.Tensor, psum: torch.Tensor) -> torch.Tensor:
    """A(p, q~) [n] exactly, for q~ supported on K candidates: ``pc`` [n, K] = p at the candidates, ``qc`` [n, K] =
    q~ there, ``psum`` [n] = sum_V p. F(t) = (psum - sum pc) + sum_{y in C} max(p_y, t q~_y)."""
    first = torch.ones_like(pc, dtype=torch.bool)
    ok, t = accept_terms(pc, qc, first)
    rest = (psum - pc.sum(-1)).clamp_min(0.0)
    f = rest[:, None] + torch.maximum(pc[:, None, :], t[:, :, None] * qc[:, None, :]).sum(-1)
    return torch.where(ok, pc / torch.where(ok, f, torch.ones_like(f)), torch.zeros_like(pc)).sum(-1)


# --------------------------------------------------------------------------------------------------
# The backbone terms


class DRVRows(NamedTuple):
    loss: torch.Tensor          # [] sum_n c0 l0 + c1 l1 (differentiable in the logits)
    ce: torch.Tensor            # [N] l0 (IGNORE rows: lse - z_0, unweighted)
    h: torch.Tensor             # [N] l1 = H(p, q)
    argmax: torch.Tensor        # [N]
    cand: torch.Tensor          # [N, K] top-K of z (the refinement's candidates)
    mass: torch.Tensor          # [N] the teacher's mass on cand
    teacher_cand: torch.Tensor  # [N, K] the teacher's logits at cand
    a0: torch.Tensor
    a1: torch.Tensor
    r0: torch.Tensor
    r1: torch.Tensor
    bound: torch.Tensor
    psum: torch.Tensor


class _DRVRows(torch.autograd.Function):
    """Row-sliced backbone terms: the forward computes every value and the gradient with respect to the logits
    (slices of whole anchors, so each slice's reach weights are known before its gradient is formed)."""

    @staticmethod
    def forward(ctx, logits, labels, sup, s0, s1, t_logits, t_lse, t_index, k, topk, slice_rows, block, t_top,
                weight=None):
        N, V = logits.shape
        cdt = torch.promote_types(logits.dtype, torch.float32)
        dev = logits.device
        k = min(int(k), V)
        grad = torch.empty_like(logits)
        vec = {n: torch.empty(N, dtype=cdt, device=dev) for n in ("ce", "h", "a0", "a1", "r0", "r1", "bound", "psum")}
        amax = torch.empty(N, dtype=torch.int64, device=dev)
        cand = torch.empty(N, topk, dtype=torch.int64, device=dev)
        mass = torch.empty(N, dtype=cdt, device=dev)
        tcand = torch.empty(N, topk, dtype=cdt, device=dev)
        kp_all = t_top[:, :k][t_index]
        supc = sup.to(cdt)
        step = max(block, slice_rows // block * block)
        for i in range(0, N, step):
            j = min(i + step, N)
            y = labels[i:j, None]
            z = logits[i:j].to(cdt, copy=True)
            lse = torch.logsumexp(z, -1)
            vec["ce"][i:j] = lse - z.gather(-1, y)[:, 0]
            amax[i:j] = z.argmax(-1)
            cand[i:j] = z.topk(topk, dim=-1).indices
            kq = cand[i:j, :k] if topk >= k else z.topk(k, dim=-1).indices
            r = t_index[i:j]
            tz = t_logits.index_select(0, r).to(cdt)
            tcand[i:j] = tz.gather(-1, cand[i:j])
            p = tz.sub_(t_lse.index_select(0, r).to(cdt)[:, None]).exp_()
            mass[i:j] = p.gather(-1, cand[i:j]).sum(-1)
            vec["h"][i:j] = torch.linalg.vecdot(p, lse[:, None] - z)
            psum = p.sum(-1)
            vec["psum"][i:j] = psum
            q = z.sub_(lse[:, None]).exp_()
            with torch.no_grad():
                a0 = q.gather(-1, y)[:, 0]
                a1, bound = accept_dense(p, q, kp_all[i:j], kq)
                sp = supc[i:j].view(-1, block)
                r0 = exclusive_reach(a0.view(-1, block), sp).reshape(-1)
                r1 = exclusive_reach(a1.view(-1, block), sp).reshape(-1)
                if weight is not None:
                    r0, r1 = r0 * weight[i:j], r1 * weight[i:j]
            vec["a0"][i:j], vec["a1"][i:j], vec["bound"][i:j] = a0, a1, bound
            vec["r0"][i:j], vec["r1"][i:j] = r0, r1
            c0, c1 = s0 * r0, s1 * r1
            g = q.mul_((c0 + c1 * psum)[:, None]).sub_(p.mul_(c1[:, None]))
            g.scatter_add_(-1, y, -c0[:, None])
            grad[i:j] = g
            del z, p, q, g
        loss = (s0 * vec["r0"] * vec["ce"]).sum() + (s1 * vec["r1"] * vec["h"]).sum()
        ctx.save_for_backward(grad)
        outs = (vec["ce"], vec["h"], amax, cand, mass, tcand, vec["a0"], vec["a1"], vec["r0"], vec["r1"],
                vec["bound"], vec["psum"])
        ctx.mark_non_differentiable(*outs)
        return (loss,) + outs

    @staticmethod
    def backward(ctx, g_loss, *_):
        (grad,) = ctx.saved_tensors
        return (grad * g_loss.to(grad.dtype),) + (None,) * 13


def drv_rows(logits: torch.Tensor, labels: torch.Tensor, sup: torch.Tensor, block: int, teacher: Teacher,
             teacher_index: torch.Tensor, scale: tuple, k: int = 16, topk: int = 16,
             slice_rows: int = SLICE_ROWS, weight=None) -> DRVRows:
    """The backbone terms on ``N`` rows (``N / block`` anchors, anchor-major). ``logits`` ``[N, V]`` (the gradient
    flows to it), ``labels`` ``[N]`` (IGNORE rows get weight 0), ``sup`` ``[N]`` the supervision mask, ``teacher``
    with ``teacher_index`` ``[N]`` into its rows, ``scale`` = (pi0 / rho0, pi1 / rho1). ``k``: the agreement's
    candidate count per side (the teacher's ``top`` must hold at least k); ``topk``: the refinement candidates.
    ``weight`` ``[N]``: how many identical rows each row stands for (it multiplies r0 and r1; None: 1)."""
    if logits.dim() != 2 or labels.shape != logits.shape[:1] or sup.shape != labels.shape:
        raise ValueError(f"logits {tuple(logits.shape)}, labels {tuple(labels.shape)}, sup {tuple(sup.shape)}")
    if block < 1 or logits.shape[0] % block:
        raise ValueError(f"the {logits.shape[0]} rows are not a multiple of block {block}")
    if teacher_index.shape != labels.shape or teacher.top.shape[1] < min(int(k), logits.shape[1]):
        raise ValueError("teacher_index must be [N] and the teacher's top must hold k ids")
    if int(k) < 1 or int(topk) < 1:
        raise ValueError("k and topk must be >= 1")
    labels = labels.to(logits.device)
    valid = labels != IGNORE
    safe = torch.where(valid, labels, torch.zeros_like(labels))
    supv = sup.to(logits.device) & valid
    out = _DRVRows.apply(logits, safe, supv, float(scale[0]), float(scale[1]), teacher.logits, teacher.lse,
                         teacher_index, int(k), int(topk), int(slice_rows), int(block), teacher.top, weight)
    return DRVRows(*out)


# --------------------------------------------------------------------------------------------------
# The refined terms


class RefineDRV(NamedTuple):
    loss: torch.Tensor
    l0: torch.Tensor
    l1: torch.Tensor
    cov: torch.Tensor
    elig: torch.Tensor
    a0: torch.Tensor
    a1: torch.Tensor
    r0: torch.Tensor
    r1: torch.Tensor
    c0: torch.Tensor
    c1: torch.Tensor


def refine_terms(scores: torch.Tensor, cand: torch.Tensor, labels: torch.Tensor, sup: torch.Tensor,
                 teacher_cand: torch.Tensor, t_lse_rows: torch.Tensor, mass: torch.Tensor, psum: torch.Tensor,
                 block: int, scale: tuple, threshold: float, weight=None) -> RefineDRV:
    """The refined terms on ``n`` slots, in float64 over the K candidates. ``scores`` ``[n, K]`` (differentiable),
    ``cand`` ``[n, K]``, ``labels`` ``[n]`` with IGNORE, ``sup`` ``[n]``, ``teacher_cand`` ``[n, K]``, ``t_lse_rows``
    ``[n]``, ``mass`` ``[n]``, ``psum`` ``[n]``, ``scale`` (s0~, s1~)."""
    valid = labels != IGNORE
    supv = sup & valid
    safe = torch.where(valid, labels, torch.zeros_like(labels))
    covered = cand == safe[:, None]
    cov = covered.any(-1) & valid
    logq = scores.double().log_softmax(-1)
    l0 = -logq.gather(-1, covered.long().argmax(-1, keepdim=True))[:, 0]
    l0 = torch.where(cov, l0, torch.zeros_like(l0))
    phat = teacher_cand.detach().double().softmax(-1)
    l1 = -(phat * logq).sum(-1)
    elig = (mass > threshold) & valid
    with torch.no_grad():
        qt = logq.detach().exp()
        a0 = torch.where(cov, qt.gather(-1, covered.long().argmax(-1, keepdim=True))[:, 0], torch.zeros_like(l0))
        pc = (teacher_cand.detach().double() - t_lse_rows.double()[:, None]).exp()
        a1 = accept_support(pc, qt, psum.double())
        sp = supv.to(qt.dtype).view(-1, block)
        r0 = exclusive_reach(a0.view(-1, block), sp).reshape(-1)
        r1 = exclusive_reach(a1.view(-1, block), sp).reshape(-1)
        if weight is not None:
            r0, r1 = r0 * weight, r1 * weight
        c0 = float(scale[0]) * r0 * cov
        c1 = float(scale[1]) * r1 * elig
    loss = (c0 * l0).sum() + (c1 * l1).sum()
    return RefineDRV(loss, l0.detach(), l1.detach(), cov, elig, a0, a1, r0, r1, c0, c1)


# --------------------------------------------------------------------------------------------------
# One chunk


def chunk_loss(logits: torch.Tensor, labels: torch.Tensor, teacher: Teacher, teacher_index: torch.Tensor,
               rho: tuple, *, head, pre: torch.Tensor, senders: torch.Tensor, lm_head_weight: torch.Tensor,
               final_norm, pi=(0.5, 0.5), accept_topk: int = 16, refine_weight: float = 2.262235,
               mass_threshold: float = 1e-4, slice_rows: int = SLICE_ROWS, count=None):
    """(loss_sum, BlockStats, sums ``[N_SUMS + N_MAX]`` float64) of one chunk of ``A`` blocks of ``B`` slots.

    ``logits`` ``[A, B, V]``: the MASK rows' backbone logits (with grad); ``labels`` ``[A, B]`` (ids[e + 2 + m] or
    IGNORE); ``teacher`` + ``teacher_index`` ``[A * B]``: the target's logits at rows e + 1 + m; ``rho``: the
    normaliser of the 4 terms (:func:`norm_used` of the state before the step); ``head``: the R_LC
    :class:`jumpspec.model.rlc.TransferModule` (its ``refine_topk`` is K); ``pre`` ``[A, B, H]``: the MASK rows' last
    layer output before the final norm (with grad; ``logits`` = lm_head(final_norm(pre))); ``senders`` ``[A, B]``:
    ids[e + 1 + m] (slot 0 = the bonus); ``lm_head_weight``, ``final_norm``: the target's.

    The caller backpropagates ``loss_sum`` and scales the step's summed gradient by 1 / (the all-reduced committed
    ``n_valid``) (module docstring). ``count`` ``[A]``: block i stands for ``count[i]`` identical blocks (same fork, end
    and context, so the same loss and gradient): every sum and the loss count it that often."""
    A, B, V = logits.shape
    K = int(head.refine_topk)
    sup = supervised(labels)
    s = (pi[0] / rho[0], pi[1] / rho[1])
    rw = None if count is None else count.repeat_interleave(B)
    one = 1 if rw is None else rw.to(torch.float64)
    out = drv_rows(logits.reshape(-1, V), labels.reshape(-1), sup.reshape(-1), B, teacher, teacher_index, s,
                   k=accept_topk, topk=K, slice_rows=slice_rows, weight=None if rw is None else rw.to(torch.float32))
    stats = stats_from_rows(out.ce, out.argmax, labels, count)
    sums = torch.zeros(N_SUMS + N_MAX, dtype=torch.float64, device=labels.device)
    flat_sup = sup.reshape(-1) & (labels.reshape(-1) != IGNORE)
    with torch.no_grad():
        sup1 = flat_sup.to(torch.float64)
        supd = sup1 * one
        put = {"R0": out.r0.sum(), "S0": (out.r0 * out.ce).sum(), "R1": out.r1.sum(), "S1": (out.r1 * out.h).sum(),
               "a0": (out.a0 * supd).sum(), "a1": (out.a1 * supd).sum(), "bound": (out.bound * supd).sum(),
               "n_sup": supd.sum(), "h": (out.h * supd).sum(),
               "G": (s[0] * out.r0 * out.ce).sum() + (s[1] * out.r1 * out.h).sum()}
        for m in WEIGHT_REPORT_SLOTS:
            if m < B:
                put[f"r0_slot{m}"] = out.r0.view(A, B)[:, m].sum()
                put[f"r1_slot{m}"] = out.r1.view(A, B)[:, m].sum()
        sums[BASE_INDEX["sup_slots"]] = (sup.reshape(-1) * one).sum()
        sums[BASE_INDEX["anchors"]] = A if count is None else count.sum()
        sums[N_SUMS] = (out.bound * sup1).max() if sup1.numel() else 0.0
    refined = head.refine(pre, senders, final_norm)
    from jumpspec.model.rlc import candidate_scores

    scores = candidate_scores(refined, out.cand.view(A, B, K), lm_head_weight).reshape(-1, K)
    rt = refine_terms(scores, out.cand, labels.reshape(-1), sup.reshape(-1), out.teacher_cand,
                      teacher.lse.index_select(0, teacher_index), out.mass, out.psum, B,
                      (refine_weight * pi[0] / rho[2], refine_weight * pi[1] / rho[3]), mass_threshold,
                      None if rw is None else rw.to(torch.float64))
    loss = out.loss + rt.loss
    with torch.no_grad():
        elig = rt.elig & flat_sup
        covs = rt.cov & flat_sup
        put.update({"Rr0": (rt.r0 * covs).sum(), "Sr0": (rt.r0 * covs * rt.l0).sum(),
                    "Rr1": (rt.r1 * elig).sum(), "Sr1": (rt.r1 * elig * rt.l1).sum(),
                    "ra0": (rt.a0 * flat_sup * one).sum(), "ra1": (rt.a1 * flat_sup * one).sum(),
                    "Gr": (rt.c0 * rt.l0).sum() + (rt.c1 * rt.l1).sum(), "n_elig": (elig * one).sum()})
        for m in WEIGHT_REPORT_SLOTS:
            if m < B:
                put[f"rr0_slot{m}"] = rt.r0.view(A, B)[:, m].sum()
                put[f"rr1_slot{m}"] = rt.r1.view(A, B)[:, m].sum()
        sums[BASE_INDEX["covered"]] = (covs * one).sum()
        for name, v in put.items():
            sums[SUM_INDEX[name]] = v
    return loss, stats, sums


def zero_sums(device=None) -> torch.Tensor:
    return torch.zeros(N_SUMS + N_MAX, dtype=torch.float64, device=device)


def accumulate(total: torch.Tensor, sums: torch.Tensor) -> None:
    """Add a chunk's sums into the step's ``total`` (same layout): SUM over the first ``N_SUMS``, MAX over the rest."""
    total[:N_SUMS] += sums[:N_SUMS]
    torch.maximum(total[N_SUMS:], sums[N_SUMS:], out=total[N_SUMS:])


def all_reduce(total: torch.Tensor) -> None:
    """All-reduce a step's sums in place (SUM, then MAX on the tail). No-op without an initialised process group."""
    import torch.distributed as dist

    if dist.is_available() and dist.is_initialized():
        head, tail = total[:N_SUMS].clone(), total[N_SUMS:].clone()
        dist.all_reduce(head)
        dist.all_reduce(tail, op=dist.ReduceOp.MAX)
        total[:N_SUMS], total[N_SUMS:] = head, tail


# --------------------------------------------------------------------------------------------------
# The step normaliser


def initial_norm_state() -> dict:
    """Per term (``NORM_TERMS``) no EMA and no observation yet (JSON-serialisable)."""
    return {"ema": [None] * len(NORM_TERMS), "last": [None] * len(NORM_TERMS)}


def norm_used(state: dict) -> tuple:
    """rho per term for the next step: ``INITIAL_NORM`` before the term's first observed mass, else the EMA clamped to
    [m_last / NORM_CLAMP[1], m_last / NORM_CLAMP[0]]."""
    lo, hi = NORM_CLAMP
    out = []
    for init, ema, last in zip(INITIAL_NORM, state["ema"], state["last"]):
        out.append(float(init) if ema is None else min(max(float(ema), last / hi), last / lo))
    return tuple(out)


def mean_weights(sums: torch.Tensor, n_valid: float) -> tuple:
    """This step's mean weight per valid slot m_t = R_t / N per term (0 when N is 0)."""
    return tuple(float(sums[SUM_INDEX[name]]) / n_valid if n_valid > 0 else 0.0 for name in NORM_TERMS)


def norm_update(state: dict, sums: torch.Tensor, n_valid: float) -> dict:
    """The state after a step (all-reduced sums, that loss's own n_valid): per term with R_t > 0 the EMA moves to
    NORM_DECAY ema + (1 - NORM_DECAY) m_t (seeded by the first m_t >= NORM_FLOOR) and m_last becomes m_t."""
    ema, last = list(state["ema"]), list(state["last"])
    for i, m in enumerate(mean_weights(sums, n_valid)):
        if m > 0 and (ema[i] is not None or m >= NORM_FLOOR):
            ema[i] = m if ema[i] is None else NORM_DECAY * ema[i] + (1.0 - NORM_DECAY) * m
            last[i] = m
    return {"ema": ema, "last": last}


def _ratio(a: float, b: float):
    return a / b if b else None


def step_record(sums: torch.Tensor, rho: tuple, n_valid: float, block: int, state_after: dict,
                pi=(0.5, 0.5), refine_weight: float = 2.262235, accept_topk: int = 16) -> dict:
    """The logged record of a DRV step from the all-reduced sums (minus
    the replacement / alignment fields that are constant here)."""
    t = {n: float(sums[SUM_INDEX[n]]) for n in SUM_NAMES}
    base = {n: float(sums[BASE_INDEX[n]]) for n in BASE_NAMES}
    anchors = base["anchors"]

    def part(S, R):
        return S / R if R > 0 else 0.0

    objective = pi[0] * part(t["S0"], t["R0"]) + pi[1] * part(t["S1"], t["R1"])
    objective += refine_weight * (pi[0] * part(t["Sr0"], t["Rr0"]) + pi[1] * part(t["Sr1"], t["Rr1"]))
    mw = mean_weights(sums, n_valid)
    nxt = norm_used(state_after)
    n_ref = base["sup_slots"]
    rec = {"loss_form": "drv", "pi": list(pi), "objective": objective,
           "objective_grad": _ratio(t["G"] + t["Gr"], n_valid),
           "bb_ce": _ratio(t["S0"], t["R0"]), "bb_h": _ratio(t["S1"], t["R1"]), "h_mean": _ratio(t["h"], t["n_sup"]),
           "a0": _ratio(t["a0"], t["n_sup"]), "a1": _ratio(t["a1"], t["n_sup"]),
           "bound_mean": _ratio(t["bound"], t["n_sup"]), "bound_max": float(sums[N_SUMS]), "accept_topk": accept_topk}
    for m in WEIGHT_REPORT_SLOTS:
        rec[f"w0_slot{m}"] = _ratio(t[f"r0_slot{m}"], anchors) if m < block else None
    for m in WEIGHT_REPORT_SLOTS:
        rec[f"w1_slot{m}"] = _ratio(t[f"r1_slot{m}"], anchors) if m < block else None
    rec["norm"] = list(rho)
    rec["mean_weight"] = list(mw)
    rec["norm_ratio"] = [_ratio(mw[i], rho[i]) for i in range(4)]
    rec["norm_ema"] = list(state_after["ema"])
    rec["norm_next"] = list(nxt)
    rec.update({"refine_weight": refine_weight, "refine_ce": _ratio(t["Sr0"], t["Rr0"]),
                "refine_h": _ratio(t["Sr1"], t["Rr1"]), "refine_a0": _ratio(t["ra0"], n_ref),
                "refine_a1": _ratio(t["ra1"], n_ref), "coverage": _ratio(base["covered"], base["sup_slots"]),
                "refine_eligible": _ratio(t["n_elig"], n_ref), "refine_loss": _ratio(t["Gr"], n_valid)})
    for m in WEIGHT_REPORT_SLOTS:
        rec[f"rw0_slot{m}"] = _ratio(t[f"rr0_slot{m}"], anchors) if m < block else None
    for m in WEIGHT_REPORT_SLOTS:
        rec[f"rw1_slot{m}"] = _ratio(t[f"rr1_slot{m}"], anchors) if m < block else None
    return rec
