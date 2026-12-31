"""Training rows: the shard reader, anchors, labels, the epoch order and the rank assignment.

Shards (written by :mod:`jumpspec.train.prepare_data` / :mod:`jumpspec.train.corpus600k`): ``shard-NNNNN.ids.npy`` (int32,
rows concatenated) and ``shard-NNNNN.meta.npz`` (offsets [n + 1], prompt_len, category, ...). A row is
``prompt_ids + response_ids + [<|im_end|>]``; ``ids[prompt_len]`` is the first response token.

Anchor convention (block NS = 15): slot m of a block anchored at s sits at s + 1 + m and predicts ids[s + 2 + m]; s is
valid when ``prompt_len - 1 <= s`` and ``s + NS + 1 < len``.

Epoch order: draw i (0-based over the run) reads position ``i % n`` of epoch ``i // n``'s permutation
``default_rng([0x0E0C, seed, epoch]).permutation(n)`` of the n usable rows; sequence k of step t is draw
``(t - 1) * seqs_per_step + k``. So rows are a pure function of (seed, step, k): independent of the world size, and a
resumed or continued run needs no data state besides the step.

Rank assignment (:func:`assign_equal`, used by the trainer): every rank takes exactly seqs_per_step / world sequences
(the batch plan: micro x accum x world = seqs_per_step, :mod:`jumpspec.train.batch_plan`), most expensive first to the
least loaded rank that still has room; round robin when that is better. The loss is a global sum over the step's
sequences, so the assignment only changes the floating-point summation order. A world size that does not split
seqs_per_step is refused before the run starts. (:func:`assign`, a split that allows uneven counts, is used by the tests.)
"""

from __future__ import annotations

import glob
import math
import os

import numpy as np

NS = 15
IGNORE = -100
EPOCH_TAG = 0x0E0C


def anchor_bounds(prompt_len: int, length: int, ns: int = NS) -> tuple[int, int]:
    return prompt_len - 1, length - ns - 2


def sample_anchors(rng: np.random.Generator, prompt_len: int, length: int, k: int, ns: int = NS) -> np.ndarray:
    """k anchors of one row without replacement (capped at the number available), sorted."""
    lo, hi = anchor_bounds(prompt_len, length, ns)
    n = hi - lo + 1
    if n <= 0:
        raise ValueError(f"no valid anchor: prompt_len={prompt_len}, len={length}, ns={ns}")
    pick = rng.choice(n, size=min(k, n), replace=False)
    return np.sort(np.asarray(pick, dtype=np.int64)) + lo


def check_anchors(anchors, prompt_len: int, length: int, block: int) -> None:
    a = np.asarray(anchors, dtype=np.int64)
    if len(a) == 0 or (np.diff(a) <= 0).any() or a[0] < prompt_len - 1 or a[-1] + block + 1 >= length:
        raise ValueError(f"anchors break the contract (prompt_len {prompt_len}, len {length}, block {block})")


def block_labels(ids, prompt_len: int, anchors, block: int) -> np.ndarray:
    """``[A, block]`` int64: ids[s + 2 + m], or IGNORE outside [prompt_len, len)."""
    ids = np.asarray(ids)
    idx = np.asarray(anchors, dtype=np.int64).reshape(-1, 1) + 2 + np.arange(block, dtype=np.int64)[None, :]
    ok = (idx >= prompt_len) & (idx < len(ids))
    out = np.full(idx.shape, IGNORE, dtype=np.int64)
    out[ok] = ids[idx[ok]]
    return out


class TrainShards:
    """Every shard of one split (token arrays memory-mapped)."""

    def __init__(self, path, ns: int = NS) -> None:
        self.path = str(path)
        prefixes = sorted(p[: -len(".meta.npz")] for p in glob.glob(os.path.join(glob.escape(self.path), "*.meta.npz")))
        if not prefixes:
            raise FileNotFoundError(f"no *.meta.npz shards under {self.path}")
        self._ids, offs, lens, plen, shard = [], [], [], [], []
        for k, p in enumerate(prefixes):
            ids = np.load(p + ".ids.npy", mmap_mode="r")
            with np.load(p + ".meta.npz") as m:
                o = m["offsets"]
                if int(o[-1]) != len(ids):
                    raise ValueError(f"{p}: offsets end at {int(o[-1])}, ids has {len(ids)}")
                self._ids.append(ids)
                offs.append(o[:-1])
                lens.append(o[1:] - o[:-1])
                plen.append(m["prompt_len"])
                shard.append(np.full(len(o) - 1, k, dtype=np.int32))
        self.offset = np.concatenate(offs).astype(np.int64)
        self.length = np.concatenate(lens).astype(np.int64)
        self.prompt_len = np.concatenate(plen).astype(np.int64)
        self.shard = np.concatenate(shard)
        self.n_anchors = np.maximum(0, self.length - ns - 2 - (self.prompt_len - 1) + 1)
        self.eligible = np.flatnonzero(self.n_anchors > 0)
        if len(self.eligible) == 0:
            raise ValueError(f"{self.path}: no row has a valid anchor at ns={ns}")

    def __len__(self) -> int:
        return len(self.offset)

    def get(self, i: int) -> tuple[np.ndarray, int]:
        k, a = int(self.shard[i]), int(self.offset[i])
        return np.asarray(self._ids[k][a: a + int(self.length[i])], dtype=np.int64), int(self.prompt_len[i])


def usable_rows(shards: TrainShards, max_len: int, block: int) -> np.ndarray:
    length = np.minimum(shards.length[shards.eligible], max_len)
    keep = length - block - 2 >= shards.prompt_len[shards.eligible] - 1
    rows = shards.eligible[keep]
    if len(rows) == 0:
        raise ValueError(f"{shards.path}: no row keeps a valid anchor after the max_len cut")
    return rows


def steps_per_epoch(shards: TrainShards, max_len: int, block: int, seqs_per_step: int) -> int:
    return len(usable_rows(shards, max_len, block)) // seqs_per_step


class EpochOrder:
    def __init__(self, shards: TrainShards, max_len: int, block: int, seed: int) -> None:
        self.rows, self.seed = usable_rows(shards, max_len, block), int(seed)
        self._epoch, self._perm = -1, None

    def __len__(self) -> int:
        return len(self.rows)

    def permutation(self, epoch: int) -> np.ndarray:
        if epoch != self._epoch:
            self._perm = np.random.default_rng([EPOCH_TAG, self.seed, epoch]).permutation(len(self.rows))
            self._epoch = epoch
        return self._perm

    def row(self, draw: int) -> int:
        n = len(self.rows)
        epoch, j = int(draw) // n, int(draw) % n
        return int(self.rows[self.permutation(epoch)[j]])


def draw_index(step: int, k: int, seqs_per_step: int) -> int:
    return (step - 1) * seqs_per_step + k


def sequence_cost(length: int, prompt_len: int, max_len: int, block: int, anchors: int, mask_chunk: int) -> float:
    """A host-only cost model of one training sequence (only the ranking matters): the context pass grows with the
    length, the MASK rows with the anchors."""
    T = min(int(length), int(max_len))
    n = max(0, T - block - 2 - (int(prompt_len) - 1) + 1)
    a = min(n, anchors)
    passes = math.ceil(a / mask_chunk) if a else 0
    return 30.0 + 0.035 * T + 0.75 * a + 8.0 * passes


def assign(costs, world: int) -> list[list[int]]:
    """Each rank's sequence indices (longest first to the least loaded rank; round robin when no worse); ascending."""
    if isinstance(world, bool) or not isinstance(world, int) or world < 1:
        raise ValueError(f"world must be an integer >= 1, got {world!r}")
    costs = [float(c) for c in costs]
    load, mine = [0.0] * world, [[] for _ in range(world)]
    for k in sorted(range(len(costs)), key=lambda i: (-costs[i], i)):
        r = min(range(world), key=lambda j: (load[j], j))
        mine[r].append(k)
        load[r] += costs[k]
    rr = [list(range(r, len(costs), world)) for r in range(world)]
    if max(sum(costs[k] for k in m) for m in rr) < max(load):
        return rr
    return [sorted(m) for m in mine]


def assign_equal(costs, world: int) -> list[list[int]]:
    """Each rank's sequence indices when every rank takes exactly len(costs) / world sequences (the batch plan's
    micro x accum; :mod:`jumpspec.train.batch_plan`): longest first to the least loaded rank that still has room; round
    robin when that is strictly better; ascending. Every index goes to exactly one rank. The loss is a global sum, so the
    assignment only changes the floating-point summation order, never which sequences make up the step."""
    if isinstance(world, bool) or not isinstance(world, int) or world < 1:
        raise ValueError(f"world must be an integer >= 1, got {world!r}")
    costs = [float(c) for c in costs]
    if len(costs) % world:
        raise ValueError(f"{len(costs)} sequences do not split evenly over world {world} (batch_plan refuses this)")
    cap = len(costs) // world
    load, mine = [0.0] * world, [[] for _ in range(world)]
    for k in sorted(range(len(costs)), key=lambda i: (-costs[i], i)):
        r = min((j for j in range(world) if len(mine[j]) < cap), key=lambda j: (load[j], j))
        mine[r].append(k)
        load[r] += costs[k]
    rr = [list(range(r, len(costs), world)) for r in range(world)]
    if max(sum(costs[k] for k in m) for m in rr) < max(load):
        return rr
    return [sorted(m) for m in mine]
