"""The global-batch plan: global batch = micro batch x grad accum x world size, the same for every GPU count.

The global batch is the config's ``seqs_per_step`` (32 sequences of 512 anchors). It, the lr schedule (a function
of the step only) and the step count (E = usable rows // global batch) never depend on the world size; only how the
global batch is cut over the ranks does:

    micro  sequences per forward/backward call on one rank
    accum  micro batches one rank runs, one after another, before the step's single all-reduce
    world  ranks over all nodes (nnodes x nproc_per_node)

The trainer's step function (:func:`jumpspec.train.jumpspec_step.sequence`) takes ONE sequence per forward/backward and
adds its loss SUMS into the float32 master gradients, so the only micro batch it runs is 1 (``SUPPORTED_MICRO``);
accum = global / world sequences per rank. Any (micro, accum) with micro x accum x world = global is arithmetically
feasible and is listed, but a micro batch the step function cannot run is refused like an infeasible one.

A world size that does not split the global batch evenly is refused before anything starts (the launcher calls the CLI
below before torchrun; the trainer calls :func:`plan` again before the model loads), with the feasible
combinations printed. Standard library only (the launcher runs it on the host python).

    python3 -m jumpspec.train.batch_plan --global-batch 32 --world 16 [--micro M] [--accum A]
    python3 -m jumpspec.train.batch_plan --config CFG.json --nnodes 4 --nproc-per-node 4
    python3 -m jumpspec.train.batch_plan --global-batch 32 --table 8 16 32

Exit 0 and one JSON line (the plan) when feasible; exit 2 and the refusal (with the feasible combinations) otherwise.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict, dataclass

SUPPORTED_MICRO = (1,)          # jumpspec_step.sequence: one sequence per forward/backward
ENV_MICRO, ENV_ACCUM = "JUMPSPEC_MICRO_BATCH", "JUMPSPEC_GRAD_ACCUM"


class BatchPlanError(ValueError):
    """The world size (or the requested micro / accum) cannot give the fixed global batch."""


@dataclass(frozen=True)
class BatchPlan:
    global_batch: int
    world: int
    micro: int
    accum: int

    @property
    def per_rank(self) -> int:
        return self.micro * self.accum

    def as_dict(self) -> dict:
        return {**asdict(self), "per_rank": self.per_rank}

    def line(self) -> str:
        return (f"global batch {self.global_batch} = micro {self.micro} x accum {self.accum} x world {self.world} "
                f"({self.per_rank} sequences per rank per step)")


def _pos_int(name: str, v) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or v < 1:
        raise BatchPlanError(f"{name} must be an integer >= 1, got {v!r}")
    return v


def factors(n: int) -> list[int]:
    n = _pos_int("n", n)
    return [d for d in range(1, n + 1) if n % d == 0]


def feasible(global_batch: int, world: int) -> list[tuple[int, int]]:
    """Every (micro, accum) with micro x accum x world = global_batch, micro ascending (empty if world does not split
    the global batch)."""
    g, w = _pos_int("global_batch", global_batch), _pos_int("world", world)
    if g % w:
        return []
    per = g // w
    return [(m, per // m) for m in factors(per)]


def feasible_worlds(global_batch: int, max_world: int | None = None) -> list[int]:
    """The world sizes that split the global batch evenly (up to ``max_world``)."""
    g = _pos_int("global_batch", global_batch)
    return [w for w in factors(g) if max_world is None or w <= max_world]


def guidance(global_batch: int, supported_micro=SUPPORTED_MICRO) -> str:
    """The valid choices, stated once in every refusal."""
    ws = feasible_worlds(global_batch)
    runnable = [(w, m, global_batch // w // m) for w in ws for m in supported_micro if (global_batch // w) % m == 0]
    return (f"The global batch is fixed at {global_batch} sequences (it fixes the steps per epoch and the lr schedule; "
            f"the GPU count never changes it). Valid GPU counts: {'/'.join(map(str, ws))} (at most {global_batch}), "
            f"each with micro {'/'.join(map(str, supported_micro))} and accum = {global_batch} / world: "
            + ", ".join(f"{w} GPUs -> micro {m} x accum {a}" for w, m, a in runnable) + ".")


def describe(global_batch: int, world: int, supported_micro=SUPPORTED_MICRO) -> str:
    """The feasible combinations at ``world`` (or, when there is none, the world sizes that have one)."""
    combos = feasible(global_batch, world)
    if not combos:
        ws = feasible_worlds(global_batch)
        return (f"world {world}: no (micro, accum) gives global batch {global_batch} ({global_batch} % {world} = "
                f"{global_batch % world}). Feasible world sizes: {ws}; at 8/16/32 GPUs: "
                + "; ".join(f"world {w}: " + ", ".join(f"(micro {m}, accum {a})" for m, a in feasible(global_batch, w))
                            for w in (8, 16, 32) if global_batch % w == 0))
    lines = [f"world {world}: feasible (micro, accum) for global batch {global_batch}:"]
    for m, a in combos:
        tag = "runnable" if m in supported_micro else "not runnable: the step function runs micro batch 1 only"
        lines.append(f"  (micro {m}, accum {a})  {m} x {a} x {world} = {global_batch}  [{tag}]")
    return "\n".join(lines)


def plan(global_batch: int, world: int, micro: int | None = None, accum: int | None = None,
         supported_micro=SUPPORTED_MICRO) -> BatchPlan:
    """The plan for ``world`` ranks, or :class:`BatchPlanError` (with :func:`describe`'s text) when micro x accum x
    world cannot equal the global batch, or the micro batch is not one the step function runs. Unset micro: the
    largest supported micro batch that splits the per-rank share evenly; unset accum: per-rank share / micro."""
    g, w = _pos_int("global_batch", global_batch), _pos_int("world", world)
    if micro is not None:
        _pos_int("micro", micro)
    if accum is not None:
        _pos_int("accum", accum)
    if w > g:
        raise BatchPlanError(f"refused: world size {w} is larger than the global batch {g} (every rank needs at least "
                             f"one sequence per step). " + guidance(g, supported_micro) + "\n" + describe(g, w, supported_micro))
    if g % w:
        raise BatchPlanError(f"refused: world size {w} does not split the global batch {g} evenly. "
                             + guidance(g, supported_micro) + "\n" + describe(g, w, supported_micro))
    per = g // w
    if micro is None:
        if accum is not None:
            if per % accum:
                raise BatchPlanError(f"refused: accum {accum} does not split the {per} sequences per rank evenly at world {w}.\n"
                                     + describe(g, w, supported_micro))
            micro = per // accum
        else:
            ok = [m for m in supported_micro if per % m == 0]
            if not ok:
                raise BatchPlanError(f"refused: no supported micro batch {tuple(supported_micro)} splits the {per} "
                                     f"sequences per rank at world {w}.\n" + describe(g, w, supported_micro))
            micro = max(ok)
    if accum is None:
        if per % micro:
            raise BatchPlanError(f"refused: micro {micro} does not split the {per} sequences per rank evenly at world {w}.\n"
                                 + describe(g, w, supported_micro))
        accum = per // micro
    if micro * accum * w != g:
        raise BatchPlanError(f"refused: micro {micro} x accum {accum} x world {w} = {micro * accum * w} != global batch "
                             f"{g}.\n" + describe(g, w, supported_micro))
    if micro not in supported_micro:
        raise BatchPlanError(f"refused: micro batch {micro} is not runnable (supported: {tuple(supported_micro)}).\n"
                             + describe(g, w, supported_micro))
    return BatchPlan(g, w, micro, accum)


def env_int(name: str, env=None) -> int | None:
    v = (os.environ if env is None else env).get(name, "")
    if v == "":
        return None
    try:
        return int(v)
    except ValueError:
        raise BatchPlanError(f"{name}={v!r} is not an integer") from None


def plan_from_env(global_batch: int, world: int, env=None) -> BatchPlan:
    """:func:`plan` with micro / accum from JUMPSPEC_MICRO_BATCH / JUMPSPEC_GRAD_ACCUM (unset: derived)."""
    return plan(global_batch, world, env_int(ENV_MICRO, env), env_int(ENV_ACCUM, env))


def table(global_batch: int, worlds=(8, 16, 32), supported_micro=SUPPORTED_MICRO) -> str:
    return "\n".join(describe(global_batch, w, supported_micro) for w in worlds)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="global batch = micro x accum x world (fixed for every world size)")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--global-batch", type=int)
    src.add_argument("--config", help="a trainer config: its seqs_per_step is the global batch")
    ap.add_argument("--world", type=int)
    ap.add_argument("--nnodes", type=int)
    ap.add_argument("--nproc-per-node", type=int)
    ap.add_argument("--micro", type=int, default=None, help=f"default: env {ENV_MICRO}, else derived")
    ap.add_argument("--accum", type=int, default=None, help=f"default: env {ENV_ACCUM}, else derived")
    ap.add_argument("--table", type=int, nargs="*", default=None, help="print the feasible combinations at these worlds")
    a = ap.parse_args(argv)
    try:
        if a.config:
            with open(a.config, encoding="utf-8") as fh:
                g = json.load(fh).get("seqs_per_step", 32)
        else:
            g = a.global_batch
        if a.table is not None:
            print(table(g, a.table or (8, 16, 32)))
            return 0
        world = a.world
        if world is None:
            if a.nnodes is None or a.nproc_per_node is None:
                ap.error("give --world, or --nnodes and --nproc-per-node")
            world = _pos_int("nnodes", a.nnodes) * _pos_int("nproc_per_node", a.nproc_per_node)
        micro = a.micro if a.micro is not None else env_int(ENV_MICRO)
        accum = a.accum if a.accum is not None else env_int(ENV_ACCUM)
        p = plan(g, world, micro, accum)
    except BatchPlanError as e:
        print(f"batch plan: {e}", file=sys.stderr)
        return 2
    print(json.dumps(p.as_dict()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
