"""The global-batch plan (pure functions): global batch = micro x accum x world, fixed for every world size; errors
list the feasible combinations; the equal-count rank assignment."""

from __future__ import annotations

import contextlib
import io
import json
import os

import numpy as np

from jumpspec.train import batch_plan as BP
from jumpspec.train.data import assign, assign_equal


def _refused(fn, *a, **k) -> str:
    try:
        fn(*a, **k)
    except BP.BatchPlanError as e:
        return str(e)
    raise AssertionError(f"{fn.__name__}{a}{k} must be refused")


def test_feasible_combinations_at_8_16_32():
    assert BP.feasible(32, 8) == [(1, 4), (2, 2), (4, 1)]
    assert BP.feasible(32, 16) == [(1, 2), (2, 1)]
    assert BP.feasible(32, 32) == [(1, 1)]
    assert BP.feasible(32, 4) == [(1, 8), (2, 4), (4, 2), (8, 1)]
    assert BP.feasible(32, 24) == [] and BP.feasible(32, 64) == []
    assert BP.feasible_worlds(32) == [1, 2, 4, 8, 16, 32] and BP.feasible_worlds(32, 8) == [1, 2, 4, 8]


def test_plan_fixes_the_global_batch_for_every_world():
    for w, accum in ((1, 32), (2, 16), (4, 8), (8, 4), (16, 2), (32, 1)):
        p = BP.plan(32, w)
        assert (p.micro, p.accum, p.world, p.per_rank) == (1, accum, w, accum)
        assert p.micro * p.accum * p.world == 32 == p.global_batch
    # exhaustive: a plan exists exactly when the world splits the global batch evenly, and it always multiplies back
    for g in range(1, 65):
        for w in range(1, 70):
            if g % w == 0:
                p = BP.plan(g, w)
                assert p.micro * p.accum * p.world == g and p.micro in BP.SUPPORTED_MICRO
                assert all(m * a * w == g for m, a in BP.feasible(g, w))
            else:
                assert BP.feasible(g, w) == []
                _refused(BP.plan, g, w)


def test_errors_print_the_feasible_combinations():
    msg = _refused(BP.plan, 32, 24)
    assert "world size 24 does not split the global batch 32 evenly" in msg
    assert "Feasible world sizes: [1, 2, 4, 8, 16, 32]" in msg
    assert "world 8: (micro 1, accum 4), (micro 2, accum 2), (micro 4, accum 1)" in msg
    assert "world 16: (micro 1, accum 2), (micro 2, accum 1)" in msg and "world 32: (micro 1, accum 1)" in msg
    _refused(BP.plan, 32, 3)
    # world 64 (above the global batch) and world 12 (not a factor of 32): an error with the valid choices
    valid = ("Valid GPU counts: 1/2/4/8/16/32 (at most 32), each with micro 1 and accum = 32 / world: 1 GPUs -> micro 1 "
             "x accum 32, 2 GPUs -> micro 1 x accum 16, 4 GPUs -> micro 1 x accum 8, 8 GPUs -> micro 1 x accum 4, "
             "16 GPUs -> micro 1 x accum 2, 32 GPUs -> micro 1 x accum 1.")
    for w, why in ((64, "world size 64 is larger than the global batch 32"),
                   (12, "world size 12 does not split the global batch 32 evenly")):
        msg = _refused(BP.plan, 32, w)
        assert why in msg and valid in msg and "The global batch is fixed at 32 sequences" in msg, msg
    # requested combinations
    assert BP.plan(32, 8, accum=4) == BP.plan(32, 8, micro=1, accum=4) == BP.BatchPlan(32, 8, 1, 4)
    msg = _refused(BP.plan, 32, 8, micro=2)
    assert "not runnable" in msg and "(micro 2, accum 2)" in msg and "(micro 1, accum 4)  1 x 4 x 8 = 32  [runnable]" in msg
    assert "accum 3 does not split" in _refused(BP.plan, 32, 8, accum=3)
    assert "!= global batch 32" in _refused(BP.plan, 32, 8, micro=1, accum=2)
    assert "micro 3 does not split" in _refused(BP.plan, 32, 8, micro=3)
    for bad in (0, -1, True, 2.0):
        _refused(BP.plan, 32, bad)
    # a step function that ran micro 2 would make (2, 2) the default at world 8
    assert BP.plan(32, 8, supported_micro=(1, 2)) == BP.BatchPlan(32, 8, 2, 2)


def test_env_and_cli(tmp_path):
    assert BP.plan_from_env(32, 16, env={}) == BP.BatchPlan(32, 16, 1, 2)
    assert BP.plan_from_env(32, 16, env={BP.ENV_ACCUM: "2"}) == BP.BatchPlan(32, 16, 1, 2)
    _refused(BP.plan_from_env, 32, 16, env={BP.ENV_ACCUM: "4"})
    _refused(BP.plan_from_env, 32, 16, env={BP.ENV_MICRO: "x"})
    err, out = io.StringIO(), io.StringIO()
    with contextlib.redirect_stderr(err), contextlib.redirect_stdout(out):
        assert BP.main(["--global-batch", "32", "--world", "24"]) == 2
    assert "does not split" in err.getvalue() and "Feasible world sizes" in err.getvalue() and out.getvalue() == ""
    cfg = tmp_path / "c.json"
    cfg.write_text(json.dumps({"seqs_per_step": 32}))
    out = io.StringIO()
    old = {k: os.environ.pop(k, None) for k in (BP.ENV_MICRO, BP.ENV_ACCUM)}
    try:
        with contextlib.redirect_stdout(out):
            assert BP.main(["--config", str(cfg), "--nnodes", "4", "--nproc-per-node", "4"]) == 0
        assert json.loads(out.getvalue()) == {"global_batch": 32, "world": 16, "micro": 1, "accum": 2, "per_rank": 2}
        os.environ[BP.ENV_ACCUM] = "3"
        with contextlib.redirect_stderr(io.StringIO()):
            assert BP.main(["--config", str(cfg), "--world", "8"]) == 2
    finally:
        for k, v in old.items():
            os.environ.pop(k, None)
            if v is not None:
                os.environ[k] = v
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        assert BP.main(["--global-batch", "32", "--table", "8", "16", "32"]) == 0
    assert out.getvalue().count("[runnable]") == 3


def test_assign_equal_gives_each_rank_exactly_its_share():
    rng = np.random.default_rng(0)
    for _ in range(200):
        world = int(rng.choice([1, 2, 4, 8, 16, 32]))
        costs = rng.uniform(10, 700, size=32)
        got = assign_equal(costs, world)
        assert len(got) == world and all(len(m) == 32 // world for m in got)
        assert sorted(k for m in got for k in m) == list(range(32))          # each index once: none lost, none doubled
        assert all(m == sorted(m) for m in got)
    try:
        assign_equal([1.0] * 32, 3)
        raise AssertionError("an uneven split must be refused")
    except ValueError:
        pass
    # balance on spread costs at 4 per rank: the busiest rank stays within 1.25 x the mean load
    for _ in range(50):
        costs = rng.uniform(100, 700, size=32)
        loads = [sum(costs[k] for k in m) for m in assign_equal(costs, 8)]
        assert max(loads) <= 1.25 * float(np.mean(loads))
    # equal costs: round robin
    assert assign_equal([5.0] * 32, 8) == assign([5.0] * 32, 8) == [list(range(r, 32, 8)) for r in range(8)]
