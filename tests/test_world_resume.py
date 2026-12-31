"""Checkpoint / resume across a changed world size (gloo, CPU, float64 tiny model).

Reference R: world 2, steps 1..12 without a break. Changed run X in ONE output dir: world 2 for steps 1..3, resumed at
world 4 for steps 4..6 (2 -> 4), at world 2 for steps 7..9 (4 -> 2), at world 1 for steps 10..12 (2 -> 1); a
checkpoint every 3 steps. A third run Y goes 4 -> 2 from the start (world 4 for 1..6, world 2 for 7..12) with
``--resume-from`` into a NEW output dir. The corpus has 40 rows at 4 sequences per step, so the runs cross the epoch
boundary (a new permutation) before step 12. Compared at step 12 (both runs' last checkpoint) and per step:

* optimizer: every AdamW tensor (exp_avg, exp_avg_sq) and step count; the masters; both normalizers;
* scheduler: the lr applied at every step (exactly equal: a function of the step only);
* data: the rows of every step (exactly equal), every step present once, each row of a step run by exactly one rank
  (the trainer's own per-step check), each epoch a permutation of the usable rows (none repeated, none skipped);
* RNG: the data RNG state (the per-sequence anchor / temperature seeds) exactly equal, the torch CPU RNG equal.

Only the floating-point summation order differs between world sizes, and the training dynamics amplify it: two
UNCHANGED runs at world 2 and world 4 (or 1) already differ by ~1.5e-9 in the masters at step 12 (float64; 1e-13 at
step 3), while same-world runs are bit-identical. So tensors are compared at TOL = 1e-7 relative to max(1, scale),
and the masters at step 12 must also lie within 10 x the measured drift between unchanged world-2 and world-4 runs.
A resume that drops the optimizer state or the data RNG state misses by ~1e-2 (checked by mutation)."""

from __future__ import annotations

import json
import os
import socket
from collections import Counter

import numpy as np
import torch
import torch.multiprocessing as mp

from _train_worker import gloo_worker_kw, run, solo_worker_kw, tiny_cfg, write_shards
from _util import close
from jumpspec.train import batch_plan as BP
from jumpspec.train.data import EpochOrder, TrainShards

TOL = 1e-7


def _max_err(a: dict, b: dict) -> float:
    return max(float((a[n] - b[n]).abs().max()) for n in a)


def _data(root):
    write_shards(root / "train", 40, seed=1)
    write_shards(root / "heldout", 6, seed=2)


def _port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _gloo(world: int, cfg: dict, out, **kw) -> None:
    if world == 1:      # a world-1 leg in a fresh process too (no process group)
        mp.start_processes(solo_worker_kw, args=(cfg, str(out), kw), nprocs=1, start_method="spawn")
        return
    mp.start_processes(gloo_worker_kw, args=(world, _port(), cfg, str(out), kw), nprocs=world, start_method="spawn")


def _recs(out) -> list[dict]:
    return [json.loads(x) for x in (out / "metrics.jsonl").read_text().splitlines()]


def _state(out, step: int) -> dict:
    return torch.load(out / f"ckpt-{step:08d}" / "trainer.pt", map_location="cpu", weights_only=False)


def _close_tree(a, b, what: str) -> None:
    if isinstance(a, torch.Tensor):
        assert a.dtype == b.dtype and a.shape == b.shape, what
        if a.is_floating_point():
            close(b, a, TOL, what)
        else:
            assert torch.equal(a, b), what
    elif isinstance(a, dict):
        assert set(a) == set(b), what
        for k in a:
            _close_tree(a[k], b[k], f"{what}.{k}")
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), what
        for i, (x, y) in enumerate(zip(a, b)):
            _close_tree(x, y, f"{what}[{i}]")
    elif isinstance(a, float):
        assert abs(a - b) <= TOL * max(1.0, abs(a)), (what, a, b)
    else:
        assert a == b, (what, a, b)


def test_resume_across_world_sizes_2_4_2_1_and_4_2(tmp_path):
    _data(tmp_path)
    cfg = tiny_cfg(tmp_path, steps=12, ckpt_every=3, keep_last=0)
    ref, chg = tmp_path / "ref", tmp_path / "chg"
    _gloo(2, cfg, ref)
    _gloo(2, cfg, chg, stop_after=3)
    assert (chg / "ckpt-00000003").exists() and not (chg / "ckpt-00000004").exists()
    _gloo(4, cfg, chg, resume=True, stop_after=6)
    _gloo(2, cfg, chg, resume=True, stop_after=9)
    _gloo(1, cfg, chg, resume=True)
    y1, y2 = tmp_path / "y4", tmp_path / "y2"
    _gloo(4, cfg, y1, stop_after=6)
    _gloo(2, cfg, y2, resume_from=y1 / "ckpt-00000006")
    r4 = tmp_path / "r4"                       # an unchanged world-4 run: the drift that world sizes cause by themselves
    _gloo(4, cfg, r4)
    drift = _max_err(_state(ref, 12)["masters"], _state(r4, 12)["masters"])
    assert drift < 1e-8, drift
    for run_ in (chg, y2):
        assert _max_err(_state(ref, 12)["masters"], _state(run_, 12)["masters"]) <= 10 * max(drift, 1e-12), run_.name
    _check_against_reference(tmp_path, cfg, ref, y2, legs=[], first=7, worlds={7: 2})
    assert _state(y2, 12)["layout"]["world_size"] == 2 and _recs(y2)[0]["saved_world_size"] == 4
    _close_tree(_state(ref, 6)["masters"], _state(y1, 6)["masters"], "y4 masters@6")
    _close_tree(_state(ref, 6)["optimizer"]["state"], _state(y1, 6)["optimizer"]["state"], "y4 optimizer@6")
    _check_against_reference(tmp_path, cfg, ref, chg, legs=[(3, 2, 4), (6, 4, 2), (9, 2, 1)], first=1,
                             worlds={1: 2, 4: 4, 7: 2, 10: 1})


def test_world_size_changes_across_the_epoch_boundary_in_the_restart_warmup(tmp_path):
    """Epoch 1 at world 2 to E; epoch 2 (epoch_schedule restart, warmup 3) continued at world 4, stopped in the warmup
    at E + 1, resumed at world 1 to 2E. Against an unchanged world-2 run: the lr of every step exactly (a function of
    the step only: E + v has the lr of step v), the rows exactly, the masters within the world-size drift."""
    from jumpspec.train.trainer import epochs_config, lr_at, validate

    _data(tmp_path)
    E = 4
    e1 = tiny_cfg(tmp_path, steps=E, warmup_steps=3, ckpt_every=1, keep_last=0, checkpoint_steps=[E])
    e2 = epochs_config(e1, E, epochs=2)
    r1, r2, x = tmp_path / "r1", tmp_path / "r2", tmp_path / "x"
    _gloo(2, e1, r1)
    _gloo(2, e2, r2, continue_from=r1 / f"ckpt-{E:08d}")
    _gloo(4, e2, x, continue_from=r1 / f"ckpt-{E:08d}", stop_after=E + 1)
    assert (x / f"ckpt-{E + 1:08d}").exists() and not (x / f"ckpt-{E + 2:08d}").exists()
    _gloo(1, e2, x, resume=True)
    ra, rb = _recs(r2), _recs(x)
    assert [(r["event"], r["step"], r["saved_world_size"], r["world_size"]) for r in rb if r["event"] != "train"
            and "saved_world_size" in r] == [("continue", E, 2, 4), ("resume", E + 1, 4, 1)]
    ta = {r["step"]: r for r in ra if r["event"] == "train"}
    tb = {r["step"]: r for r in rb if r["event"] == "train"}
    assert sorted(tb) == sorted(ta) == list(range(E + 1, 2 * E + 1))
    assert [tb[s]["world_size"] for s in sorted(tb)] == [4, 1, 1, 1]
    v1 = validate(e1)
    for s in sorted(ta):
        assert tb[s]["lr"] == ta[s]["lr"] == lr_at(s - E, v1), s
        assert tb[s]["rows"] == ta[s]["rows"], s
    assert abs(ta[E + 1]["lr"] - 1e-2 / 3) < 1e-17 and abs(ta[E + 3]["lr"] - 1e-2) < 1e-17 and ta[2 * E]["lr"] == 0.0
    a, b = _state(r2, 2 * E), _state(x, 2 * E)
    assert a["config"]["epoch_schedule"] == b["config"]["epoch_schedule"] == "restart"
    _close_tree(a["masters"], b["masters"], "masters@2E")
    _close_tree(a["optimizer"]["state"], b["optimizer"]["state"], "optimizer@2E")
    assert a["data_rng"] == b["data_rng"] and b["layout"]["world_size"] == 1


def _check_against_reference(tmp_path, cfg, ref, chg, legs, first, worlds):

    # --- checkpoints at step 12: optimizer, masters, normalizers, RNG, step
    a, b = _state(ref, 12), _state(chg, 12)
    assert a["step"] == b["step"] == 12
    _close_tree(a["masters"], b["masters"], "masters")
    oa, ob = a["optimizer"], b["optimizer"]
    assert oa["param_groups"] == ob["param_groups"]                    # lr, lr_mult, betas, ... per group
    assert set(oa["state"]) == set(ob["state"])
    for i in oa["state"]:
        assert int(oa["state"][i]["step"]) == int(ob["state"][i]["step"]) == 12
        _close_tree(oa["state"][i], ob["state"][i], f"optimizer.state[{i}]")
    _close_tree(a["norm_state"], b["norm_state"], "norm_state")
    _close_tree(a["aux_norm_state"], b["aux_norm_state"], "aux_norm_state")
    assert a["data_rng"] == b["data_rng"]                               # exactly: the next step's seeds
    assert torch.equal(a["torch_rng"], b["torch_rng"])
    assert a["layout"]["world_size"] == 2
    w_end = worlds[max(worlds)]
    assert b["layout"]["batch_plan"] == {"global_batch": 4, "world": w_end, "micro": 1, "accum": 4 // w_end,
                                         "per_rank": 4 // w_end}
    for s in range(max(first + 2, 3), 13, 3):         # every intermediate checkpoint agrees too
        _close_tree(_state(ref, s)["masters"], _state(chg, s)["masters"], f"masters@{s}")
        _close_tree(_state(ref, s)["optimizer"]["state"], _state(chg, s)["optimizer"]["state"], f"optimizer@{s}")
        assert _state(ref, s)["data_rng"] == _state(chg, s)["data_rng"], s
        w = worlds[max(k for k in worlds if k <= s)]
        assert _state(chg, s)["layout"]["batch_plan"]["accum"] == 4 // w, s

    # --- per step: lr, rows, loss
    ra, rb = _recs(ref), _recs(chg)
    ta = {r["step"]: r for r in ra if r["event"] == "train"}
    steps_b = [r["step"] for r in rb if r["event"] == "train"]
    assert steps_b == list(range(first, 13))                             # no step repeated, none skipped
    tb = {r["step"]: r for r in rb if r["event"] == "train"}
    assert [tb[s]["world_size"] for s in range(first, 13)] == [worlds[max(k for k in worlds if k <= s)]
                                                               for s in range(first, 13)]
    for s in range(first, 13):
        assert tb[s]["lr"] == ta[s]["lr"], s
        assert tb[s]["rows"] == ta[s]["rows"], s
        assert tb[s]["n_seq"] == 4 and len(tb[s]["rows"]) == 4
        assert abs(tb[s]["loss"] - ta[s]["loss"]) <= TOL * max(1.0, abs(ta[s]["loss"])), s
        assert abs(tb[s]["grad_norm"] - ta[s]["grad_norm"]) <= TOL * max(1.0, ta[s]["grad_norm"]), s
    res = [r for r in rb if r["event"] == "resume"]
    if legs:
        assert [(r["step"], r["saved_world_size"], r["world_size"]) for r in res] == legs
        for r in res:
            assert r["batch_plan"]["accum"] == 4 // r["world_size"]
            assert r["saved_batch_plan"]["accum"] == 4 // r["saved_world_size"]
    if first > 1:
        return

    # --- the data position against the epoch order: draws 0..47 in order, each epoch a permutation
    order = EpochOrder(TrainShards(tmp_path / "train", ns=cfg["block"]), cfg["max_len"], cfg["block"], cfg["seed"])
    n = len(order)
    drawn = [row for s in range(1, 13) for row in tb[s]["rows"]]
    assert drawn == [order.row(i) for i in range(48)]
    assert n < 48, "the test must cross an epoch boundary"
    assert sorted(drawn[:n]) == sorted(int(r) for r in order.rows)           # epoch 0: every usable row exactly once
    assert max(Counter(drawn[n:]).values()) == 1                              # epoch 1 so far: no repeat
    assert Counter(drawn) == Counter(row for s in range(1, 13) for row in ta[s]["rows"])


def test_world_size_that_does_not_split_the_batch_is_refused_before_loading(tmp_path):
    _data(tmp_path)
    cfg = tiny_cfg(tmp_path, steps=3)
    run(cfg, str(tmp_path / "a"), stop_after=1)
    old = os.environ.get("WORLD_SIZE")
    os.environ["WORLD_SIZE"] = "3"            # refused before the rendezvous (no process group is started)
    try:
        run(cfg, str(tmp_path / "a"), resume=True)
        raise AssertionError("world 3 with 4 sequences per step must be refused")
    except BP.BatchPlanError as e:
        assert "world size 3 does not split the global batch 4 evenly" in str(e) and "Feasible world sizes: [1, 2, 4]" in str(e)
    finally:
        if old is None:
            os.environ.pop("WORLD_SIZE", None)
        else:
            os.environ["WORLD_SIZE"] = old
    assert [json.loads(x)["event"] for x in (tmp_path / "a/metrics.jsonl").read_text().splitlines()].count("resume") == 0


def test_each_row_runs_on_exactly_one_rank(tmp_path):
    """The trainer's per-step check: a rank assignment that doubles or drops a sequence stops the run."""
    import jumpspec.train.trainer as T

    _data(tmp_path)
    cfg = tiny_cfg(tmp_path, steps=2)
    real = T.sequence_indices
    for bad in ([0, 0, 1, 2], [0, 1, 2, 2]):
        T.sequence_indices = lambda *a, _b=bad, **k: list(_b)
        try:
            run(cfg, str(tmp_path / f"x{bad[-1]}{bad[1]}"))
            raise AssertionError(f"{bad} must stop the run")
        except RuntimeError as e:
            assert "exactly once" in str(e)
        finally:
            T.sequence_indices = real
    T.sequence_indices = lambda *a, **k: [0, 1, 2]
    try:
        run(cfg, str(tmp_path / "short"))
        raise AssertionError("a rank with fewer sequences than its plan must stop the run")
    except RuntimeError as e:
        assert "batch plan says 4" in str(e)
    finally:
        T.sequence_indices = real


def test_training_draws_nothing_from_the_torch_rng(tmp_path):
    """Why a checkpoint's single torch RNG state is enough at any world size: a step leaves the torch RNG as it was
    (all randomness comes from data_rng, identical on every rank)."""
    _data(tmp_path)
    cfg = tiny_cfg(tmp_path, steps=2)
    from _train_worker import tiny_target
    from jumpspec.train.trainer import train

    tgt = tiny_target()
    torch.manual_seed(123)
    before = torch.get_rng_state()
    import jumpspec.model.jumpspec as EN

    real_init = EN.JumpSpec.__init__

    def init_then_mark(self, *a, **k):     # the model's init seeds torch; mark the state right after it
        real_init(self, *a, **k)
        init_then_mark.after = torch.get_rng_state().clone()

    EN.JumpSpec.__init__ = init_then_mark
    try:
        train(cfg, tmp_path / "r", target=tgt, quiet=True)
    finally:
        EN.JumpSpec.__init__ = real_init
    assert not torch.equal(before, init_then_mark.after)
    st = torch.load(tmp_path / "r/ckpt-00000002/trainer.pt", weights_only=False)
    assert torch.equal(st["torch_rng"], init_then_mark.after)
    np.testing.assert_equal(st["step"], 2)


def test_one_rank_failing_ends_every_rank_promptly(tmp_path):
    """A rank-local failure on one rank (missing held-out data while loading, an OOM inside a step, a checkpoint
    write that fails on rank 0) ends every rank at once with the failing rank's own error, instead of leaving the
    others in a collective until the process group timeout (120 s here, 3600 s by default)."""
    from _train_worker import failing_worker

    _data(tmp_path)
    cfg = tiny_cfg(tmp_path, steps=3, ckpt_every=1, keep_last=0)
    want = {"load": ("FileNotFoundError", 1), "step": ("OutOfMemoryError", 1), "save": ("OSError", 0)}
    for mode, (err, bad) in want.items():
        res = tmp_path / f"res_{mode}"
        res.mkdir()
        mp.start_processes(failing_worker, args=(2, _port(), cfg, str(tmp_path / f"o_{mode}"), mode, str(res)),
                           nprocs=2, start_method="spawn")
        got = {r: json.loads((res / f"rank{r}.json").read_text()) for r in (0, 1)}
        assert got[bad]["raised"] == err, (mode, got)
        assert got[1 - bad]["raised"] == "RuntimeError" and "failed" in got[1 - bad]["msg"], (mode, got)
        assert max(g["elapsed"] for g in got.values()) < 60, (mode, got)
