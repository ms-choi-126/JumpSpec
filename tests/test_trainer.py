"""Trainer: lr schedules (epoch 1 and the epoch_schedule cycles of epochs 2-4: restart, continual), world-size
invariance (gloo, CPU), bit-identical resume, continuing epochs from a
checkpoint."""

from __future__ import annotations

import json
import shutil
import math
import socket

import numpy as np
import pytest
import torch
import torch.multiprocessing as mp

from _train_worker import gloo_worker, run, tiny_cfg, write_shards
from _util import close
from jumpspec.train.trainer import (DEFAULTS, Masters, continual_config, epochs_config, lr_at, optimizer_groups, set_lr,
                                  validate)


def _data(root):
    write_shards(root / "train", 40, seed=1)
    write_shards(root / "heldout", 6, seed=2)


def _port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_a_resume_refuses_changed_metadata(tmp_path):
    from _train_worker import write_corpus_manifest
    from jumpspec.train.prepare_data import npz_content_sha256
    from jumpspec.train.provenance import corpus_sha256

    write_shards(tmp_path / "train", 24, seed=1)
    write_shards(tmp_path / "heldout", 4, seed=2)
    path, meta = write_corpus_manifest(tmp_path, 6), tmp_path / "train/shard-00000.meta.npz"
    man = json.loads(path.read_text())
    man["splits"]["train"]["shards"][0]["meta_content_sha256"] = npz_content_sha256(meta)
    path.write_text(json.dumps(man))
    cfg = tiny_cfg(tmp_path, steps=6, ckpt_every=1, corpus_check="corpus600k")
    cfg["corpus_manifest_sha256"] = corpus_sha256(cfg)
    run(cfg, str(tmp_path / "a"), stop_after=1)
    with np.load(meta) as z:
        data = dict(z)
    np.savez(meta, **{**data, "prompt_len": data["prompt_len"] + 5})
    with pytest.raises(ValueError, match="differs from the manifest"):
        run(cfg, str(tmp_path / "a"), resume=True, stop_after=2)


def test_lr_schedules():
    base = {"target_snapshot": "x", "train_data": "x", "heldout_data": "x", "steps": 1000, "grad_clip": 1.0}
    cfg = validate(base)
    assert lr_at(0, cfg) == 0.0 and abs(lr_at(100, cfg) - 1.5e-4) < 1e-15 and abs(lr_at(200, cfg) - 3e-4) < 1e-15
    assert lr_at(1000, cfg) == 0.0 and 0 < lr_at(600, cfg) < 3e-4
    E = 1000
    c2 = validate(epochs_config(base, E, epochs=4, schedule="continual"))      # 4 epochs: by config only
    assert c2["epoch_schedule"] == "continual" and c2["lr_restart"] == continual_config(base, E)["lr_restart"]
    rs = c2["lr_restart"]
    assert c2["steps"] == 4 * E and rs["warmup"] == 10 and c2["checkpoint_steps"] == [1000, 2000, 3000, 4000]
    assert c2["r_lc_lr"] == 6e-4 and c2["lr"] == 3e-4
    # the lr actually applied to each group at the cycle peak: base 3e-5, lora_b x16, R_LC 6e-5
    ps = [torch.nn.Parameter(torch.zeros(1)) for _ in range(3)]
    opt = torch.optim.AdamW([{"params": [ps[0]], "lr_mult": 1.0}, {"params": [ps[1]], "lr_mult": 16.0},
                             {"params": [ps[2]], "lr_mult": c2["r_lc_lr"] / c2["lr"]}], lr=1.0)
    set_lr(opt, c2, E + 10)
    assert [abs(g["lr"] - want) < 1e-18 for g, want in zip(opt.param_groups, (3e-5, 4.8e-4, 6e-5))] == [True] * 3
    for k in range(3):
        f = E + k * E
        assert abs(lr_at(f + 1, c2) - 3e-6) < 1e-18 and abs(lr_at(f + 10, c2) - 3e-5) < 1e-18
        assert abs(lr_at(f + E, c2)) < 1e-20
    for s in range(0, E + 1, 37):   # up to from_step the epoch-1 schedule, bit for bit
        assert lr_at(s, c2) == lr_at(s, cfg)
    bad = dict(c2, checkpoint_steps=[1000, 2000])
    try:
        validate(bad)
        raise AssertionError("a missing cycle-end save must be refused")
    except ValueError:
        pass


def _cos(peak: float, warm: int, cyc: int, v: int) -> float:
    """Position v (1..cyc) of one cycle, written out: linear warmup to ``peak`` over ``warm`` steps, cosine to 0."""
    return peak * v / warm if v <= warm else peak * 0.5 * (1.0 + math.cos(math.pi * (v - warm) / (cyc - warm)))


def test_epoch_schedules_applied_group_lrs():
    """The lr AdamW applies to each group (the real optimizer_groups: base, lora_b x16, R_LC x r_lc_lr / lr = 2) at
    steps E-1, E, E+100, E+199, E+200, 2E-1 under both epoch_schedule values, against the formula written out.
    restart (the default) repeats the epoch-1 schedule in every epoch, bit for bit; continual starts lower."""
    base = {"target_snapshot": "x", "train_data": "x", "heldout_data": "x", "steps": 1000, "grad_clip": 1.0}
    E = 1000
    e1 = validate(base)
    assert epochs_config(base, E)["epoch_schedule"] == "restart" and e1["epoch_schedule"] is None
    four = validate(epochs_config(base, E, epochs=4))                # the default is 3 epochs; 4 by config
    assert four["steps"] == 4 * E and four["checkpoint_steps"] == [E, 2 * E, 3 * E, 4 * E]
    for n in (1, 5, "3", True):
        try:
            epochs_config(base, E, epochs=n)
            raise AssertionError(f"epochs={n!r} must be refused")
        except ValueError:
            pass
    named = {n: torch.nn.Parameter(torch.zeros(2)) for n in ("blk.lora_a", "blk.lora_b", "slot_embed", "r_lc.w")}
    m = Masters(named)
    cases = {"restart": (3e-4, 200), "continual": (3e-5, 10)}
    for sched, (peak, warm) in cases.items():
        c2 = validate(epochs_config(base, E, schedule=sched))
        assert c2["steps"] == 3 * E and c2["checkpoint_steps"] == [E, 2 * E, 3 * E]     # 3 epochs by default
        assert c2["lr_restart"] == {"from_step": E, "cosine_steps": E, "peak": peak, "warmup": warm, "cycle_steps": E}
        opt = torch.optim.AdamW(optimizer_groups(m, c2), lr=c2["lr"])
        assert [g["lr_mult"] for g in opt.param_groups] == [1.0, 16.0, 2.0]
        assert [len(g["params"]) for g in opt.param_groups] == [2, 1, 1]
        want = {E - 1: _cos(3e-4, 200, E, E - 1), E: 0.0}            # the end of epoch 1: the same in both
        for s in (E + 100, E + 199, E + 200, 2 * E - 1):
            want[s] = _cos(peak, warm, E, s - E)
        for s, w in want.items():
            set_lr(opt, c2, s)
            got = [g["lr"] for g in opt.param_groups]
            assert all(abs(x - w * k) <= 1e-12 * max(w * k, 1e-30) + 1e-22 for x, k in zip(got, (1, 16, 2))), \
                (sched, s, got, w)
        if sched == "restart":
            set_lr(opt, c2, E + 200)                                 # the epoch-2 peak = the epoch-1 peak
            assert [abs(g["lr"] - w) < 1e-15 for g, w in zip(opt.param_groups, (3e-4, 4.8e-3, 6e-4))] == [True] * 3
            for k in (1, 2):                                         # every epoch = epoch 1, bit for bit
                assert all(lr_at(k * E + v, c2) == lr_at(v, e1) for v in range(1, E + 1)), k
        else:
            set_lr(opt, c2, E + 10)
            assert [abs(g["lr"] - w) < 1e-16 for g, w in zip(opt.param_groups, (3e-5, 4.8e-4, 6e-5))] == [True] * 3
        assert all(lr_at(s, c2) == lr_at(s, e1) for s in range(0, E + 1))   # epoch 1 itself never changes
    # the record and lr_restart must agree; the record needs an lr_restart; only the two names
    r = epochs_config(base, E)
    for bad in (dict(r, epoch_schedule="continual"), dict(r, lr_restart=dict(r["lr_restart"], warmup=10)),
                dict(r, epoch_schedule="cosine"), dict(base, epoch_schedule="restart")):
        try:
            validate(bad)
            raise AssertionError(f"{bad} must be refused")
        except ValueError:
            pass
    assert DEFAULTS["epoch_schedule"] is None


def _gloo(world, cfg, root, name):
    out, res = str(root / f"{name}_w{world}"), str(root / f"{name}_w{world}.pt")
    mp.start_processes(gloo_worker, args=(world, _port(), cfg, out, res), nprocs=world, start_method="spawn")
    return torch.load(res, weights_only=False)


def test_world_size_invariance(tmp_path):
    """The batch plan splits the 4 sequences of a step evenly (world 2: 2 per rank, world 4: 1); world 3 (uneven, the
    source allowed it) is refused (tests/test_world_resume.py)."""
    _data(tmp_path)
    cfg = tiny_cfg(tmp_path, steps=2)
    ref = _gloo(1, cfg, tmp_path, "inv")
    for world in (2, 4):
        got = _gloo(world, cfg, tmp_path, "inv")
        for n, t in ref["masters"].items():
            close(got["masters"][n], t, 1e-11, f"world {world}: {n}")
        assert json.dumps(got["drv"]) is not None
        for a, b in zip(got["drv"]["ema"], ref["drv"]["ema"]):
            assert (a is None and b is None) or abs(a - b) < 1e-11


def test_resume_is_bit_identical(tmp_path):
    _data(tmp_path)
    cfg = tiny_cfg(tmp_path, steps=3)
    a = run(cfg, str(tmp_path / "a"))
    run(dict(cfg), str(tmp_path / "b"), stop_after=2)
    b = run(dict(cfg), str(tmp_path / "b"), resume=True)
    for n, t in a["masters"].state_dict().items():
        assert torch.equal(t, b["masters"].state_dict()[n]), n
    assert a["drv_norm"] == b["drv_norm"] and a["drv_norm_hc"] == b["drv_norm_hc"]


def test_continue_epochs_inherit_state(tmp_path):
    _data(tmp_path)
    e1 = tiny_cfg(tmp_path, steps=2)
    first = run(e1, str(tmp_path / "e1"))
    cont = continual_config(e1, 2, epochs=3, peak=3e-3)
    cont["lr_restart"]["warmup"] = 1
    res = run(cont, str(tmp_path / "e2"), continue_from=tmp_path / "e1" / "ckpt-00000002")
    recs = [json.loads(x) for x in (tmp_path / "e2" / "metrics.jsonl").read_text().splitlines()]
    assert recs[0]["event"] == "continue" and recs[0]["step"] == 2
    steps = [r for r in recs if r["event"] == "train"]
    assert [r["step"] for r in steps] == [3, 4, 5, 6]
    assert abs(steps[0]["lr"] - 3e-3) < 1e-15 and abs(steps[1]["lr"]) < 1e-18 and abs(steps[3]["lr"]) < 1e-18
    assert (tmp_path / "e2" / "ckpt-00000004").exists() and (tmp_path / "e2" / "ckpt-00000006").exists()
    assert res["masters"].names == first["masters"].names
    bad = dict(cont, rank=8)
    try:
        run(bad, str(tmp_path / "e2bad"), continue_from=tmp_path / "e1" / "ckpt-00000002")
        raise AssertionError("a non-schedule change must be refused")
    except (ValueError, RuntimeError):
        pass


def test_hc_fork_required():
    """The HC fork (x_L0[e], weight 1.0) trains the published decode rule fork=accepted: anything else is refused."""
    base = {"target_snapshot": "x", "train_data": "x", "heldout_data": "x", "steps": 10}
    assert validate(base)["hc_forks"] == 1 and validate(base)["hc_fork_weight"] == 1.0
    for bad in ({"hc_forks": 0}, {"hc_forks": 2}, {"hc_fork_weight": 0.5}):
        try:
            validate(dict(base, **bad))
            raise AssertionError(f"{bad} must be refused")
        except ValueError as e:
            assert "decode rule" in str(e)


@pytest.mark.parametrize("interrupted", [2, 4])
def test_a_resume_runs_the_evaluation_that_was_interrupted(tmp_path, monkeypatch, interrupted):
    """The checkpoint is saved before the evaluation, and after the last step no other step would evaluate."""
    from jumpspec.train import trainer as T

    _data(tmp_path)
    cfg = tiny_cfg(tmp_path, steps=4, ckpt_every=2, eval_every=2)

    def evals(out):
        records = [json.loads(line) for line in (tmp_path / out / "metrics.jsonl").read_text().splitlines()]
        return [r for r in records if r["event"] == "eval"]

    run(cfg, str(tmp_path / "whole"))
    evaluate, seen = T.evaluate, []

    def fails(*args):
        seen.append(None)
        if len(seen) == interrupted // 2:
            raise RuntimeError("stopped in the evaluation")
        return evaluate(*args)

    monkeypatch.setattr(T, "evaluate", fails)
    with pytest.raises(RuntimeError, match="stopped in the evaluation"):
        run(cfg, str(tmp_path / "cut"))
    monkeypatch.setattr(T, "evaluate", evaluate)
    for _ in range(2):                              # the second resume has nothing left to do
        run(cfg, str(tmp_path / "cut"), resume=True)
        assert evals("cut") == evals("whole") and [r["step"] for r in evals("cut")] == [2, 4]


def test_resume_reuses_the_saved_r_lc_basis(tmp_path):
    """Resume / continue rebuild R_LC from the checkpoint's basis (attach_from_checkpoint), never from the head."""
    import jumpspec.model.rlc as RLC

    _data(tmp_path)
    cfg = tiny_cfg(tmp_path, steps=4, ckpt_every=2)
    run(cfg, str(tmp_path / "a"), stop_after=2)
    saved = torch.load(tmp_path / "a/ckpt-00000002/adapters.pt", weights_only=True)["r_lc"]["basis"]
    real = RLC.build_transfer_basis

    def refuse(*a, **k):
        raise AssertionError("the basis was recomputed on resume")

    RLC.build_transfer_basis = refuse
    try:
        res = run(cfg, str(tmp_path / "a"), resume=True)
    finally:
        RLC.build_transfer_basis = real
    now = res["model"].r_lc.basis.state()
    assert set(now) == set(saved) and all(torch.equal(now[k], saved[k]) for k in saved)


def test_corpus600k_manifest_required_and_pinned_on_resume(tmp_path):
    """train_data must be the corpus600k selection (its manifest), the epoch must match it, and a resume on another
    corpus manifest is refused; the run manifest records the corpus sha256 and the code / machine record."""
    from _train_worker import write_corpus_manifest

    _data(tmp_path)
    cfg = tiny_cfg(tmp_path, steps=4, ckpt_every=2, corpus_check="corpus600k")
    try:
        run(cfg, str(tmp_path / "x"))
        raise AssertionError("a corpus without the corpus600k manifest must be refused")
    except ValueError as e:
        assert "corpus600k" in str(e)
    import hashlib

    def sha():
        return hashlib.sha256((tmp_path / "manifest.json").read_bytes()).hexdigest()

    man = write_corpus_manifest(tmp_path, steps=999)
    try:
        run(cfg, str(tmp_path / "s"))
        raise AssertionError("a config without the corpus manifest sha (stale) must be refused")
    except ValueError as e:
        assert "stale config" in str(e)
    cfg = dict(cfg, corpus_manifest_sha256=sha())
    try:
        run(cfg, str(tmp_path / "y"))
        raise AssertionError("an epoch that differs from the manifest must be refused")
    except ValueError as e:
        assert "corpus manifest" in str(e)
    write_corpus_manifest(tmp_path, steps=10)                 # 40 rows // 4 = 10
    cfg = dict(cfg, corpus_manifest_sha256=sha())
    run(cfg, str(tmp_path / "a"), stop_after=2)
    rec = json.loads((tmp_path / "a/manifest.json").read_text())
    assert len(rec["corpus_manifest_sha256"]) == 64 and "git" in rec["run"] and "triton" in rec["run"]
    m = json.loads(man.read_text())
    m["note"] = "another corpus"
    man.write_text(json.dumps(m))
    try:
        run(cfg, str(tmp_path / "a"), resume=True)          # the old config: refused as stale
        raise AssertionError("a config of the old corpus must be refused")
    except ValueError as e:
        assert "stale config" in str(e)
    cfg = dict(cfg, corpus_manifest_sha256=sha())             # a config of the new corpus: the checkpoint refuses
    try:
        run(cfg, str(tmp_path / "a"), resume=True)
        raise AssertionError("resume on another corpus must be refused")
    except ValueError as e:
        assert "another corpus" in str(e)


def test_keep_last_never_deletes_epoch_end_checkpoints(tmp_path):
    _data(tmp_path)
    cfg = tiny_cfg(tmp_path, steps=6, ckpt_every=1, keep_last=2, checkpoint_steps=[2])
    run(cfg, str(tmp_path / "a"))
    assert sorted(p.name for p in (tmp_path / "a").glob("ckpt-*")) == ["ckpt-00000002", "ckpt-00000005",
                                                                        "ckpt-00000006"]
    ev = [json.loads(x) for x in (tmp_path / "a/metrics.jsonl").read_text().splitlines()]
    assert sum(len(e["removed"]) for e in ev if e.get("event") == "pruned") == 3


def test_only_the_runs_own_checkpoints_are_pruned(tmp_path):
    _data(tmp_path)
    cfg, out = tiny_cfg(tmp_path, steps=4, ckpt_every=1, keep_last=1), tmp_path / "a"
    run(cfg, str(out), stop_after=2)
    mine = ["deleting-ckpt-notes", "deleting-ckpt-00000007.backup", "notes"]
    for name in mine:
        (out / name).mkdir()
        (out / name / "notes.md").write_text("mine")
    shutil.copytree(out / "ckpt-00000002", out / "ckpt-00000009.backup")            # nor is a copy resumed from
    shutil.copytree(out / "ckpt-00000002", out / "deleting-ckpt-00000001")          # left by a kill during the deletion
    run(cfg, str(out), resume=True)
    assert sorted(p.name for p in out.iterdir() if p.is_dir()) == sorted(["ckpt-00000004", "ckpt-00000009.backup", *mine])
    assert all((out / name / "notes.md").read_text() == "mine" for name in mine)
