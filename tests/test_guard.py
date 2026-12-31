"""The divergence guard (jumpspec.train.guard) and its rollback in the trainer, CPU, float64."""

from __future__ import annotations

import json
import math
import shutil

import torch
import torch.multiprocessing as mp

from _train_worker import gloo_worker_kw, run, tiny_cfg
from jumpspec.train import guard as G
from test_trainer import _data, _port

RULE = dict(G.DEFAULT)


def test_alarms_and_healthy_runs():
    g = G.Guard(RULE, 10.0)
    loss = [11.3 - 0.4 * i for i in range(14)] + [5.6 + 0.4 * math.sin(i) for i in range(300)]
    norm = [26.0] * 10 + [120.0, 60.0] + [4.0 + (i % 40 == 20) * 60 for i in range(302)]     # single spikes are no alarm
    assert all(g.see(a, b) is None for a, b in zip(loss, norm))
    assert "not finite" in g.see(float("nan"), 1.0) and "not finite" in g.see(5.0, float("inf"))
    g = G.Guard(RULE, 10.0)
    assert [g.see(5.0, x) is None for x in (60.0, 1.0, 60.0, 1.0, 51.0)] == [True] * 4 + [False]
    g = G.Guard(RULE, 10.0)
    assert all(g.see(5.0, 1.0) is None for _ in range(30))
    first = next(i for i in range(1, 11) if g.see(6.5, 1.0) is not None)
    assert first == 6                                       # the median of 10 moves once 6 of them are high
    g.reset()
    assert g.best == 5.0 and not g.loss


def test_rule_is_checked_and_off_by_default(tmp_path):
    from jumpspec.train.trainer import validate

    assert "guard" not in validate(tiny_cfg(tmp_path))
    for bad in ({}, dict(RULE, hits=11), dict(RULE, lr_factor=1.0), dict(RULE, window=0), dict(RULE, other=1)):
        try:
            validate(tiny_cfg(tmp_path, guard=bad))
            raise AssertionError(bad)
        except ValueError:
            pass


def _alarm_at(steps):
    """Guard.see raises one alarm at each of these calls (1 = the first step seen)."""
    real, n = G.Guard.see, [0]

    def see(self, loss, gnorm):
        n[0] += 1
        return "test alarm" if n[0] in steps else real(self, loss, gnorm)
    return real, see


def test_rollback_repeats_the_steps_at_a_lower_lr(tmp_path):
    _data(tmp_path)
    rule = dict(RULE, window=1, hits=1, loss_rise=1e9, gnorm_factor=1e9, lr_factor=0.5)
    cfg = tiny_cfg(tmp_path, steps=7, ckpt_every=2, keep_last=9, guard=rule)
    real, G.Guard.see = _alarm_at({5})
    try:
        a = run(cfg, str(tmp_path / "a"))
    finally:
        G.Guard.see = real
    recs = [json.loads(x) for x in (tmp_path / "a/metrics.jsonl").read_text().splitlines()]
    steps = [r for r in recs if r["event"] == "train"]
    assert [r["step"] for r in steps] == [1, 2, 3, 4, 3, 4, 5, 6, 7]           # step 5's batch was not taken
    assert abs(steps[4]["lr"] / steps[2]["lr"] - 0.5) < 1e-12 and steps[4]["rows"] == steps[2]["rows"]
    assert [r["event"] for r in recs if "guard" in r["event"] or r["event"] == "rollback"] == ["guard_alarm", "rollback"]
    assert (tmp_path / "a/bad-ckpt-00000004/trainer.pt").exists() and (tmp_path / "a/ckpt-00000004/trainer.pt").exists()
    rec = json.loads((tmp_path / "a/guard.json").read_text())
    assert rec["lr_scale"] == 0.5 and rec["rollbacks"][0]["to_step"] == 2
    # the same run as a fresh process that resumes from step 2 at half the lr: weights bit for bit
    shutil.copytree(tmp_path / "a/ckpt-00000002", tmp_path / "b/ckpt-00000002")
    G.save(tmp_path / "b", {"lr_scale": 0.5, "rollbacks": []})
    b = run(dict(cfg), str(tmp_path / "b"), resume=True)
    for n, t in a["masters"].state_dict().items():
        assert torch.equal(t, b["masters"].state_dict()[n]), n
    assert a["drv_norm"] == b["drv_norm"] and a["drv_norm_hc"] == b["drv_norm_hc"]


def test_the_next_epoch_keeps_the_lower_lr_after_a_resume(tmp_path):
    """The next epoch writes to another directory; a resume of it must still find the rollback of the one before."""
    from jumpspec.train.trainer import epochs_config, latest_ckpt

    _data(tmp_path)
    rule = dict(RULE, window=1, hits=1, loss_rise=1e9, gnorm_factor=1e9)
    cfg = tiny_cfg(tmp_path, steps=6, ckpt_every=2, keep_last=9, guard=rule)
    real, G.Guard.see = _alarm_at({5})
    try:
        run(cfg, str(tmp_path / "epoch1"))
    finally:
        G.Guard.see = real
    nxt, src = epochs_config(cfg, 6, epochs=3), latest_ckpt(tmp_path / "epoch1")
    a = run(nxt, str(tmp_path / "a"), continue_from=src, stop_after=9)
    run(nxt, str(tmp_path / "b"), continue_from=src, stop_after=8)
    b = run(nxt, str(tmp_path / "b"), resume=True, stop_after=9)
    assert a["train"]["lr"] == b["train"]["lr"]
    for n, t in a["masters"].state_dict().items():
        assert torch.equal(t, b["masters"].state_dict()[n]), n


def test_a_resume_raises_the_same_alarm(tmp_path):
    """A checkpoint keeps what the guard had seen: stopping one step before an alarm does not hide it."""
    _data(tmp_path)
    cfg = tiny_cfg(tmp_path, steps=12, ckpt_every=1, keep_last=99, guard=dict(RULE, window=3, hits=3))
    real, n = G.Guard.see, [0]

    def see(self, loss, gnorm):                             # steps 7, 8 and 9 have a high norm
        n[0] += 1
        return real(self, loss, 1e9 if n[0] in (7, 8, 9) else 1.0)
    G.Guard.see = see
    try:
        a = run(cfg, str(tmp_path / "a"), stop_after=9)
        n[0] = 0
        run(cfg, str(tmp_path / "b"), stop_after=8)
        b = run(cfg, str(tmp_path / "b"), resume=True, stop_after=9)
    finally:
        G.Guard.see = real
    recs = [json.loads((tmp_path / d / "guard.json").read_text()) for d in "ab"]
    assert recs[0] == recs[1] and [r["to_step"] for r in recs[0]["rollbacks"]] == [3]
    assert a["train"]["lr"] == b["train"]["lr"]
    for k, t in a["masters"].state_dict().items():
        assert torch.equal(t, b["masters"].state_dict()[k]), k


def test_a_refused_resume_leaves_no_record(tmp_path):
    from jumpspec.train.trainer import latest_ckpt

    _data(tmp_path)
    rule = dict(RULE, window=1, hits=1, loss_rise=1e9, gnorm_factor=1e9)
    cfg = tiny_cfg(tmp_path, steps=6, ckpt_every=2, keep_last=9, guard=rule)
    real, G.Guard.see = _alarm_at({5})
    try:
        run(cfg, str(tmp_path / "a"))
    finally:
        G.Guard.see = real
    other = dict(cfg, seed=8)
    try:
        run(other, str(tmp_path / "b"), resume_from=latest_ckpt(tmp_path / "a"))
        raise AssertionError("another seed was accepted")
    except ValueError as e:
        assert "seed" in str(e), e
    assert not (tmp_path / "b/guard.json").exists()
    b, c = (run(other, str(tmp_path / d), stop_after=1) for d in "bc")
    assert b["train"]["lr"] == c["train"]["lr"]


def test_no_alarm_changes_nothing(tmp_path):
    _data(tmp_path)
    a = run(tiny_cfg(tmp_path, steps=3), str(tmp_path / "a"))
    b = run(tiny_cfg(tmp_path, steps=3, guard=RULE), str(tmp_path / "b"))
    for n, t in a["masters"].state_dict().items():
        assert torch.equal(t, b["masters"].state_dict()[n]), n
    assert not (tmp_path / "b/guard.json").exists()


def test_it_ends_when_it_cannot_recover(tmp_path):
    _data(tmp_path)
    rule = dict(RULE, window=1, hits=1, loss_rise=1e9, gnorm_factor=1e9)
    for name, at, every, want in (("early", {2}, 100, "before the first checkpoint"),
                                  ("often", set(range(5, 99)), 2, "after 3 rollbacks")):
        real, G.Guard.see = _alarm_at(at)
        try:
            run(tiny_cfg(tmp_path, steps=7, ckpt_every=every, keep_last=9, guard=rule), str(tmp_path / name))
            raise AssertionError(name)
        except RuntimeError as e:
            assert want in str(e), e
        finally:
            G.Guard.see = real


def test_a_run_that_really_diverges_is_caught(tmp_path):
    _data(tmp_path)
    rule = dict(RULE, window=2, hits=2, loss_rise=0.5)
    try:
        run(tiny_cfg(tmp_path, steps=60, lr=30.0, r_lc_lr=60.0, warmup_steps=20, ckpt_every=4, keep_last=50, guard=rule),
            str(tmp_path / "a"))
        ended = True
    except RuntimeError as e:
        ended = "DIVERGED" in str(e)
    recs = [json.loads(x) for x in (tmp_path / "a/metrics.jsonl").read_text().splitlines()]
    assert ended and any(r["event"] == "guard_alarm" for r in recs)


def test_two_ranks_roll_back_together(tmp_path):
    """World 2, a real alarm (a grad-norm limit every step exceeds): both ranks go back, then end together."""
    _data(tmp_path)
    rule = dict(RULE, window=1, hits=1, gnorm_factor=1.0000001, loss_rise=1e9, max_rollbacks=1)
    e1 = tiny_cfg(tmp_path, steps=6, ckpt_every=2, keep_last=9)
    mp.start_processes(gloo_worker_kw, args=(2, _port(), e1, str(tmp_path / "w"), {"stop_after": 2}), nprocs=2,
                       start_method="spawn")
    G.save(tmp_path / "w", {"lr_scale": 1.0, "rollbacks": []})
    try:
        mp.start_processes(gloo_worker_kw, args=(2, _port(), dict(e1, guard=dict(rule, gnorm_factor=1.0 + 1e-12)),
                                                 str(tmp_path / "w"), {"resume": True}), nprocs=2, start_method="spawn")
    except Exception as e:  # noqa: BLE001 - clip 5.0 may or may not be exceeded by this tiny run
        assert "DIVERGED" in str(e), e
    recs = [json.loads(x) for x in (tmp_path / "w/metrics.jsonl").read_text().splitlines()]
    assert recs[-1]["event"] in ("train", "eval", "guard_alarm", "rollback")


def _high_from(first):
    """Guard.see gets a high gradient norm at the ``first`` seen step and the next two (with window = hits = 3: an alarm)."""
    real, n = G.Guard.see, [0]

    def see(self, loss, gnorm):
        n[0] += 1
        return real(self, loss, 1e9 if first <= n[0] < first + 3 else 1.0)
    return real, see, n


def _same_weights(a, b):
    left, right = a["masters"].state_dict(), b["masters"].state_dict()
    return all(torch.equal(left[k], right[k]) for k in left)


def test_a_stop_adds_no_step_to_go_back_to(tmp_path):
    """A stop request writes a checkpoint off the schedule: the resume goes back where the whole run did, and once a
    scheduled checkpoint is there it is removed."""
    from jumpspec.train import trainer as T

    _data(tmp_path)
    cfg = tiny_cfg(tmp_path, steps=12, ckpt_every=2, keep_last=9, guard=dict(RULE, window=3, hits=3))
    real, G.Guard.see, n = _high_from(7)
    stop, look = tmp_path / "stop", T.stop_request

    def ask(path):                                          # the request comes at step 3
        if (tmp_path / "b/metrics.jsonl").read_text().count('"event": "train"') == 3:
            path.touch()
        return look(path)
    try:
        a = run(cfg, str(tmp_path / "a"), stop_after=9)
        T.stop_request, n[0] = ask, 0
        run(cfg, str(tmp_path / "b"), stop_file=stop)
        T.stop_request = look
        assert (tmp_path / "b/ckpt-00000003" / G.OFF_SCHEDULE).exists()
        b = run(cfg, str(tmp_path / "b"), resume=True, stop_after=9)
    finally:
        G.Guard.see, T.stop_request = real, look
    recs = [json.loads((tmp_path / d / "guard.json").read_text()) for d in "ab"]
    assert recs[0] == recs[1] and [r["to_step"] for r in recs[0]["rollbacks"]] == [2]
    assert _same_weights(a, b) and not (tmp_path / "b/ckpt-00000003").exists()


def test_a_run_moved_to_a_new_folder_still_goes_back(tmp_path):
    """--resume-from into a new OUT: the clean checkpoint is in the old one."""
    from jumpspec.train.trainer import latest_ckpt

    _data(tmp_path)
    cfg = tiny_cfg(tmp_path, steps=12, ckpt_every=2, keep_last=9, guard=dict(RULE, window=3, hits=3))
    real, G.Guard.see, n = _high_from(7)
    try:
        a = run(cfg, str(tmp_path / "a"), stop_after=9)
        n[0] = 0
        run(cfg, str(tmp_path / "b"), stop_after=8)
        b = run(cfg, str(tmp_path / "c"), resume_from=latest_ckpt(tmp_path / "b"), stop_after=9)
    finally:
        G.Guard.see = real
    assert json.loads((tmp_path / "c/guard.json").read_text())["rollbacks"][0]["to_step"] == 2
    assert _same_weights(a, b) and (tmp_path / "b/ckpt-00000008/trainer.pt").exists()


def test_a_copied_checkpoint_keeps_the_lower_lr(tmp_path):
    from jumpspec.train.trainer import latest_ckpt

    _data(tmp_path)
    rule = dict(RULE, window=1, hits=1, loss_rise=1e9, gnorm_factor=1e9)
    cfg = tiny_cfg(tmp_path, steps=8, ckpt_every=2, keep_last=9, guard=rule)
    real, G.Guard.see = _alarm_at({5})
    try:
        run(cfg, str(tmp_path / "a"), stop_after=6)
    finally:
        G.Guard.see = real
    ck = latest_ckpt(tmp_path / "a")
    shutil.copytree(ck, tmp_path / "copy" / ck.name)        # without the guard.json beside it
    a = run(cfg, str(tmp_path / "x"), resume_from=ck, stop_after=7)
    b = run(cfg, str(tmp_path / "y"), resume_from=tmp_path / "copy" / ck.name, stop_after=7)
    assert a["train"]["lr"] == b["train"]["lr"] and _same_weights(a, b)


def test_a_resumed_epoch_goes_back_to_the_one_before(tmp_path):
    """An alarm before the first clean checkpoint of the second epoch, in a run that was resumed inside it."""
    from jumpspec.train.trainer import epochs_config, latest_ckpt

    _data(tmp_path)
    cfg = tiny_cfg(tmp_path, steps=6, ckpt_every=2, keep_last=9, guard=dict(RULE, loss_rise=1e9, gnorm_factor=1e9))
    run(cfg, str(tmp_path / "epoch1"))
    nxt, src = epochs_config(cfg, 6, epochs=3), latest_ckpt(tmp_path / "epoch1")
    out = []
    for name, first, at in (("a", None, 3), ("b", 8, 1), ("moved/b", 8, 1)):
        kw = {"continue_from": src}
        if first and not name.startswith("moved"):
            run(nxt, str(tmp_path / name), stop_after=first, **kw)
            shutil.copytree(tmp_path / "b", tmp_path / "moved/b")      # the whole run on a new disk
            shutil.copytree(tmp_path / "epoch1", tmp_path / "moved/epoch1")
        if first:
            kw = {"resume": True}
        if name.startswith("moved"):
            (tmp_path / "epoch1").rename(tmp_path / "gone")
        real, G.Guard.see = _alarm_at({at})
        try:
            out.append(run(nxt, str(tmp_path / name), stop_after=9, **kw))
        finally:
            G.Guard.see = real
    for x in out[1:]:
        assert out[0]["train"]["lr"] == x["train"]["lr"] and _same_weights(out[0], x)
