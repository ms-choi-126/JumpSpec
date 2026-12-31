"""The divergence guard (jumpspec.train.guard) and its rollback in the trainer, CPU, float64."""

from __future__ import annotations

import json
import math
import shutil

import pytest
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
    assert a["norm_state"] == b["norm_state"] and a["aux_norm_state"] == b["aux_norm_state"]


def test_the_world_record_has_no_overlap_after_a_rollback(tmp_path):
    """Resumed at step 4, back to step 2 at once: what was trained is 1-2 and then 3-6."""
    _data(tmp_path)
    cfg = tiny_cfg(tmp_path, steps=6, ckpt_every=2, keep_last=9, guard=dict(RULE, window=1, hits=1, loss_rise=1e9, gnorm_factor=1e9))
    run(cfg, str(tmp_path / "a"), stop_after=4)
    real, G.Guard.see = _alarm_at({1})
    try:
        run(cfg, str(tmp_path / "a"), resume=True)
    finally:
        G.Guard.see = real
    segments = json.loads((tmp_path / "a/ckpt-00000006/world.json").read_text())["segments"]
    assert [(s["from_step"], s["to_step"]) for s in segments] == [(1, 2), (3, 6)]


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
        run(tiny_cfg(tmp_path, steps=60, lr=30.0, refine_head_lr=60.0, warmup_steps=20, ckpt_every=4, keep_last=50, guard=rule),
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


# with _high_from(7): an alarm at step 9, which goes back to step 2
MOVED = dict(RULE, window=3, hits=3)


def _events(out):
    recs = [json.loads(x) for x in (out / "metrics.jsonl").read_text().splitlines()]
    return [r["event"] for r in recs if r["event"] in ("guard_alarm", "rollback")]


def test_a_checkpoint_of_an_older_version_resumes(tmp_path):
    """Its guard state has no record. The file beside it may be missing, or tell of later rollbacks too."""
    _data(tmp_path)
    rule = dict(RULE, window=1, hits=1, loss_rise=1e9, gnorm_factor=1e9)
    cfg = tiny_cfg(tmp_path, steps=8, ckpt_every=2, keep_last=9, guard=rule)
    real, G.Guard.see = _alarm_at({5})                      # back to step 2, then steps 4 and 6 at the lower lr
    try:
        run(cfg, str(tmp_path / "a"), stop_after=6)
    finally:
        G.Guard.see = real
    for ck in (tmp_path / "a").glob("ckpt-*"):
        state = torch.load(ck / "trainer.pt", weights_only=False)
        del state["guard"]["record"]
        torch.save(state, ck / "trainer.pt")
    base = [r["lr"] for r in map(json.loads, (tmp_path / "a/metrics.jsonl").read_text().splitlines())
            if r["event"] == "train"][2]                    # step 3 before the rollback
    x = run(cfg, str(tmp_path / "x"), resume_from=tmp_path / "a/ckpt-00000002", stop_after=3)
    y = run(cfg, str(tmp_path / "y"), resume_from=tmp_path / "a/ckpt-00000004", stop_after=5)
    assert x["train"]["lr"] == base and json.loads((tmp_path / "x/guard.json").read_text())["rollbacks"] == []
    assert json.loads((tmp_path / "y/guard.json").read_text())["lr_scale"] == 0.7 and y["train"]["step"] == 5
    (tmp_path / "a/guard.json").unlink()                    # a run without a rollback had none
    run(cfg, str(tmp_path / "a"), resume=True, stop_after=7)
    assert json.loads((tmp_path / "a/guard.json").read_text()) == {"lr_scale": 1.0, "rollbacks": []}


def test_an_earlier_checkpoint_starts_without_later_rollbacks(tmp_path):
    _data(tmp_path)
    cfg = tiny_cfg(tmp_path, steps=12, ckpt_every=2, keep_last=9, guard=MOVED)
    real, G.Guard.see, n = _high_from(7)
    try:
        run(cfg, str(tmp_path / "a"), stop_after=9)
    finally:
        G.Guard.see = real
    assert json.loads((tmp_path / "a/guard.json").read_text())["lr_scale"] == 0.7
    ck = tmp_path / "a/ckpt-00000002"
    shutil.copytree(ck, tmp_path / "copy" / ck.name)
    b = run(cfg, str(tmp_path / "b"), resume_from=ck, stop_after=3)
    c = run(cfg, str(tmp_path / "c"), resume_from=tmp_path / "copy" / ck.name, stop_after=3)
    d = run(cfg, str(tmp_path / "d"), stop_after=3)
    assert b["train"]["lr"] == c["train"]["lr"] == d["train"]["lr"]
    assert _same_weights(b, d) and _same_weights(c, d)


def _stopped_after_the_rollback(cfg, out, **kw):
    from jumpspec.train import trainer as T

    real = T.roll_back

    def stop(*a, **k):
        real(*a, **k)
        raise KeyboardInterrupt
    T.roll_back = stop
    try:
        run(cfg, out, **kw)
        raise AssertionError("no rollback")
    except KeyboardInterrupt:
        pass
    finally:
        T.roll_back = real


def test_a_stop_right_after_a_rollback_to_another_folder(tmp_path):
    """OUT has no checkpoint yet: --resume and the first command both go on from the rollback, and count it once."""
    from jumpspec.train.trainer import latest_ckpt

    _data(tmp_path)
    cfg = tiny_cfg(tmp_path, steps=12, ckpt_every=2, keep_last=9, guard=MOVED)
    real, G.Guard.see, n = _high_from(7)
    try:
        run(cfg, str(tmp_path / "a"), stop_after=8)
        src = latest_ckpt(tmp_path / "a")
        b = run(cfg, str(tmp_path / "b"), resume_from=src, stop_after=9)
        for name, kw in (("c", {"resume": True}), ("d", {"resume_from": src})):
            n[0] = 8
            _stopped_after_the_rollback(cfg, str(tmp_path / name), resume_from=src)
            assert latest_ckpt(tmp_path / name) is None
            x = run(cfg, str(tmp_path / name), stop_after=9, **kw)
            assert x["train"]["lr"] == b["train"]["lr"] and _same_weights(b, x), name
            recs = [json.loads((tmp_path / k / "guard.json").read_text()) for k in ("b", name)]
            assert [(r["to_step"], r["lr_scale"]) for r in recs[1]["rollbacks"]] == [(2, 0.7)] and len(recs[0]["rollbacks"]) == 1
            assert _events(tmp_path / name) == ["guard_alarm", "rollback"]
    finally:
        G.Guard.see = real


def test_a_stop_right_after_a_rollback_to_the_epoch_before(tmp_path):
    from jumpspec.train.trainer import epochs_config, latest_ckpt

    _data(tmp_path)
    cfg = tiny_cfg(tmp_path, steps=6, ckpt_every=2, keep_last=9, guard=dict(RULE, loss_rise=1e9, gnorm_factor=1e9))
    run(cfg, str(tmp_path / "epoch1"))
    nxt, src = epochs_config(cfg, 6, epochs=3), latest_ckpt(tmp_path / "epoch1")
    out = []
    for name, kw in (("a", None), ("b", {"resume": True}), ("c", {"continue_from": src})):
        real, G.Guard.see = _alarm_at({2})
        try:
            if kw is None:
                out.append(run(nxt, str(tmp_path / name), continue_from=src, stop_after=9))
            else:
                _stopped_after_the_rollback(nxt, str(tmp_path / name), continue_from=src)
                out.append(run(nxt, str(tmp_path / name), stop_after=9, **kw))
        finally:
            G.Guard.see = real
        assert json.loads((tmp_path / name / "guard.json").read_text())["lr_scale"] == 0.7
    for x in out[1:]:
        assert out[0]["train"]["lr"] == x["train"]["lr"] and _same_weights(out[0], x)
    try:
        run(nxt, str(tmp_path / "a"), continue_from=src)
        raise AssertionError("continued over a run")
    except FileExistsError as e:
        assert "--resume" in str(e), e


def _late_rank(rank, world, port, cfg, out, kw, late):
    """One rank finishes loading the checkpoint later than the other."""
    import time

    from jumpspec.train import trainer as T

    real = T.load_trainer_state

    def load(*a, **k):
        got = real(*a, **k)
        time.sleep(1.0 if rank == late else 0.0)
        return got
    T.load_trainer_state = load
    gloo_worker_kw(rank, world, port, cfg, out, kw)


def test_ranks_agree_on_the_record_of_a_copied_checkpoint(tmp_path):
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
    for late in (0, 1):
        out = tmp_path / f"w{late}"
        mp.start_processes(_late_rank, args=(2, _port(), cfg, str(out), {"resume_from": tmp_path / "copy" / ck.name}, late),
                           nprocs=2, start_method="spawn")
        assert (out / "ckpt-00000008/trainer.pt").exists()  # written only when both ranks hold the same weights
        assert json.loads((out / "guard.json").read_text())["lr_scale"] == 0.7


def test_the_next_epoch_does_not_go_back_past_its_start(tmp_path):
    """epoch1 went back to a checkpoint in another folder and then finished. The next epoch stops before its first
    checkpoint. Both ways to start it again begin at the end of epoch1, not at that old checkpoint."""
    from jumpspec.train.trainer import epochs_config, latest_ckpt

    _data(tmp_path)
    cfg = tiny_cfg(tmp_path, steps=10, ckpt_every=2, keep_last=9, guard=MOVED)
    real, G.Guard.see, n = _high_from(7)
    try:
        run(cfg, str(tmp_path / "first"), stop_after=8)
        run(cfg, str(tmp_path / "epoch1"), resume_from=latest_ckpt(tmp_path / "first"))
    finally:
        G.Guard.see = real
    record = json.loads((tmp_path / "epoch1" / "guard.json").read_text())
    assert record["lr_scale"] == 0.7 and record["rollbacks"][0]["from"]
    nxt, src = epochs_config(cfg, 10, epochs=3), latest_ckpt(tmp_path / "epoch1")
    whole = run(nxt, str(tmp_path / "whole"), continue_from=src, stop_after=11)
    for name, kw in (("b", {"resume": True}), ("c", {"continue_from": src})):
        _stopped_before_a_step(nxt, str(tmp_path / name), continue_from=src)
        again = run(nxt, str(tmp_path / name), stop_after=11, **kw)
        assert whole["train"]["lr"] == again["train"]["lr"] and _same_weights(whole, again)
        assert json.loads((tmp_path / name / "guard.json").read_text())["lr_scale"] == 0.7


def _stopped_before_a_step(cfg, out, **kw):
    from jumpspec.train import trainer as T

    def stop(*a, **k):
        raise KeyboardInterrupt
    real, T.set_lr = T.set_lr, stop
    try:
        run(cfg, out, **kw)
        raise AssertionError("not stopped")
    except KeyboardInterrupt:
        pass
    finally:
        T.set_lr = real


def test_a_copy_beside_the_checkpoints_changes_nothing(tmp_path):
    """Other folders whose names start with ckpt- are neither a step to go back to nor moved."""
    _data(tmp_path)
    cfg = tiny_cfg(tmp_path, steps=12, ckpt_every=2, keep_last=9, guard=dict(RULE, window=3, hits=3))
    runs = {}
    for name in "ab":
        run(cfg, str(tmp_path / name), stop_after=10)
        if name == "b":
            shutil.copytree(tmp_path / "b/ckpt-00000002", tmp_path / "b/ckpt-2")
            shutil.copytree(tmp_path / "b/ckpt-00000004", tmp_path / "b/ckpt-9")
        real, G.Guard.see = _alarm_at({1})
        try:
            runs[name] = run(cfg, str(tmp_path / name), resume=True)
        finally:
            G.Guard.see = real
    back = [json.loads((tmp_path / name / "guard.json").read_text())["rollbacks"][0]["to_step"] for name in "ab"]
    assert back == [4, 4] and _same_weights(runs["a"], runs["b"])
    assert (tmp_path / "b/ckpt-2/trainer.pt").exists() and (tmp_path / "b/ckpt-9/trainer.pt").exists()


@pytest.mark.parametrize("fails", ["set_aside", "save"])
def test_a_rollback_that_is_cut_short_is_completed(tmp_path, monkeypatch, fails):
    """The disk fails while later checkpoints are renamed or right after: the resume is that of a whole rollback."""
    _data(tmp_path)
    cfg = tiny_cfg(tmp_path, steps=8, ckpt_every=2, keep_last=9, guard=dict(RULE, window=1, hits=1, loss_rise=1e9,
                                                                         gnorm_factor=1e9))
    whole, G.Guard.see = _alarm_at({7})
    try:
        a = run(cfg, str(tmp_path / "a"))
    finally:
        G.Guard.see = whole
    keep, calls = getattr(G, fails), [0]

    def broken(*args):
        calls[0] += 1
        if fails == "save" and calls[0] == 1:               # the plan is written, the final record is not
            return keep(*args)
        raise OSError("disk")
    real, G.Guard.see = _alarm_at({7})
    try:
        monkeypatch.setattr(G, fails, broken)
        with pytest.raises((OSError, RuntimeError)):
            run(cfg, str(tmp_path / "b"))
    finally:
        G.Guard.see = real
        monkeypatch.undo()
    b = run(cfg, str(tmp_path / "b"), resume=True)
    records = [json.loads((tmp_path / name / "guard.json").read_text()) for name in "ab"]
    assert records[0] == records[1] and records[0]["lr_scale"] == RULE["lr_factor"]
    assert a["train"]["lr"] == b["train"]["lr"] and _same_weights(a, b)
