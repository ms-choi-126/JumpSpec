"""The divergence guard (config ``guard``, default none): a run that starts to diverge goes back to its last clean
checkpoint and goes on at a lower lr, instead of training to the end of the epoch on broken weights.

An alarm is one of (every rank sees the same all-reduced numbers, so every rank decides the same):

    a loss or gradient norm that is not finite (the optimizer step of that batch is not taken);
    the median loss of the last ``window`` steps more than ``loss_rise`` above the lowest such median so far;
    ``hits`` of the last ``window`` steps with a gradient norm (before the clip) above ``gnorm_factor`` x grad_clip.

On an alarm the trainer reloads the newest checkpoint at least 2 x ``window`` steps old (soon after a rollback, with
nothing older: the same one again) with its weights, optimizer, data RNG and normalisers, multiplies every later lr by
``lr_factor`` and repeats the same steps of data. ``OUT/guard.json`` keeps the factor, the list of rollbacks and the
checkpoint OUT was started from: a restart of OUT reads it. Each checkpoint keeps a copy, and what the guard had seen: a
run that starts in a new OUT from a checkpoint reads that copy, so later rollbacks of the old run do not count. A run
goes back only to checkpoints of its schedule, not to one that a stop request wrote. So a run that was
stopped and resumed goes back to the same step as one that was never stopped.
After ``max_rollbacks``, or with no checkpoint to go back to, the run ends with an error.
"""

from __future__ import annotations

import json
import math
import os
import re
import statistics
from collections import deque
from pathlib import Path

DEFAULT = {"window": 10, "loss_rise": 1.0, "gnorm_factor": 5.0, "hits": 3, "lr_factor": 0.7, "max_rollbacks": 3}
FILE = "guard.json"
OFF_SCHEDULE = "off_schedule"      # in a checkpoint that only a stop wrote: a run that is never stopped has none there


def check(rule) -> dict | None:
    if rule is None:
        return None
    if not isinstance(rule, dict) or set(rule) != set(DEFAULT):
        raise ValueError(f"guard must be null or have exactly the keys {sorted(DEFAULT)}")
    for k in ("window", "hits", "max_rollbacks"):
        if isinstance(rule[k], bool) or not isinstance(rule[k], int) or rule[k] < (0 if k == "max_rollbacks" else 1):
            raise ValueError(f"guard {k} must be a whole number (>= 1; max_rollbacks >= 0)")
    if rule["hits"] > rule["window"] or not (rule["loss_rise"] > 0 and rule["gnorm_factor"] > 1
                                             and 0 < rule["lr_factor"] < 1):
        raise ValueError("guard needs hits <= window, loss_rise > 0, gnorm_factor > 1, 0 < lr_factor < 1")
    return rule


class Guard:
    def __init__(self, rule: dict, grad_clip: float) -> None:
        self.rule, self.top = check(rule), rule["gnorm_factor"] * grad_clip
        self.best = math.inf
        self.reset()

    def reset(self) -> None:
        """Forget the last window (after a rollback), not the lowest median."""
        self.loss, self.gnorm = deque(maxlen=self.rule["window"]), deque(maxlen=self.rule["window"])

    def state(self, rec: dict) -> dict:
        return {"best": self.best, "loss": list(self.loss), "gnorm": list(self.gnorm), "record": rec}

    def restore(self, state: dict) -> None:
        self.best = state["best"]
        self.reset()
        self.loss.extend(state["loss"])
        self.gnorm.extend(state["gnorm"])

    def see(self, loss: float, gnorm: float) -> str | None:
        """The reason of an alarm at this step, or None."""
        if not (math.isfinite(loss) and math.isfinite(gnorm)):
            return f"not finite: loss {loss}, grad norm {gnorm}"
        self.loss.append(loss)
        self.gnorm.append(gnorm)
        high = sum(g > self.top for g in self.gnorm)
        if high >= self.rule["hits"]:
            return f"grad norm above {self.top:g} in {high} of the last {len(self.gnorm)} steps (now {gnorm:.3g})"
        if len(self.loss) == self.rule["window"]:
            med = statistics.median(self.loss)
            if med > self.best + self.rule["loss_rise"]:
                return f"loss median {med:.3f} over the last {len(self.loss)} steps, lowest so far {self.best:.3f}"
            self.best = min(self.best, med)
        return None


def fresh() -> dict:
    return {"lr_scale": 1.0, "rollbacks": []}


def read(folder: Path) -> dict | None:
    f = Path(folder) / FILE
    return json.loads(f.read_text()) if f.exists() else None


def as_of(rec: dict, step: int) -> dict:
    """``rec`` when the checkpoint at ``step`` beside it was written. A rollback renames every later checkpoint, so one
    past ``to_step`` was written after that rollback and any other one before it."""
    done = [r for r in rec["rollbacks"] if r["to_step"] < step]
    return {"lr_scale": done[-1]["lr_scale"] if done else 1.0, "rollbacks": done}


def _started_from(out: Path, kept: dict, src: Path) -> bool:
    """Is OUT's record of a run that was started from ``src``? A record without a start is of an older version."""
    start = kept.get("start")
    return start is None or _source(out, start).resolve() == Path(src).resolve()


def restart(out: Path, kept: dict | None, src: Path | None) -> tuple[Path, bool] | None:
    """(checkpoint, does it end the epoch before) for a run that stopped before its first checkpoint in OUT: where its
    last rollback went, else where it started. None when OUT holds no such run, or one from another checkpoint."""
    if kept is None or (src is not None and not _started_from(out, kept, src)):
        return None
    at = (kept["rollbacks"][-1].get("from") if kept["rollbacks"] else None) or kept.get("start")
    return (_source(out, at), at["next_epoch"]) if at else None


def record(out: Path, src: Path, step: int, kept: dict | None, saved: dict | None, beside: dict | None,
           restarted: bool) -> dict:
    """The record a run goes on with from checkpoint ``src``: OUT's (``kept``) when it goes on with the run in OUT, else
    the one in the checkpoint (``saved``). An older checkpoint has none: then the file beside it, as of that step."""
    here = Path(src).resolve().parent == Path(out).resolve()
    if kept is not None and (here or restarted or ("start" not in kept and saved is None)):
        return kept
    return saved or (as_of(beside, step) if beside is not None and not here else fresh())


def save(out: Path, rec: dict) -> None:
    tmp = Path(out) / (FILE + ".tmp")
    tmp.write_text(json.dumps(rec, indent=1) + "\n")
    os.replace(tmp, Path(out) / FILE)


def named(out: Path) -> list[Path]:
    """The folders of OUT with a name that the trainer gives a checkpoint, oldest first: not a copy beside them."""
    return sorted(p for p in Path(out).glob("ckpt-*") if re.fullmatch(r"ckpt-[0-9]{8}", p.name))


def checkpoints(out: Path) -> list[Path]:
    """The finished checkpoints of a run, oldest first."""
    return [p for p in named(out) if (p / "trainer.pt").exists()]


def newest(out: Path, limit: int) -> Path | None:
    """The newest scheduled checkpoint of OUT that is not later than step ``limit``."""
    done = [p for p in checkpoints(out) if int(p.name[5:]) <= limit and not (p / OFF_SCHEDULE).exists()]
    return done[-1] if done else None


def start_of(src: Path, out: Path, next_epoch: bool) -> dict:
    """The record of the checkpoint in another folder that OUT was started from."""
    src, out = Path(src).resolve(), Path(out).resolve()
    return {"ckpt": str(src), "from_out": os.path.relpath(src, out), "next_epoch": next_epoch}


def _source(out: Path, start: dict) -> Path:
    """Where that checkpoint is now: a run copied as a whole has it at the same place relative to OUT."""
    near = Path(os.path.normpath(Path(out).resolve() / start["from_out"]))
    return near if near.exists() else Path(start["ckpt"])


def clean_ckpt(out: Path, step: int, window: int, rec: dict) -> tuple[Path | None, bool]:
    """(the checkpoint to go back to after an alarm at ``step``, is it one of this epoch). It is at least 2 x ``window``
    steps old. Soon after a rollback, with nothing older, it is the same one again. A run that was moved to a new OUT
    also looks where it came from, and an epoch with no such checkpoint goes back to the end of the one before."""
    limits, before = [step - 2 * window] + [r["to_step"] for r in rec["rollbacks"][-1:]], None
    for limit in limits:
        d, start = Path(out), rec.get("start")
        while True:
            if (ck := newest(d, limit)) is not None:
                return ck, True
            if start is None or start["next_epoch"]:
                before = _source(d, start) if start is not None else None
                break
            src = _source(d, start)
            d, limit = src.parent, min(limit, int(src.name[5:]))
            start = (read(d) or {}).get("start")
    return before, False


def set_aside(out: Path, after: int) -> list[str]:
    """Checkpoints later than ``after`` (written while the run was going wrong): renamed to bad-ckpt-*, not deleted."""
    moved = []
    for p in named(out):
        if int(p.name[5:]) > after:
            q = p.with_name("bad-" + p.name)
            n = 1
            while q.exists():
                n += 1
                q = p.with_name(f"bad{n}-" + p.name)
            p.rename(q)
            moved.append(q.name)
    return moved


def go_back(out: Path, rec: dict, to: int) -> list[str]:
    """Write a rollback to step ``to`` into OUT. The record goes first and says that later checkpoints are still to be
    set aside: a run that stops in between does not lose the lower lr, and ``finish`` does the rest."""
    save(out, dict(rec, set_aside_after=to))
    moved = set_aside(out, to)
    save(out, rec)
    return moved


def finish(out: Path) -> None:
    """Complete a rollback that was interrupted in ``go_back``."""
    rec = read(out)
    if rec is not None and "set_aside_after" in rec:
        go_back(out, rec, rec.pop("set_aside_after"))
