"""The divergence guard (config ``guard``, default none): a run that starts to diverge goes back to its last clean
checkpoint and goes on at a lower lr, instead of training to the end of the epoch on broken weights.

An alarm is one of (every rank sees the same all-reduced numbers, so every rank decides the same):

    a loss or gradient norm that is not finite (the optimizer step of that batch is not taken);
    the median loss of the last ``window`` steps more than ``loss_rise`` above the lowest such median so far;
    ``hits`` of the last ``window`` steps with a gradient norm (before the clip) above ``gnorm_factor`` x grad_clip.

On an alarm the trainer reloads the newest checkpoint at least 2 x ``window`` steps old (soon after a rollback, with
nothing older: the same one again) with its weights, optimizer, data RNG and normalisers, multiplies every later lr by ``lr_factor`` and repeats the same steps of data. ``OUT/guard.json`` keeps the
factor and the list of rollbacks (a resume and the next epoch read it), and each checkpoint keeps what the guard had
seen, so a resumed run raises the same alarms as one that was never stopped. After ``max_rollbacks``, or with no checkpoint to
go back to, the run ends with an error.
"""

from __future__ import annotations

import json
import math
import os
import statistics
from collections import deque
from pathlib import Path

DEFAULT = {"window": 10, "loss_rise": 1.0, "gnorm_factor": 5.0, "hits": 3, "lr_factor": 0.7, "max_rollbacks": 3}
FILE = "guard.json"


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

    def state(self) -> dict:
        return {"best": self.best, "loss": list(self.loss), "gnorm": list(self.gnorm)}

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


def load(out: Path, src: Path | None = None) -> dict:
    """OUT's record, else the record beside the checkpoint this run starts from. A run from step 0 has a new one."""
    for d in (Path(out), Path(src).parent) if src is not None else ():
        if (d / FILE).exists():
            return json.loads((d / FILE).read_text())
    return {"lr_scale": 1.0, "rollbacks": []}


def save(out: Path, rec: dict) -> None:
    tmp = Path(out) / (FILE + ".tmp")
    tmp.write_text(json.dumps(rec, indent=1) + "\n")
    os.replace(tmp, Path(out) / FILE)


def clean_ckpt(out: Path, step: int, window: int) -> Path | None:
    """The newest complete checkpoint of OUT at least 2 x window steps before the alarm at ``step``."""
    done = [p for p in sorted(Path(out).glob("ckpt-*"))
            if p.name[5:].isdigit() and (p / "trainer.pt").exists() and int(p.name[5:]) <= step - 2 * window]
    return done[-1] if done else None


def set_aside(out: Path, after: int) -> list[str]:
    """Checkpoints later than ``after`` (written while the run was going wrong): renamed to bad-ckpt-*, not deleted."""
    moved = []
    for p in sorted(Path(out).glob("ckpt-*")):
        if p.name[5:].isdigit() and int(p.name[5:]) > after:
            q = p.with_name("bad-" + p.name)
            n = 1
            while q.exists():
                n += 1
                q = p.with_name(f"bad{n}-" + p.name)
            p.rename(q)
            moved.append(q.name)
    return moved
