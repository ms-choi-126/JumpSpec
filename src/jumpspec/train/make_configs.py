"""Write the run configs from the recipe (``configs/qwen3.8-27b.json``):

    python -m jumpspec.train.make_configs --target-snapshot SNAP --train-data D/train --heldout-data D/heldout \
        --out-dir CFG_DIR [--epochs 3]

``smoke.json`` runs 20 steps, ``epoch1.json`` one epoch (E = floor(usable rows / 32) steps) and ``epoch2_N.json``
epochs 2 .. N with one cosine cycle per epoch and a checkpoint at every epoch end. Prints E.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from jumpspec.train import provenance as PROV
from jumpspec.train import target_pin as TP
from jumpspec.train.data import TrainShards, steps_per_epoch
from jumpspec.train.trainer import DEFAULT_EPOCHS, EPOCH_SCHEDULES, MAX_EPOCHS, epochs_config, validate

RECIPE = Path(__file__).resolve().parent / "configs" / "qwen3.8-27b.json"


def stale_configs(out: Path, corpus_sha: str | None) -> list[str]:
    """Config files in ``out`` whose corpus_manifest_sha256 is not ``corpus_sha``."""
    bad = []
    for p in sorted(out.glob("*.json")):
        try:
            got = json.loads(p.read_text()).get("corpus_manifest_sha256")
        except (ValueError, AttributeError):
            got = "<unreadable>"
        if got != corpus_sha:
            bad.append(p.name)
    return bad


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--template", default=str(RECIPE))
    ap.add_argument("--target-snapshot", required=True)
    ap.add_argument("--train-data", required=True)
    ap.add_argument("--heldout-data", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--no-verify", action="store_true",
                    help="skip the shard sha256 check against the manifest and the weight-file sha256 against the pins")
    ap.add_argument("--target-check", choices=("pins", "name"), default="pins",
                    help="smoke.json only: 'name' skips the pin check (an override, recorded; refused by real training)")
    ap.add_argument("--epoch-schedule", choices=EPOCH_SCHEDULES, default=EPOCH_SCHEDULES[0],
                    help="the lr cycle of the later epochs")
    ap.add_argument("--epochs", type=int, choices=range(2, MAX_EPOCHS + 1), default=DEFAULT_EPOCHS)
    a = ap.parse_args(argv)
    cfg = json.loads(Path(a.template).read_text())
    cfg.update({"target_snapshot": os.path.abspath(a.target_snapshot),
                "train_data": os.path.abspath(a.train_data), "heldout_data": os.path.abspath(a.heldout_data)})
    E = steps_per_epoch(TrainShards(a.train_data, ns=cfg["block"]), cfg["max_len"], cfg["block"], cfg["seqs_per_step"])
    full = validate(dict(cfg, steps=max(E, 1)))
    if os.environ.get("JUMPSPEC_TEST_MODE") != "1":
        for key in ("corpus_check", "target_check"):
            if full[key] == "none":
                raise SystemExit(f"{key} 'none' is accepted only in the tests (JUMPSPEC_TEST_MODE=1)")
    man = PROV.corpus_manifest(full)            # refuses anything but the corpus600k selection
    tok_rec = PROV.tokenizer_check(full)
    PROV.check_epoch(man, E, full)              # E from the shards = the manifest's epoch
    n_verified = PROV.verify_corpus(full) if not a.no_verify else 0
    if full["target_check"] == "pins" and a.target_check == "pins":     # tests (tiny models) set "none"
        target_rec = TP.check(full, full=not a.no_verify)
    else:
        target_rec = TP.check(dict(full, target_check="name" if full["target_check"] == "pins" else full["target_check"]))
        if full["target_check"] == "pins":
            print(f"WARNING: target {a.target_snapshot} NOT checked against the pins (--target-check name): smoke.json "
                  f"only; the trainer refuses a full run on it unless it passes the pin check", file=sys.stderr)
    smoke_only = bool(man and man.get("smoke_only"))
    if not smoke_only and E <= cfg["warmup_steps"]:
        raise SystemExit(f"an epoch has {E} steps, but the warmup alone takes {cfg['warmup_steps']}: the corpus needs "
                         f"more than {(cfg['warmup_steps'] + 1) * cfg['seqs_per_step'] - 1} usable rows")
    if smoke_only:
        print(f"WARNING: {PROV.manifest_path(full)} is a SMOKE-ONLY corpus: the trainer refuses a full run on it",
              file=sys.stderr)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    corpus_sha = PROV.corpus_sha256(full)
    stale = stale_configs(out, corpus_sha)
    if stale:
        raise SystemExit(f"{out} holds configs of another corpus: {stale}. Use a new directory, "
                         f"or move them away.")
    smoke = dict(cfg, name=cfg["name"] + "_smoke", steps=20, checkpoint_steps=[], ckpt_every=10 ** 9,
                 eval_every=10 ** 9, smoke=True)
    if a.target_check == "name" and full["target_check"] == "pins":
        smoke["target_check"] = "name"
    cfg = dict(cfg, corpus_manifest_sha256=corpus_sha)
    smoke["corpus_manifest_sha256"] = corpus_sha
    e1 = dict(cfg, steps=E, checkpoint_steps=[E])
    rest = f"epoch2_{a.epochs}"
    cont = None if smoke_only else dict(epochs_config(e1, E, epochs=a.epochs, schedule=a.epoch_schedule),
                                        name=cfg["name"] + "_" + rest)
    # a SMOKE-ONLY corpus gets no epoch configs (the trainer would refuse them)
    todo = [("smoke", smoke)] if smoke_only else [("smoke", smoke), ("epoch1", e1), (rest, cont)]
    for _, c in todo:
        validate(c)
    for name, c in todo:
        (out / f"{name}.json").write_text(json.dumps(c, indent=1) + "\n")
    print(json.dumps({"steps_per_epoch": E, "lr": cfg["lr"],
                      "r_lc_lr": cfg["r_lc_lr"], "out": str(out),
                      "epoch_schedule": None if smoke_only else a.epoch_schedule,
                      "epochs": None if smoke_only else a.epochs,
                      "corpus_manifest_sha256": PROV.corpus_sha256(full), "shards_verified": n_verified,
                      "corpus_smoke_only": smoke_only, "target_check": target_rec, "tokenizer_check": tok_rec}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
