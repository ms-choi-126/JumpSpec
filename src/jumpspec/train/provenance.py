"""Run provenance: which corpus, code and versions a run used.

- :func:`corpus_manifest`: the training corpus must be the 600K selection (``jumpspec.train.corpus600k``: its
  ``manifest.json`` next to ``train/``), not the larger prepared pool or anything else. Refused
  otherwise, unless the config says ``corpus_check: "none"`` (tests only).
- :func:`corpus_sha256`: the sha256 of that manifest (it lists every shard's sha256 and the epoch's training order),
  recorded in the run manifest and in every checkpoint; resume / continue refuse another corpus.
- :func:`verify_corpus`: recompute the shard sha256 against the manifest (all files once in ``make_configs``,
  the small ones at every start).
- :func:`run_record`: git commit, torch / triton / CUDA versions, vendored kernel record, device name.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import torch

from jumpspec.train.environment import versions
from jumpspec.train.prepare_data import npz_content_sha256
from jumpspec.train.target_pin import PINS

REPO = Path(__file__).resolve().parents[3]
CORPUS_SCRIPT = "jumpspec/train/corpus600k.py"


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def manifest_path(cfg: dict) -> Path:
    return Path(cfg["train_data"]).parent / "manifest.json"


def corpus_manifest(cfg: dict) -> dict | None:
    """The 600K corpus manifest of ``cfg["train_data"]`` (None when ``corpus_check`` is "none")."""
    if cfg.get("corpus_check", "corpus600k") == "none":
        return None
    p = manifest_path(cfg)
    if not p.exists():
        raise ValueError(f"{p} missing: train_data must be in the output of corpus600k (a directory with "
                         f"manifest.json, train/ and heldout/)")
    man = json.loads(p.read_text())
    if man.get("script") != CORPUS_SCRIPT or "epoch" not in man:
        raise ValueError(f"{p} was not written by {CORPUS_SCRIPT}: train on the output of corpus600k")
    return man


# These may differ between two revisions of the model without changing a token id (template metadata).
TEMPLATE_ONLY = ("tokenizer_config.json", "chat_template.jinja")
ENCODER_FILES = ("tokenizer.json", "vocab.json", "merges.txt")


def tokenizer_record(cfg: dict) -> dict | None:
    """The tokenizer revision and file sha256 the corpus was made with (prepare_data writes them, corpus600k carries
    them over)."""
    tok = json.loads(manifest_path(cfg).read_text()).get("tokenizer")
    return tok if isinstance(tok, dict) and isinstance(tok.get("sha256"), dict) else None


def tokenizer_check(cfg: dict, pins: Path = PINS) -> dict:
    """The corpus's tokenizer files against the target's: the encoder files must match."""
    if cfg.get("corpus_check", "corpus600k") == "none":
        return {"checked": False, "reason": "tests (corpus_check none)"}
    tok = tokenizer_record(cfg)
    if tok is None:
        raise ValueError(f"{manifest_path(cfg)} has no tokenizer record: cannot check that the corpus was tokenized "
                         f"with the target's tokenizer")
    pinned = json.loads(Path(pins).read_text())["files"]
    differs = [n for n, sha in sorted(tok["sha256"].items()) if n in pinned and pinned[n]["sha256"] != sha]
    bad = [n for n in differs if n not in TEMPLATE_ONLY] + [n for n in ENCODER_FILES if n not in tok["sha256"]]
    revision = tok.get("revision") or tok.get("revision_found") or tok.get("revision_pinned")
    if bad:
        raise ValueError(f"the corpus was made with another tokenizer: {bad} differ (revision {revision})")
    return {"checked": True, "revision": revision, "template_files_that_differ": differs}


def corpus_sha256(cfg: dict) -> str | None:
    return None if cfg.get("corpus_check", "corpus600k") == "none" else _sha(manifest_path(cfg))


def check_epoch(man: dict | None, steps: int, cfg: dict) -> None:
    """The steps per epoch computed from the shards must equal the manifest's (same block / max_len / batch)."""
    if man is None:
        return
    ep = man["epoch"]
    same = (ep.get("block"), ep.get("max_len"), ep.get("seqs_per_step")) == (cfg["block"], cfg["max_len"],
                                                                          cfg["seqs_per_step"])
    if same and int(ep["steps"]) != int(steps):
        raise ValueError(f"steps per epoch {steps} from the shards != {ep['steps']} in the corpus manifest")


def verify_corpus(cfg: dict, ids: bool = True) -> int:
    """Recompute the sha256 of every train shard's ids and meta against the manifest; returns the number of shards.
    ``ids`` False: only that the ids files are there (they are large), as at every start of the trainer."""
    man = corpus_manifest(cfg)
    if man is None:
        return 0
    train = Path(cfg["train_data"])
    shards = man["splits"]["train"]["shards"]
    for s in shards:
        if not (train / s["ids"]).exists():
            raise FileNotFoundError(train / s["ids"])
        got = _sha(train / s["ids"]) if ids else s["ids_sha256"]
        if got != s["ids_sha256"]:
            raise ValueError(f"{train / s['ids']}: sha256 {got[:12]} != manifest {s['ids_sha256'][:12]}")
        meta, want = train / s["ids"].replace(".ids.npy", ".meta.npz"), s.get("meta_content_sha256")
        if want is not None and npz_content_sha256(meta) != want:
            raise ValueError(f"{meta}: its content differs from the manifest")
    names = {s["ids"].replace(".ids.npy", ".meta.npz") for s in shards}
    extra = sorted(p.name for p in train.glob("*.meta.npz") if p.name not in names)
    if extra:
        raise ValueError(f"{train} holds shards that the manifest does not list: {extra[:3]}")
    want = man["splits"].get("heldout", {}).get("sha256")               # manifests of older builds have none
    if want is not None:
        held = Path(cfg["heldout_data"])
        got = {p.name: _sha(p) for p in held.iterdir() if p.name.endswith((".ids.npy", ".meta.npz"))}
        if got != want:
            raise ValueError(f"{held} is not the held-out split of the manifest")
    return len(shards)


def verify_run(config: Path, data: str | None = None) -> str:
    """Hash the train shards and the held-out split of a run's config, or of the copy in ``data``, against the manifest
    the config was made with."""
    cfg = json.loads(Path(config).read_text())
    if data:
        cfg["train_data"], cfg["heldout_data"] = str(Path(data) / "train"), str(Path(data) / "heldout")
    if corpus_sha256(cfg) != cfg["corpus_manifest_sha256"]:
        raise ValueError(f"{manifest_path(cfg)} is not the manifest that {config} was made with")
    return f"{cfg['train_data']}: all {verify_corpus(cfg)} shards match the manifest"


def _git() -> str | None:
    try:
        r = subprocess.run(["git", "-C", str(REPO), "describe", "--always", "--dirty"], capture_output=True,
                           text=True, timeout=20)
        return r.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def run_record(device) -> dict:
    rec = {"git": _git(), **versions()}
    try:
        from jumpspec.model.gdn_triton import kernel_versions

        rec["kernels"] = kernel_versions()
    except Exception as e:          # noqa: BLE001 - recorded, never fatal here
        rec["kernels"] = f"unavailable: {type(e).__name__}"
    if device.type == "cuda":
        rec["device_name"] = torch.cuda.get_device_name(device)
    return rec
