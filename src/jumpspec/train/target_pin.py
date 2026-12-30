"""The target snapshot must be the pinned revision, checked file by file against ``configs/target_files.json``,
not by its directory name alone.

What is read (``check_target``): every ``*.safetensors`` in the dir (the loader reads them all) and ``config.json``
(plus ``model.safetensors.index.json`` when pinned). The set of safetensors must equal the pinned set (an extra or a
missing shard is refused), every file must have its pinned size, and ``config.json`` / the index must match their
pinned sha256. ``full=True`` (``make_configs``, once) also hashes every weight file (~52 GB). A symlink into an HF
hub cache whose blob is named by the pinned sha256 is counted as cheap extra evidence; a blob named otherwise is not
refused on its name (hf_xet caches do not name blobs by the file's sha256), as only the content hash decides identity.
Tokenizer and chat
template files are not read by the trainer, so a dir whose weights and config are those of the pin passes even if
it was assembled from another revision with the same weight blobs (symlinks are followed). A dir named like an HF
hub snapshot of another commit (40 hex chars) is refused outright.

``target_check`` in the trainer config: ``"pins"`` (default; the only value real training accepts), ``"name"`` (the
directory-name rule only: an override for a smoke, recorded in the run manifest; ``make_configs`` puts it in
``smoke.json`` only, and the trainer refuses it for any config that is not a smoke), ``"none"`` (tests: tiny models).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from jumpspec.model.config import TARGET_REPO, TARGET_REVISION

PINS = Path(__file__).resolve().parent / "configs" / "target_files.json"
SMALL = ("config.json", "model.safetensors.index.json")
MODES = ("pins", "name", "none")


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def pinned_files(pins: Path = PINS, revision: str = TARGET_REVISION) -> dict:
    entry = json.loads(Path(pins).read_text())
    if entry["repo"] != TARGET_REPO or entry["revision"] != revision:
        raise ValueError(f"{pins} pins {entry['repo']}@{entry['revision']}, the trainer needs "
                         f"{TARGET_REPO}@{revision}")
    return {n: v for n, v in entry["files"].items() if n.endswith(".safetensors") or n in SMALL}


def check_name(snap: Path, revision: str = TARGET_REVISION) -> None:
    name = Path(snap).resolve().name
    if len(name) == 40 and all(c in "0123456789abcdef" for c in name) and name != revision:
        raise ValueError(f"target snapshot {name} is a hub snapshot of another revision than the pinned {revision}")


def check_target(snap, revision: str = TARGET_REVISION, *, full: bool = False, pins: Path = PINS) -> dict:
    """Refuse a target dir that is not the pinned revision (module docstring); returns the record for the manifest."""
    snap = Path(snap)
    check_name(snap, revision)
    want = pinned_files(pins, revision)
    have = {p.name for p in snap.glob("*.safetensors")}
    pinned_weights = {n for n in want if n.endswith(".safetensors")}
    if have != pinned_weights:
        raise ValueError(f"{snap}: safetensors differ from the pins (extra {sorted(have - pinned_weights)[:3]}, "
                         f"missing {sorted(pinned_weights - have)[:3]})")
    hashed = blobs = other_names = 0
    for n, v in sorted(want.items()):
        p = snap / n
        if not p.exists():
            raise ValueError(f"{p}: missing (pinned {n})")
        if p.stat().st_size != int(v["size"]):
            raise ValueError(f"{p}: {p.stat().st_size} bytes, pinned {v['size']}")
        if p.is_symlink():            # a blob named by the pinned sha256: cheap evidence; any other name proves nothing
            if p.resolve().name == v["sha256"]:
                blobs += 1
            else:                     # hf_xet / other caches: the name is not the content's sha256, never refused on it
                other_names += 1
        if n in SMALL or full:
            got = _sha(p)
            if got != v["sha256"]:
                raise ValueError(f"{p}: sha256 {got[:12]} != pinned {v['sha256'][:12]}")
            hashed += 1
    return {"mode": "pins", "revision": revision, "files_checked": len(want), "sha256_checked": hashed,
            "blob_names_checked": blobs, "blob_names_not_sha256": other_names, "weights_sha256_verified": bool(full), "pins_sha256": _sha(Path(pins))}


def check(cfg: dict, *, full: bool = False, pins: Path = PINS) -> dict:
    """The trainer's / make_configs' entry: by ``cfg["target_check"]``."""
    mode = cfg.get("target_check", "pins")
    if mode not in MODES:
        raise ValueError(f"target_check {mode!r} not in {MODES}")
    if mode == "pins":
        return check_target(cfg["target_snapshot"], cfg["target_revision"], full=full, pins=pins)
    check_name(Path(cfg["target_snapshot"]), cfg["target_revision"])
    return {"mode": mode, "revision": cfg["target_revision"],
            "note": "OVERRIDE: directory-name rule only, not checked against the pins (smoke only)" if mode == "name"
            else "tests: no check"}
