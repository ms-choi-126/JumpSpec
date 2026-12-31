"""The target snapshot check and the smoke-only overrides (CPU)."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from _train_worker import tiny_cfg, tiny_target, write_corpus_manifest, write_shards
from _util import setup
from jumpspec.model.config import TARGET_REPO, TARGET_REVISION
from jumpspec.model.hybrid import save_hf_snapshot
from jumpspec.train import target_pin as TP
from jumpspec.train.trainer import validate


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _snap_and_pins(tmp: Path) -> tuple[Path, Path]:
    setup()
    snap = tmp / "q38_snap_local"
    save_hf_snapshot(tiny_target(), snap)
    files = {p.name: {"size": p.stat().st_size, "sha256": _sha(p)} for p in snap.iterdir()
             if p.suffix == ".safetensors" or p.name == "config.json"}
    files["tokenizer_config.json"] = {"size": 1, "sha256": "0" * 64}           # not read by the trainer
    pins = tmp / "models.json"
    pins.write_text(json.dumps({"repo": TARGET_REPO, "revision": TARGET_REVISION, "files": files}))
    return snap, pins


def test_pin_check_passes_the_pinned_files_and_refuses_anything_else(tmp_path):
    snap, pins = _snap_and_pins(tmp_path)
    rec = TP.check_target(snap, full=True, pins=pins)
    assert rec["mode"] == "pins" and rec["weights_sha256_verified"] and rec["sha256_checked"] == 2
    link = tmp_path / "linked"                      # weights symlinked from elsewhere: followed, still passes
    link.mkdir()
    for p in snap.iterdir():
        os.symlink(p, link / p.name)
    assert TP.check_target(link, full=True, pins=pins)["files_checked"] == 2

    def refused(d, **kw):
        try:
            TP.check_target(d, pins=pins, **kw)
        except ValueError as e:
            return str(e)
        raise AssertionError(f"{d} passed")

    hub = tmp_path / ("1d4bf0f2" + "0" * 32)        # a hub snapshot dir of another commit
    hub.mkdir()
    assert "another revision" in refused(hub)
    (link / "config.json").unlink()
    (link / "config.json").write_text((snap / "config.json").read_text().replace("}", " }", 1))
    assert "bytes" in refused(link) or "sha256" in refused(link)
    os.symlink(next(snap.glob("*.safetensors")), link / "extra-00002.safetensors")
    assert "extra" in refused(link)
    w = next(snap.glob("*.safetensors"))
    data = bytearray(w.read_bytes())
    data[-1] ^= 1
    w.write_bytes(bytes(data))                      # same size, other content: only the full hash sees it
    TP.check_target(snap, pins=pins)
    assert "sha256" in refused(snap, full=True)


def _hub_cache(tmp: Path, snap: Path, name_of) -> Path:
    """An HF-hub-style cache: snapshots/<rev>/<file> -> ../../blobs/<name_of(file)> (relative symlinks)."""
    root = tmp / "models--Qwen--Qwen3.8-27B"
    (root / "blobs").mkdir(parents=True)
    d = root / "snapshots" / TARGET_REVISION
    d.mkdir(parents=True)
    for p in snap.iterdir():
        blob = root / "blobs" / name_of(p)
        blob.write_bytes(p.read_bytes())
        os.symlink(os.path.relpath(blob, d), d / p.name)
    return d


def test_pin_check_does_not_trust_or_refuse_blob_names(tmp_path):
    """hf_xet caches do not name blobs by the file's sha256: such a cache passes (size + content hash decide), a
    blob named by the pinned sha256 is counted, and wrong content under any name is refused by the content hash."""
    snap, pins = _snap_and_pins(tmp_path)
    xet = _hub_cache(tmp_path / "xet", snap, lambda p: hashlib.sha256(b"xet" + p.name.encode()).hexdigest())
    for full in (False, True):
        rec = TP.check_target(xet, full=full, pins=pins)
        assert rec["blob_names_checked"] == 0 and rec["blob_names_not_sha256"] == 2
        assert rec["sha256_checked"] == (2 if full else 1)
    odd = _hub_cache(tmp_path / "odd", snap, lambda p: "xet-" + p.name)             # not even hex
    assert TP.check_target(odd, full=True, pins=pins)["blob_names_not_sha256"] == 2
    named = _hub_cache(tmp_path / "named", snap, _sha)                             # the classic sha256-named cache
    rec = TP.check_target(named, pins=pins)
    assert rec["blob_names_checked"] == 2 and rec["blob_names_not_sha256"] == 0
    w = next(named.glob("*.safetensors")).resolve()                                # same name and size, other bytes
    data = bytearray(w.read_bytes())
    data[-1] ^= 1
    w.write_bytes(bytes(data))
    try:
        TP.check_target(named, full=True, pins=pins)
    except ValueError as e:
        assert "sha256" in str(e)
    else:
        raise AssertionError("corrupted weights passed the full check")


def test_pins_name_the_trainer_revision():
    want = TP.pinned_files()
    assert "config.json" in want and sum(n.endswith(".safetensors") for n in want) >= 1


def test_name_override_and_smoke_only_corpus_are_smoke_only(tmp_path):
    base = tiny_cfg(tmp_path)
    validate(dict(base, target_check="name", smoke=True))
    for bad in (dict(base, target_check="name"), dict(base, smoke=True, steps=101)):
        try:
            validate(bad)
            raise AssertionError(f"accepted {bad}")
        except ValueError:
            pass
    from _train_worker import run

    write_shards(tmp_path / "train", 16, seed=1)
    write_shards(tmp_path / "heldout", 4, seed=2)
    man = write_corpus_manifest(tmp_path, steps=4)
    man.write_text(json.dumps(dict(json.loads(man.read_text()), smoke_only=True)))
    cfg = tiny_cfg(tmp_path, steps=2, corpus_check="corpus600k", corpus_manifest_sha256=_sha(man))
    try:
        run(cfg, tmp_path / "out_e1")
        raise AssertionError("a corpus for short tests was accepted by another config")
    except ValueError as e:
        assert "only a smoke config" in str(e)
    run(dict(cfg, smoke=True), tmp_path / "out_smoke")
    rec = json.loads((tmp_path / "out_smoke" / "manifest.json").read_text())["run"]
    assert rec["smoke"] and rec["corpus_smoke_only"]
