"""The 600K selection (near-dup removal, domain allocation, sha256 order) and its write-out, on a tiny synthetic pool."""

from __future__ import annotations

import gzip
import hashlib
import json
import shutil

import numpy as np
import pytest

from jumpspec.train import corpus600k as C
from jumpspec.train import prepare_data as PD
from jumpspec.train.data import TrainShards
from jumpspec.train.provenance import verify_corpus
from test_prepare import TOK, _ledger, _row, _write

TARGETS = {"chat": 6, "stem": 4, "math": 3, "code": 3}


def test_allocate_fills_from_the_other_domains():
    """Short domains give all their rows, the others share the rest in proportion to their targets."""
    avail = {"chat": 300_000, "stem": 200_000, "math": 100_000, "code": 50_000}
    assert C.allocate(avail, C.TARGETS, 600_000) == {"code": 50_000, "math": 100_000, "chat": 262_500, "stem": 187_500}


def test_allocate_breaks_ties_by_name():
    """Not by the order of a set of strings, which changes with PYTHONHASHSEED."""
    names = ["b", "d", "a", "c"]
    assert C.allocate(dict.fromkeys(names, 9), dict.fromkeys(names, 1), 6) == {"a": 2, "b": 2, "c": 1, "d": 1}


def _pool(tmp, heldout_rows=0):
    long_text = " ".join(f"word{k}" for k in range(150))
    rows, cat_of = [], {}
    for i in range(12):
        rows.append(_row(f"c{i}", f"chat prompt number {i} about topic {i * 7}", "a chat answer " * 8))
        cat_of[f"c{i}"] = "chat"
    rows.append(_row("c-exact", "chat prompt number 3 about topic 21", "another answer " * 8))   # exact dup of c3
    cat_of["c-exact"] = "chat"
    rows.append(_row("c-long-a", long_text, "long answer " * 8))
    rows.append(_row("c-long-b", long_text + " end", "long answer two " * 8))                    # near dup of a
    cat_of.update({"c-long-a": "chat", "c-long-b": "chat"})
    for i in range(6):
        rows.append(_row(f"s{i}", f"science question {i}: why {i * 13}?", "a stem answer " * 8))
        cat_of[f"s{i}"] = "stem"
    for i in range(5):
        rows.append(_row(f"extra-math-m{i}", f"compute {i} + {i * 11}", "a math answer " * 8))
    rows.append(_row("extra-code-x0", "write a python function", "def f(): pass " * 8))
    rows.append(_row("ca0", "write a sql query", "select 1; " * 8))
    cat_of["ca0"] = "codealpaca"
    path = tmp / "gen-0.jsonl"
    _write(path, rows)
    _ledger(path, len(rows))
    sources, fail = PD.extra_sources([str(path)])
    assert not fail, fail
    PD.build(PD.BuildConfig(out=str(tmp / "prepared"), sources=sources, cat_of=cat_of, heldout_rows=heldout_rows), TOK)
    return tmp / "prepared"


def test_stage_counts_quotas_and_order(tmp_path):
    prepared = _pool(tmp_path)
    total = sum(TARGETS.values())
    man = C.run(prepared, tmp_path / "sel", targets=TARGETS, total=total)
    sel = man["stages"]["select"]
    assert sel["rows_in"] == 12 + 3 + 6 + 5 + 2 == man["stages"]["prepare"]["train_rows"]
    assert sel["dropped_as_duplicates"] == 2                     # the exact and the near duplicate
    assert sel["rows_by_domain_after_dedup"] == {"chat": 13, "stem": 6, "math": 5, "code": 2}
    # code is short (2 < 3): all of it; the other 14 shared 6:4:3 with largest-remainder rounding
    assert sel["allocation"] == {"code": 2, "chat": 7, "stem": 4, "math": 3}
    assert sel["rows_out"] == total and man["splits"]["train"]["rows"] == total
    assert sel["rows_by_domain_out"] == sel["allocation"]
    # inside a domain: the first rows in sha256('ours600k:' + source_id) order among the kept ones
    with gzip.open(tmp_path / "sel" / "selection.tsv.gz", "rt") as fh:
        lines = fh.read().splitlines()
    assert lines[0] == "draw\trow_index\trow_id\tsource_id" and len(lines) == total + 1
    sids = [ln.split("\t")[3] for ln in lines[1:]]
    idx = [int(ln.split("\t")[1]) for ln in lines[1:]]
    assert idx == sorted(idx)
    stem_all = sorted((f"s{i}" for i in range(6)), key=lambda s: hashlib.sha256(("ours600k:" + s).encode()).hexdigest())
    assert sorted(s for s in sids if s.startswith("s")) == sorted(stem_all[:4])
    for pair in (("c3", "c-exact"), ("c-long-a", "c-long-b")):  # a cluster keeps its min sha256(source_id) only
        keep = min(pair, key=lambda s: hashlib.sha256(s.encode()).hexdigest())
        assert [s for s in pair if s in sids] in ([], [keep])
    # the written rows equal the prepared rows, and the epoch is usable // 32
    src = C.read_split(prepared)
    out = C.read_split(tmp_path / "sel")
    for j, i in enumerate(idx):
        assert np.array_equal(out["ids"][j], src["ids"][i]) and out["row_id"][j] == src["row_id"][i]
    assert man["epoch"]["usable_rows"] == total and man["epoch"]["steps"] == total // 32
    assert (tmp_path / "sel" / "heldout").exists()


def test_selection_deterministic(tmp_path):
    prepared = _pool(tmp_path)
    total = sum(TARGETS.values())
    a = C.run(prepared, tmp_path / "a", targets=TARGETS, total=total)
    b = C.run(prepared, tmp_path / "b", targets=TARGETS, total=total)
    for k in ("sha256_tsv_gz", "sha256_row_id_sorted_by_row_index"):
        assert a[k] == b[k]
    assert a["epoch"] == b["epoch"]
    assert [s["ids_sha256"] for s in a["splits"]["train"]["shards"]] == \
           [s["ids_sha256"] for s in b["splits"]["train"]["shards"]]
    try:
        C.run(prepared, tmp_path / "a", targets=TARGETS, total=total)
    except SystemExit:
        pass
    else:
        raise AssertionError("an existing output must not be overwritten")


def test_near_duplicate_signature():
    rng = np.random.RandomState(C.HASH_SEED)
    A = rng.randint(1, C.P - 1, size=C.NH, dtype=np.int64)
    B = rng.randint(0, C.P - 1, size=C.NH, dtype=np.int64)
    p = np.arange(400, dtype=np.int64) % 97 * 3 + np.arange(400) // 97
    q = p.copy()
    q[-1] += 1
    sp, sq = C.signature(p, A, B, "0" * 40), C.signature(q, A, B, "0" * 40)
    assert (sp == sq).mean() >= C.AGREE
    far = C.signature(np.arange(400, dtype=np.int64) * 7 + 1000, A, B, "0" * 40)
    assert (sp == far).mean() < 0.5
    short = C.signature(np.array([1, 2, 3]), A, B, "ab" * 20)
    assert (short == int("abababab", 16) % C.P).all()


def test_shards_must_be_the_ones_of_the_manifest(tmp_path):
    """A mix of two runs of prepare_data, or a damaged file, must not become a corpus."""
    (tmp_path / "x").mkdir()
    prepared, total = _pool(tmp_path / "x", heldout_rows=8), 12
    C.run(prepared, tmp_path / "good", targets=TARGETS, total=total)

    def broken(name, change):
        copy = tmp_path / name
        shutil.copytree(prepared, copy)
        change(copy)
        with pytest.raises(SystemExit, match="manifest"):
            C.run(copy, tmp_path / f"{name}-out", targets=TARGETS, total=total)
        assert not (tmp_path / f"{name}-out").exists()

    def flip(path):
        raw = bytearray(path.read_bytes())
        raw[-1] ^= 1
        path.write_bytes(raw)

    broken("extra", lambda d: [shutil.copy(d / f"train/shard-00000.{e}", d / f"train/shard-00001.{e}")
                               for e in ("ids.npy", "meta.npz")])
    broken("missing", lambda d: (d / "heldout/shard-00000.meta.npz").unlink())
    broken("train", lambda d: flip(d / "train/shard-00000.ids.npy"))
    broken("heldout", lambda d: flip(d / "heldout/shard-00000.ids.npy"))
    broken("swapped", lambda d: [shutil.copy(d / f"train/shard-00000.{e}", d / f"heldout/shard-00000.{e}")
                                 for e in ("ids.npy", "meta.npz")])
    broken("unlisted", lambda d: (d / "manifest.json").write_text(
        json.dumps({**json.loads((d / "manifest.json").read_text()), "output_files": {}})))


def test_heldout_must_be_the_one_of_the_manifest(tmp_path):
    (tmp_path / "x").mkdir()
    out = tmp_path / "out"
    C.run(_pool(tmp_path / "x", heldout_rows=8), out, targets=TARGETS, total=12)
    cfg = {"train_data": str(out / "train"), "heldout_data": str(out / "heldout")}
    assert verify_corpus(cfg) == 1
    with pytest.raises(ValueError, match="held-out"):
        verify_corpus({**cfg, "heldout_data": cfg["train_data"]})
    (out / "heldout/shard-00000.meta.npz").unlink()
    with pytest.raises(ValueError, match="held-out"):
        verify_corpus(cfg, ids=False)                   # also at every start of the trainer


@pytest.mark.parametrize("shared", ["row_id", "source_id", "prompt"])
def test_no_row_of_both_splits(shared):
    train = {"row_id": ["a", "b"], "source_id": ["A", "B"], "prompt_len": [2, 2],
             "ids": [np.array([1, 2, 3]), np.array([4, 5, 6])]}
    held = {"row_id": ["c"], "source_id": ["C"], "prompt_len": [2], "ids": [np.array([7, 8, 3])]}
    C.check_disjoint(train, [0, 1], held)
    held["ids" if shared == "prompt" else shared] = [np.array([4, 5, 9])] if shared == "prompt" else [train[shared][1]]
    C.check_disjoint(train, [0], held)              # only the selected rows count
    with pytest.raises(SystemExit, match=f"b has the {shared}"):
        C.check_disjoint(train, [0, 1], held)


def test_heldout_from_checks_the_reference(tmp_path):
    """Both kinds of reference give the same ids; a changed or unlisted held-out split is refused."""
    (tmp_path / "x").mkdir()
    prepared, out = _pool(tmp_path / "x", heldout_rows=8), tmp_path / "out"
    C.run(prepared, out, targets=TARGETS, total=12)
    ids = PD.heldout_from(prepared)
    assert ids and ids == PD.heldout_from(out)
    for ref in (prepared, out):
        for e in ("ids.npy", "meta.npz"):
            shutil.copy(ref / f"train/shard-00000.{e}", ref / f"heldout/shard-00000.{e}")
        with pytest.raises(SystemExit, match="not the one of its manifest"):
            PD.heldout_from(ref)
    (out / "manifest.json").write_text("{}")
    with pytest.raises(SystemExit, match="no held-out hashes"):
        PD.heldout_from(out)


def test_brackets_in_a_path_are_not_a_pattern(tmp_path):
    """``pool[1]`` must not read the shards of ``pool1``."""
    for name, rows in (("pool[1]", 8), ("pool1", 4)):
        (tmp_path / name).mkdir()
        _pool(tmp_path / name, heldout_rows=rows)
    path = tmp_path / "pool[1]" / "prepared"
    assert all(s.startswith(str(path)) for s in C.split_shards(path)) and C.split_shards(path)
    with np.load(path / "heldout/shard-00000.meta.npz") as m:
        assert len(TrainShards(path / "heldout")) == len(m["prompt_len"])


def test_partly_read_sources_stay_smoke_only(tmp_path):
    path = tmp_path / "gen-0.jsonl"
    rows = [_row(f"c{i}", f"chat prompt number {i} about topic {i * 7}", "a chat answer " * 8) for i in range(40)]
    _write(path, rows)
    _ledger(path, len(rows))
    sources, _ = PD.extra_sources([str(path)])
    cat_of = {f"c{i}": "chat" for i in range(40)}
    for limit in (None, path.stat().st_size // 2):
        out = tmp_path / f"prepared-{limit}"
        PD.build(PD.BuildConfig(out=str(out), sources=sources, cat_of=cat_of, heldout_rows=4, limit_bytes=limit), TOK)
        assert json.loads((out / "manifest.json").read_text())["smoke_only"] is (limit is not None)
