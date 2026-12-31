"""The 600K selection (near-dup removal, domain allocation, sha256 order) and its write-out, on a tiny synthetic pool."""

from __future__ import annotations

import gzip
import hashlib

import numpy as np

from jumpspec.train import corpus600k as C
from jumpspec.train import prepare_data as PD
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


def _pool(tmp):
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
    PD.build(PD.BuildConfig(out=str(tmp / "prepared"), sources=sources, cat_of=cat_of, heldout_rows=0), TOK)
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
