#!/usr/bin/env python3
"""Select JumpSpec's 600K epoch corpus out of a prepared split and write it as the trainer's split (CPU only).

    python -m jumpspec.train.corpus600k <prepared_dir> --out <dir>      # <prepared_dir> from prepare_data.py

Run it on ``prepare_data.py``'s output (max_len 4096: rows over it dropped, none cut; prompt > 2048,
U+FFFD and non-NFC dropped; heldout split by source_id):

1. Exact-duplicate prompts (sha1 of the prompt token ids) and near-duplicate prompts are reduced to one row per
   cluster. Near duplicates: MinHash over prompt token 5-grams, 128 hashes (``np.random.RandomState(20261119)``
   constants, modulus 2^31 - 1), LSH 32 bands x 4 rows; a row joins the cluster of the first row of its bucket when the
   two signatures agree on >= 0.9 of the hashes. Rows of a bucket are not compared with each other, so some near
   duplicates stay. The kept row of a cluster has the smallest sha256(source_id). The held-out rows are not compared:
   prepare_data keeps their conversations and exact prompts out of the training rows, not their near duplicates.
2. Domain targets chat 210K, STEM 150K, math 120K, code 120K (code = Nemotron code + CodeAlpaca + the new code
   prompts), total 600K. A domain with fewer rows than its target gives all its rows; the shortfall goes to the other
   domains in proportion to their targets, repeated until no domain is short (largest-remainder rounding).
3. Inside a domain the rows are taken in sha256(ORDER_TAG + source_id) order; the selected rows are written in
   row_index order (the prepared train shards concatenated in file order). The trainer's EpochOrder shuffles them.

Output (``--out``): ``train/shard-*.{ids.npy,meta.npz}`` (the prepared format, every row compared with its source),
``heldout`` (a copy of the prepared heldout, which came from the heldout reference), ``selection.tsv.gz`` (draw,
row_index, row_id, source_id), ``cluster_roots.npy``, ``manifest.json``: counts per stage and per domain (prepare's
read / invalid / drop counts, after dedup, allocation, out), the sha256 of the tsv, of the row_id list and of every
shard, the sha256 of the prepared manifest and its tokenizer record (revision + file sha256), and the epoch: usable
rows (a valid anchor under block 15 and max_len 4096) and steps = usable // 32.
"""

from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

from jumpspec.train.prepare_data import (CATEGORIES, listed_shards, npz_content_sha256, sha256_file, shard_hashes,
                                         write_shard)

ORDER_TAG = "ours600k:"         # fixes the order of rows inside a domain: changing it selects another corpus
DOMAIN = {"chat": "chat", "stem": "stem", "math": "math", "code": "code", "codealpaca": "code"}
TARGETS = {"chat": 210_000, "stem": 150_000, "math": 120_000, "code": 120_000}
NH, BANDS, ROWS_PER_BAND, AGREE = 128, 32, 4, 0.9
P = 2**31 - 1
HASH_SEED = 20261119
EPOCH_TAG = 0x0E0C            # the trainer's EpochOrder stream: default_rng([EPOCH_TAG, seed, epoch])
BLOCK, MAX_LEN, SEQS_PER_STEP, SEED = 15, 4096, 32, 20260923


def allocate(avail, targets, total):
    """Short domains give all their rows; the rest share the remainder in proportion to their targets."""
    alloc, open_ = {}, set(targets)
    remaining = total
    while True:
        tsum = sum(targets[d] for d in open_)
        share = {d: remaining * targets[d] / tsum for d in open_}
        short = {d for d in open_ if avail[d] < share[d]}
        if not short:
            fl = {d: int(share[d]) for d in open_}
            left = remaining - sum(fl.values())
            for d in sorted(open_, key=lambda d: (fl[d] - share[d], d))[:left]:
                fl[d] += 1
            alloc.update(fl)
            return alloc
        for d in short:
            alloc[d] = avail[d]
            remaining -= avail[d]
            open_.discard(d)


def verify_prepared(prepared: Path, manifest: dict) -> None:
    """The shards of both splits must be the files that prepare_data listed in its manifest, byte for byte."""
    def shards(names):
        return {n for n in names if n.startswith(("train/", "heldout/")) and n.endswith((".ids.npy", ".meta.npz"))}

    listed = manifest.get("output_files", {})
    want = shards(listed)
    have = shards(p.relative_to(prepared).as_posix() for p in prepared.glob("*/*"))
    if not want:
        raise SystemExit(f"{prepared}/manifest.json lists no shards: run prepare_data again")
    if want != have:
        raise SystemExit(f"{prepared} does not hold the shards of its manifest: {sorted(want ^ have)[:3]}")
    for name in sorted(want):
        path = prepared / name
        if path.stat().st_size != listed[name]["bytes"] or sha256_file(path) != listed[name]["sha256"]:
            raise SystemExit(f"{path} differs from the manifest: it is damaged or from another run of prepare_data")


def check_disjoint(train: dict, chosen: list[int], heldout: dict) -> None:
    """No selected row may share its row_id, its conversation or its exact prompt with a held-out row."""
    def keys(split, i):
        return (("row_id", str(split["row_id"][i])), ("source_id", str(split["source_id"][i])),
                ("prompt", np.asarray(split["ids"][i][: int(split["prompt_len"][i])], dtype=np.int32).tobytes()))

    held = {key for i in range(len(heldout["ids"])) for key in keys(heldout, i)}
    for i in chosen:
        if shared := [name for name, value in keys(train, i) if (name, value) in held]:
            raise SystemExit(f"train row {train['row_id'][i]} has the {shared[0]} of a held-out row")


def split_shards(prepared, split: str = "train") -> list[str]:
    return sorted(str(p) for p in (Path(prepared) / split).glob("shard-*.ids.npy"))


def read_split(prepared, split: str = "train") -> dict:
    """Every row of a prepared split, in row_index order: ids (views), prompt_len, category, row_id, ..."""
    cols = collections.defaultdict(list)
    for sp in split_shards(prepared, split):
        ids = np.load(sp, mmap_mode="r")
        with np.load(sp.removesuffix(".ids.npy") + ".meta.npz") as npz:
            z = {k: npz[k] for k in npz.files}
        off = z["offsets"]
        for i in range(len(z["prompt_len"])):
            cols["ids"].append(ids[off[i]: off[i + 1]])
            for k in ("prompt_len", "category", "truncated", "row_id", "source_id", "src_file", "src_offset"):
                cols[k].append(z[k][i])
    return cols


def signature(p: np.ndarray, A: np.ndarray, B: np.ndarray, phash: str) -> np.ndarray:
    if len(p) >= 5:
        g = np.unique((p[:-4] * 1000003 + p[1:-3] * 10007 + p[2:-2] * 101 + p[3:-1] * 7 + p[4:]) % P)
        return ((A[:, None] * g[None, :] + B[:, None]) % P).min(axis=1)
    return np.full(NH, int(phash[:8], 16) % P, dtype=np.int64)


def select(prepared, targets=None, total: int | None = None,
           exclude_row_ids: set | None = None) -> tuple[list[int], dict, np.ndarray]:
    """(chosen row indices in row_index order, counts, cluster roots) of the rules in the module docstring.
    ``exclude_row_ids`` (off by default; a recipe change): these rows and every row of their duplicate clusters are
    removed after the clustering, before the allocation."""
    targets = dict(TARGETS if targets is None else targets)
    total = sum(targets.values()) if total is None else total
    rng = np.random.RandomState(HASH_SEED)
    A = rng.randint(1, P - 1, size=NH, dtype=np.int64)
    B = rng.randint(0, P - 1, size=NH, dtype=np.int64)
    sid, rid, dom, phash, sig = [], [], [], [], []
    for sp in split_shards(prepared):
        ids = np.load(sp, mmap_mode="r")
        npz = np.load(sp.removesuffix(".ids.npy") + ".meta.npz", allow_pickle=True)
        z = {k: npz[k] for k in npz.files}
        off, pl, cat = z["offsets"], z["prompt_len"], z["category"]
        for i in range(len(pl)):
            p = np.asarray(ids[off[i]: off[i] + int(pl[i])], dtype=np.int64)
            phash.append(hashlib.sha1(p.tobytes()).hexdigest())
            sig.append(signature(p, A, B, phash[-1]))
            c = CATEGORIES[int(cat[i])]
            if c not in DOMAIN:
                raise SystemExit(f"row with category {c} in {sp}")
            dom.append(DOMAIN[c])
            sid.append(str(z["source_id"][i]))
            rid.append(str(z["row_id"][i]))
    n = len(sid)
    if n == 0:
        raise SystemExit(f"{prepared}: no train rows")
    sig = np.stack(sig)
    parent = np.arange(n)

    def find(x):
        r = x
        while parent[r] != r:
            r = parent[r]
        while parent[x] != r:
            parent[x], x = r, parent[x]
        return r

    first: dict[str, int] = {}
    for i, h in enumerate(phash):                     # exact duplicates
        if h in first:
            parent[find(i)] = find(first[h])
        else:
            first[h] = i
    for b in range(BANDS):                            # near duplicates
        band = np.ascontiguousarray(sig[:, b * ROWS_PER_BAND:(b + 1) * ROWS_PER_BAND])
        buckets = collections.defaultdict(list)
        for i, row in enumerate(band):
            buckets[row.tobytes()].append(i)
        for v in buckets.values():
            if len(v) < 2:
                continue
            h0 = v[0]
            for j in v[1:]:
                if find(j) != find(h0) and (sig[h0] == sig[j]).mean() >= AGREE:
                    parent[find(j)] = find(h0)
    roots = np.array([find(i) for i in range(n)])
    key = [hashlib.sha256(s.encode()).hexdigest() for s in sid]
    best: dict[int, int] = {}
    for i in range(n):
        r = roots[i]
        if r not in best or key[i] < key[best[r]]:
            best[r] = i
    keep = np.zeros(n, bool)
    keep[list(best.values())] = True
    excluded = {}
    if exclude_row_ids:
        hit = [i for i in range(n) if rid[i] in exclude_row_ids]
        bad_roots = {int(roots[i]) for i in hit}
        drop = np.array([int(r) in bad_roots for r in roots], bool)
        excluded = {"listed": len(exclude_row_ids), "listed_found": len(hit), "rows_in_their_clusters": int(drop.sum()),
                    "kept_rows_removed": int((keep & drop).sum())}
        keep &= ~drop
    sizes = collections.Counter(collections.Counter(roots.tolist()).values())
    before = collections.Counter(dom)
    avail = collections.Counter(d for d, k in zip(dom, keep) if k)
    alloc = allocate({d: avail[d] for d in targets}, targets, total)
    chosen: list[int] = []
    for d in targets:
        rows = [i for i in range(n) if keep[i] and dom[i] == d]
        rows.sort(key=lambda i: hashlib.sha256((ORDER_TAG + sid[i]).encode()).hexdigest())
        chosen += rows[:alloc[d]]
    chosen.sort()
    counts = {"rows_in": n, "rows_by_domain_in": dict(before), "rows_after_dedup": int(keep.sum()),
              "rows_by_domain_after_dedup": dict(avail), "dropped_as_duplicates": int(n - keep.sum()),
              "cluster_size_hist": {str(k): v for k, v in sorted(sizes.items())},
              "largest_clusters": sorted(collections.Counter(roots.tolist()).values(), reverse=True)[:10],
              "allocation": alloc, "rows_out": len(chosen),
              "shares_out": {d: round(alloc[d] / max(len(chosen), 1), 4) for d in alloc},
              "rows_by_domain_out": dict(collections.Counter(dom[i] for i in chosen)),
              "row_ids": [rid[i] for i in chosen], "source_ids": [sid[i] for i in chosen]}
    if exclude_row_ids:
        counts["excluded"] = excluded
    return chosen, counts, roots


def epoch_info(prompt_len: np.ndarray, length: np.ndarray, row_id: np.ndarray, seed: int = SEED,
               block: int = BLOCK, max_len: int = MAX_LEN, seqs_per_step: int = SEQS_PER_STEP) -> dict:
    """The trainer's epoch over a split: usable rows (``min(len, max_len) - block - 2 >= prompt_len - 1``), steps =
    usable // seqs_per_step, and the sha256 of the row_ids of the epoch's draws (training order)."""
    usable = np.flatnonzero(np.minimum(length, max_len) - block - 2 >= prompt_len - 1)
    steps = len(usable) // seqs_per_step
    order = usable[np.random.default_rng([EPOCH_TAG, seed, 0]).permutation(len(usable))][: steps * seqs_per_step]
    return {"block": block, "max_len": max_len, "seqs_per_step": seqs_per_step, "seed": seed,
            "usable_rows": int(len(usable)), "steps": int(steps),
            "sha256_row_id_training_order": hashlib.sha256("\n".join(row_id[order].tolist()).encode()).hexdigest()}


def run(prepared, out, targets=None, total: int | None = None, shard_rows: int = 50_000,
        min_rows: int | None = None, exclude_row_ids=None) -> dict:
    """``min_rows``: refuse (before writing anything) when fewer rows than this can be selected; any row count other
    than the target total prints a NOTE. ``exclude_row_ids`` (a path or a set): see ``select``."""
    t0 = time.time()
    prepared, out = Path(prepared), Path(out)
    if out.exists():
        raise SystemExit(f"{out} exists; not overwriting")
    if not (prepared / "heldout").is_dir():
        raise SystemExit(f"{prepared}/heldout: the prepared split has no heldout directory (re-run prepare_data)")
    man_path = prepared / "manifest.json"
    pman = json.loads(man_path.read_text())
    verify_prepared(prepared, pman)
    max_len = int(pman.get("rules", {}).get("max_len", MAX_LEN))
    excl_rec = None
    if isinstance(exclude_row_ids, (str, os.PathLike)):
        excl_rec = {"path": str(exclude_row_ids), "sha256": sha256_file(exclude_row_ids)}
        exclude_row_ids = {ln.strip() for ln in Path(exclude_row_ids).read_text().splitlines() if ln.strip()}
    chosen, counts, roots = select(prepared, targets, total, exclude_row_ids or None)
    want = sum((TARGETS if targets is None else targets).values()) if total is None else total
    if counts["rows_out"] != want:
        print(f"NOTE: {counts['rows_out']:,} rows selected, not {want:,} (rows after dedup "
              f"{counts['rows_after_dedup']:,}; allocation {counts['allocation']})", file=sys.stderr, flush=True)
    if min_rows is not None and counts["rows_out"] < min_rows:
        raise SystemExit(f"REFUSED: only {counts['rows_out']:,} rows can be selected, below the floor {min_rows:,} "
                         "(--min-rows); nothing written")
    src = read_split(prepared)
    check_disjoint(src, chosen, read_split(prepared, "heldout"))
    part = Path(f"{out}.partial-{os.getpid()}")
    (part / "train").mkdir(parents=True)
    np.save(part / "cluster_roots.npy", roots)
    rid_ids, sid_ids = counts.pop("row_ids"), counts.pop("source_ids")
    with open(part / "selection.tsv.gz", "wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw,
                                                                      mtime=0) as gz:
        lines = ["draw\trow_index\trow_id\tsource_id"] + [f"{k}\t{i}\t{r}\t{s}" for k, (i, r, s)
                                                          in enumerate(zip(chosen, rid_ids, sid_ids))]
        gz.write(("\n".join(lines) + "\n").encode())
    shards = []
    for k in range(0, len(chosen), shard_rows):
        rows = [{"ids": np.asarray(src["ids"][i], dtype=np.int32), "prompt_len": int(src["prompt_len"][i]),
                 "category": CATEGORIES[int(src["category"][i])], "row_id": str(src["row_id"][i]),
                 "source_id": str(src["source_id"][i]), "src_file": int(src["src_file"][i]),
                 "src_offset": int(src["src_offset"][i])} for i in chosen[k: k + shard_rows]]
        s = write_shard(str(part / "train" / f"shard-{k // shard_rows:05d}"), rows, max_len)
        s["ids_sha256"] = sha256_file(part / "train" / s["ids"])
        s["meta_content_sha256"] = npz_content_sha256(part / "train" / s["meta"])
        shards.append(s)
    sub = read_split(part)                                            # verify against the source
    if len(sub["ids"]) != len(chosen):
        raise SystemExit("written split has another row count")
    for j, i in enumerate(chosen):
        if (int(sub["prompt_len"][j]) != int(src["prompt_len"][i]) or str(sub["row_id"][j]) != str(src["row_id"][i])
                or not np.array_equal(sub["ids"][j], src["ids"][i])):
            raise SystemExit(f"row {j} (source {i}) differs from the source")
    shutil.copytree(prepared / "heldout", part / "heldout")              # a copy: the corpus directory can be moved on its own
    held_hashes = listed_shards(pman, "heldout")
    if shard_hashes(part / "heldout") != held_hashes:
        raise SystemExit("prepared heldout/ changed while the corpus was built")
    L = np.array([len(x) for x in sub["ids"]], dtype=np.int64)
    Pl = np.array(sub["prompt_len"], dtype=np.int64)
    rid_arr = np.array([str(x) for x in sub["row_id"]], dtype=object)
    rid_blob = "\n".join(rid_ids).encode()
    manifest = {
        "created_unix": int(time.time()), "script": "jumpspec/train/corpus600k.py",
        "script_sha256": sha256_file(__file__), "argv": sys.argv,
        "prepared_manifest_sha256": sha256_file(man_path),
        "rules": {"near_dup": f"MinHash prompt token 5-grams, {NH} hashes (RandomState({HASH_SEED})), LSH {BANDS} bands x "
                              f"{ROWS_PER_BAND} rows, signature agreement >= {AGREE} with the first row of a bucket; "
                              "exact prompt duplicates joined; "
                              "keep min sha256(source_id)",
                  "targets": dict(TARGETS if targets is None else targets),
                  "short_domain": "all rows of a short domain; the shortfall shared by the others in proportion to "
                                  "their targets, repeated",
                  "order_in_domain": f"sha256('{ORDER_TAG}' + source_id)", "row_order_in_file": "row_index",
                  "domain_of_category": DOMAIN},
        "stages": {"prepare": {"rows_read": pman.get("counts", {}).get("rows_read"),
                               "invalid_by_reason": pman.get("counts", {}).get("invalid_by_reason"),
                               "drops_by_reason": pman.get("counts", {}).get("drops_by_reason"),
                               "rows_kept": pman.get("counts", {}).get("rows_kept"),
                               "train_rows": pman.get("splits", {}).get("train", {}).get("rows"),
                               "heldout_rows": pman.get("splits", {}).get("heldout", {}).get("rows"),
                               "train_categories": pman.get("splits", {}).get("train", {}).get("categories")},
                   "select": counts},
        "splits": {"train": {"rows": len(chosen), "tokens": int(L.sum()), "response_tokens": int((L - Pl).sum()),
                             "categories": dict(sorted(collections.Counter(
                                 CATEGORIES[int(c)] for c in sub["category"]).items())),
                             "shards": shards},
                   "heldout": {"copy_of": "prepared heldout",
                               "sha256": held_hashes,
                               "rows": pman.get("splits", {}).get("heldout", {}).get("rows")}},
        "sha256_row_id_sorted_by_row_index": hashlib.sha256(rid_blob).hexdigest(),
        "sha256_tsv_gz": sha256_file(part / "selection.tsv.gz"),
        "epoch": epoch_info(Pl, L, rid_arr, max_len=max_len),
        "format": pman.get("format"),
        # the tokenizer revision + file sha256 the rows were tokenized with (prepare_data's record), carried over:
        # the heldout is a copy, so the trainer's tokenizer check reads it here (jumpspec.train.provenance)
        "tokenizer": pman.get("tokenizer") if isinstance(pman.get("tokenizer"), dict) else None,
        "min_rows": min_rows,
        "exclude_row_ids": excl_rec if excl_rec else (None if not exclude_row_ids else
                                                       {"rows": len(exclude_row_ids)}),
    }
    if pman.get("smoke_only"):         # a SMOKE-ONLY prepared view stays SMOKE-ONLY (the trainer refuses it for training)
        manifest = {"smoke_only": True, "label": pman.get("label", "SMOKE-ONLY"), **manifest}
    manifest["seconds"] = round(time.time() - t0, 1)
    (part / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    os.replace(part, out)
    return manifest


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prepared")
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard-rows", type=int, default=50_000)
    ap.add_argument("--min-rows", type=int, default=590_000,
                    help="refuse when fewer rows can be selected (a NOTE for any count other than 600,000)")
    ap.add_argument("--exclude-row-ids", default=None,
                    help="OFF by default (a recipe change): drop these train rows and their duplicate clusters "
                         "before the allocation")
    a = ap.parse_args(argv)
    man = run(a.prepared, a.out, shard_rows=a.shard_rows, min_rows=a.min_rows, exclude_row_ids=a.exclude_row_ids)
    print(json.dumps({"select": {k: man["stages"]["select"][k] for k in ("rows_in", "rows_after_dedup", "allocation",
                                                                         "rows_out")}, "epoch": man["epoch"]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
