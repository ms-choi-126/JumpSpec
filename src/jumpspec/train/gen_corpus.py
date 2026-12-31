#!/usr/bin/env python3
"""Generate the target's own responses for NEW prompts with the earlier pool's exact generation recipe.

Responses of an earlier generation run with the same weights and the same recipe (the "pool") are reused as they are.
Prompts that are not in the pool are generated here and written in the same row and ledger format, so
``prepare_data.py --extra-gen`` reads both. Without a pool, skip step 1 and leave out ``--pool-index``.

A prompt row is one JSON line: ``{"id": "a-1", "category": "math", "conversations": [{"role": "user", "content":
"..."}]}``. ``category`` is chat, stem, math or code, and prepare_data.py needs it.

    # 1. the pool's prompt index (once; CPU)
    python -m jumpspec.train.gen_corpus pool-index --pool POOL/pool.jsonl --out pool_index.json.gz
    # 2. the new prompts minus the pool, split round-robin into one input per GPU (CPU)
    python -m jumpspec.train.gen_corpus plan --prompts new_prompts.jsonl [more.jsonl ...] --pool-index pool_index.json.gz \
        --out-dir GEN --shards 4
    # 2b. the prompt template / length check of step 3, on the CPU (refuses before any GPU is used)
    python -m jumpspec.train.gen_corpus precheck --input GEN/in-*.jsonl --model SNAPSHOT_DIR_AT_37561816 --out GEN/precheck.json
    # 3. one generation process per GPU (vLLM offline, TP1; --resume continues at the last chunk)
    CUDA_VISIBLE_DEVICES=0 python -m jumpspec.train.gen_corpus generate --input GEN/in-0.jsonl --output GEN/out-0.jsonl \
        --model SNAPSHOT_DIR_AT_37561816
    # 4. prepare_data.py ... --extra-gen GEN/out-*.jsonl

The recipe (``RECIPE``):

* vLLM offline ``LLM.chat`` with the model's own chat template, ``chat_template_kwargs={"enable_thinking": False}``,
  no system prompt added; bf16, TP 1, DP 1, max_model_len 40960, max_num_seqs 256, gpu_memory_utilization 0.90,
  seed 42, prefix caching off, ``VLLM_ENABLE_V1_MULTIPROCESSING=0``; ``SamplingParams(temperature=0.0, top_p=1.0,
  max_tokens=16384)`` and nothing else (greedy; vLLM's defaults for everything not named: no top-k / min-p /
  penalties, stop at the model's EOS ids, ``skip_special_tokens=True``).
* mode all-turns: one request per assistant turn, conditioned on its original prefix (every prompt here is a
  single user turn plus an empty assistant placeholder, which ``plan`` adds).
* prompts whose rendering reaches max_model_len are not requested (counted in ``rejected``); requests in chunks of
  2000 (the output and the ledger are durable at every chunk boundary).
* a completion with finish_reason "length" (16384 tokens) is dropped (``turns_truncated``); the stored answer is
  ``completion.text.strip()``; an empty answer or one with a think marker is rejected; nothing is backfilled.
* ``train_max_length`` 4096 is recorded and only counts turns whose prompt + answer exceed it
  (``turns_over_window``); the pool recorded 3072 under the same meaning.

Output rows (the pool's format): the input row with ``conversations`` = prefix + the assistant turn
``{"role": "assistant", "content": answer, "reasoning_content": ""}``, ``id = "<source id>::turn<k>"``,
``source_id``, ``turn_index`` k, ``status: "success"``. The ledger ``<output>.manifest.json`` carries the settings,
counts and the generation packages (vllm, torch, transformers, tokenizers versions).

Not reproducible bit for bit, by nature: greedy decoding in bf16 depends on the batch composition and the kernels
(vLLM version, GPU), so a prompt generated here can differ from what the pool's run would have written at a near-tie.
The recipe is the same; the record says which engine ran.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Iterator, Sequence

from jumpspec.train.prepare_data import (EXTRA_PREFIXES, MODEL_ID, OWN_CATEGORIES, POOL_REVISION, REVISION,
                                       TOKENIZER_SHA256, prompt_hash, qwen38_prompt_reference, sha256_file)

THINK_END = "</think>"
POOL_ENGINE = {"vllm": "0.29.0", "torch": "2.13.0", "transformers": "5.17.0", "tokenizers": "0.23.2"}
RECIPE: dict[str, Any] = {
    "mode": "all-turns", "temperature": 0.0, "top_p": 1.0, "max_tokens": 16384, "enable_thinking": False,
    "max_model_len": 40960, "max_num_seqs": 256, "gpu_memory_utilization": 0.9, "tensor_parallel_size": 1,
    "data_parallel_size": 1, "seed": 42, "chunk_size": 2000, "train_max_length": 4096, "dtype": "bfloat16",
    "enable_prefix_caching": False,
}
# The weights the pool was generated with (identical at REVISION and POOL_REVISION): LFS sha256 and size per shard.
WEIGHT_SHARDS = {
    "model-00001-of-00018.safetensors": ("ba0ce20aae489ad196733da5064bcdf159a1fe84f53336648196e1ebb7751b1c", 3966730552),
    "model-00002-of-00018.safetensors": ("06a148c01bfbe3faa14a5f184a7ff29a706f7ae1c8b2705d2058e26d17a001fb", 3043080328),
    "model-00003-of-00018.safetensors": ("2e1bf62cbcd406eaa64b60d10353e1f0ef4039d0976e56f05cabe953454f9968", 2542796952),
    "model-00004-of-00018.safetensors": ("511e34063187882659753c4d93f3859f93c019fd438d8813071921c81d9a3f1a", 3988973152),
    "model-00005-of-00018.safetensors": ("635cb53446dc74f219740fc59e18b774f877b803b9722e289ca62575a6efa701", 2099339864),
    "model-00006-of-00018.safetensors": ("0bc5214fac607f0e6cc92eec3789d4b8559410ef9fce66621ba8158e8410dae0", 3979553696),
    "model-00007-of-00018.safetensors": ("80b0c49033e9a0d5762562aa12f4acdb7f54da586f3d0110f28c48d91cf07892", 2108759344),
    "model-00008-of-00018.safetensors": ("7192c5b66185d3592927daabee1cc19e6f6e0ce75988ee20e824b624765fda79", 3979553696),
    "model-00009-of-00018.safetensors": ("af3c48cc37af44f3db6ae0579baf019180d48d9c527caa0a1f03ff85813a56d8", 2108759344),
    "model-00010-of-00018.safetensors": ("163490a76f3bea3a40855b7efc04ce6d27afaf1a34f0bbde495b9491f76457c9", 3979553696),
    "model-00011-of-00018.safetensors": ("5f3ae1b948aeee39da77aec558e8236cd65fe4d7cb7686a76bb007acc563c6d8", 2108759344),
    "model-00012-of-00018.safetensors": ("a3de1c7114677a8f5ac5c4892c90e8238ea5c1e2038c80e757dfc87c3902ca55", 3979553696),
    "model-00013-of-00018.safetensors": ("06ab79a41f74c9c5cb734816feb0c7fc364104b227165ee7391231e1155aa02a", 2108759344),
    "model-00014-of-00018.safetensors": ("4138ed94603065ba884bbcadedb04d7718bb40117e85e6f5c6fc5b9c05b7a85b", 3979553696),
    "model-00015-of-00018.safetensors": ("69224e27b9de4e7dbf6fc936c6eaae08447bda3b80a6c31a871ab451173afd22", 2108759344),
    "model-00016-of-00018.safetensors": ("73cb9a1089fb6155cb648609478d6633be8a5c7d9ca5a05bc8925ce8a553cefe", 3979564040),
    "model-00017-of-00018.safetensors": ("beb51f01056142ac4984bd800507b0dd0fd18de57f8e9ef6ea41d1a3598983a8", 2108759344),
    "model-00018-of-00018.safetensors": ("1d3479509e21494658f9b64d317f5ea8e55c4025d28c702d6c4d0b356ce8ea06", 3392197344),
}


# ----------------------------------------------------------------------------- the pool index and the plan

def pool_index(pool: str) -> dict[str, Any]:
    """{"prompt_sha256": sorted hashes of every pool row's prompt, "source_ids": sorted ids, ...}."""
    hashes, sids, rows = set(), set(), 0
    digest = hashlib.sha256()
    with open(pool, "rb") as fh:
        for raw in fh:
            digest.update(raw)
            if not raw.strip():
                continue
            r = json.loads(raw)
            rows += 1
            conv = r.get("conversations") or []
            ti = r.get("turn_index", len(conv) - 1)
            hashes.add(prompt_hash(conv[:ti]))
            sids.add(str(r.get("source_id")))
    return {"pool": Path(pool).name, "pool_sha256": digest.hexdigest(), "rows": rows,
            "hash_rule": "sha256(json.dumps([{role, content} of conversations[:turn_index]], ensure_ascii=False, "
                         "separators=(',', ':'), sort_keys=True))",
            "prompt_sha256": sorted(hashes), "source_ids": sorted(sids)}


def _open(path: str, mode: str = "rt"):
    return gzip.open(path, mode, encoding="utf-8") if str(path).endswith(".gz") else open(path, mode,
                                                                                         encoding="utf-8")


def request_messages(row: dict) -> list[dict[str, str]]:
    """The prompt of a new-prompt row: its conversation up to (not including) the trailing assistant turn."""
    conv = [{"role": m["role"], "content": m["content"]} for m in row.get("conversations") or []]
    if conv and conv[-1]["role"] == "assistant":
        conv = conv[:-1]
    return conv


def read_id_list(path: str) -> set[str]:
    """Ids from a plain list (one per line) or a TSV with a ``source_id`` column."""
    lines = [ln.rstrip("\n") for ln in open(path, encoding="utf-8") if ln.strip()]
    if lines and "\t" in lines[0] and "source_id" in lines[0].split("\t"):
        col = lines[0].split("\t").index("source_id")
        return {ln.split("\t")[col] for ln in lines[1:]}
    return {ln.strip() for ln in lines}


def plan(prompt_files: Sequence[str], index: dict, out_dir: str, shards: int,
         only_ids: set[str] | None = None) -> dict[str, Any]:
    """New prompt rows (``{"id", "conversations": [... user]}``) minus the pool (by prompt hash or by id), each given
    the generator's empty assistant placeholder, split round-robin (row i -> in-{i % shards}.jsonl). ``only_ids``:
    keep only rows with these ids and do not skip pool prompts (regenerating listed pool rows)."""
    have_h, have_id = (set(), set()) if only_ids is not None else (set(index["prompt_sha256"]),
                                                                     set(index["source_ids"]))
    out = Path(out_dir)
    if held := sorted(p.name for p in out.glob("*") if p.name == "plan.json" or p.name.startswith(("in-", "out-"))):
        raise SystemExit(f"REFUSING: {out} holds an earlier plan ({', '.join(held[:3])}). Give a new folder.")
    out.mkdir(parents=True, exist_ok=True)
    files = [open(out / f"in-{k}.jsonl", "w", encoding="utf-8") for k in range(shards)]
    counts = {"read": 0, "skipped_in_pool_by_hash": 0, "skipped_in_pool_by_id": 0, "skipped_duplicate": 0,
              "skipped_invalid": 0, "skipped_not_listed": 0, "written": 0}
    seen_h: set[str] = set()
    seen_id: set[str] = set()
    known, uncategorized = tuple(p for p, _, _ in EXTRA_PREFIXES), 0
    try:
        for pf in prompt_files:
            with _open(pf) as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    counts["read"] += 1
                    r = json.loads(line)
                    rid = str(r.get("id", ""))
                    if only_ids is not None and rid not in only_ids:
                        counts["skipped_not_listed"] += 1
                        continue
                    msgs = request_messages(r)
                    if not rid or not msgs or msgs[-1]["role"] != "user":
                        counts["skipped_invalid"] += 1
                        continue
                    h = prompt_hash(msgs)
                    if h in have_h:
                        counts["skipped_in_pool_by_hash"] += 1
                        continue
                    if rid in have_id:
                        counts["skipped_in_pool_by_id"] += 1
                        continue
                    if h in seen_h or rid in seen_id:
                        counts["skipped_duplicate"] += 1
                        continue
                    seen_h.add(h)
                    seen_id.add(rid)
                    row = {k: v for k, v in r.items() if k != "conversations"}
                    if r.get("category") not in OWN_CATEGORIES and not rid.startswith(known):
                        uncategorized += 1
                    row["conversations"] = msgs + [{"role": "assistant", "content": ""}]
                    files[counts["written"] % shards].write(json.dumps(row, ensure_ascii=False) + "\n")
                    counts["written"] += 1
    finally:
        for f in files:
            f.close()
    if uncategorized and only_ids is None:
        print(f"WARNING: {uncategorized} prompts have no 'category' of {', '.join(OWN_CATEGORIES)}. prepare_data refuses "
              f"them unless --nemotron-dir or --codealpaca names their category", file=sys.stderr)
    rec = {"prompt_files": [{"name": Path(p).name, "sha256": sha256_file(p)} for p in prompt_files],
           "pool": index["pool"], "pool_sha256": index["pool_sha256"], "counts": counts,
           "inputs": [{"file": f"in-{k}.jsonl", "sha256": sha256_file(out / f"in-{k}.jsonl")} for k in range(shards)],
           "assignment": "round-robin: kept row i -> in-{i % shards}.jsonl"}
    (out / "plan.json").write_text(json.dumps(rec, indent=1) + "\n")
    return rec


# ----------------------------------------------------------------------------- the generator (the pool's semantics)

def read_rows(path: Path) -> tuple[list[dict[str, Any]], str]:
    rows: list[dict[str, Any]] = []
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for raw in handle:
            digest.update(raw)
            line = raw.decode("utf-8").strip()
            if line:
                rows.append(json.loads(line))
    return rows, digest.hexdigest()


def iter_requests(rows: Sequence[dict[str, Any]]) -> Iterator[tuple[int, int, list[dict[str, str]]]]:
    """(row index, turn index, prefix messages) for every assistant turn (mode all-turns)."""
    for row_index, row in enumerate(rows):
        conv = row.get("conversations") or []
        for turn_index in [i for i, m in enumerate(conv) if m.get("role") == "assistant"]:
            history = [{"role": m["role"], "content": m["content"]} for m in conv[:turn_index]]
            if history:
                yield row_index, turn_index, history


def has_think_marker(text: str) -> bool:
    lowered = (text or "").lower()
    return "<think>" in lowered or "</think>" in lowered


def split_answer(text: str) -> tuple[str, str | None]:
    """Thinking off: the template closes the reasoning block inside the prompt, so the completion is the answer.
    Returns (``text.strip()``, rejection reason or None)."""
    content = (text or "").strip()
    if not content:
        return "", "empty answer (thinking disabled)"
    if has_think_marker(content):
        return content, "unexpected <think> marker with thinking disabled"
    return content, None


def make_row(source: dict[str, Any], turn_index: int, prefix: list[dict[str, str]], content: str,
             row_index: int) -> dict[str, Any]:
    """One output row, the pool's format."""
    assistant = dict(source["conversations"][turn_index])
    assistant.update({"content": content, "reasoning_content": ""})
    out = {k: v for k, v in source.items() if k != "conversations"}
    out["id"] = f"{source.get('id', row_index)}::turn{turn_index}"
    out["source_id"] = str(source.get("id", row_index))
    out["turn_index"] = turn_index
    out["conversations"] = [dict(m) for m in prefix] + [assistant]
    out["status"] = "success"
    return out


def write_manifest(path: Path, payload: dict[str, Any]) -> None:
    """Atomic: a temporary file unique to this call (threads and processes never share it), fsync, then replace."""
    import tempfile
    fd, staging = tempfile.mkstemp(dir=str(path.parent), prefix=path.name + ".new-")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(staging, path)
    except BaseException:
        if os.path.exists(staging):
            os.unlink(staging)
        raise


def check_model_dir(model: str, verify_weights: bool) -> dict[str, Any]:
    """The tokenizer files of the model directory must be the pinned revision's; with ``verify_weights`` every weight
    shard is hashed against the pool's (55 GB read)."""
    d = Path(model)
    got = {f: (sha256_file(d / f) if (d / f).is_file() else None) for f in TOKENIZER_SHA256}
    bad = sorted(f for f in TOKENIZER_SHA256 if got[f] != TOKENIZER_SHA256[f])
    if bad:
        raise SystemExit(f"{d}: tokenizer files {bad} are not {MODEL_ID} @ {REVISION}")
    rec: dict[str, Any] = {"tokenizer_sha256": got, "weights_verified": False}
    sizes = {f: (d / f).stat().st_size if (d / f).is_file() else None for f in WEIGHT_SHARDS}
    wrong = sorted(f for f, (_, n) in WEIGHT_SHARDS.items() if sizes[f] != n)
    if wrong:
        raise SystemExit(f"{d}: weight shards {wrong[:3]} missing or of another size than the pool's weights")
    if verify_weights:
        for f, (sha, _) in WEIGHT_SHARDS.items():
            if sha256_file(d / f) != sha:
                raise SystemExit(f"{d / f}: sha256 is not the pool's weights")
        rec["weights_verified"] = True
    return rec


def precheck(tokenizer, requests, max_model_len: int) -> tuple[list, int, int]:
    """(kept requests, prompts at or past max_model_len, template mismatches). Each prompt is rendered by the model's
    template exactly as the engine renders it and compared with the reference renderer of the template (the same
    string at the pool's revision)."""
    kept, over, mismatch = [], 0, 0
    for item in requests:
        msgs = item[2]
        try:
            text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except Exception as e:                       # jinja2's error does not say which prompt it is
            raise SystemExit(f"input line {item[0] + 1}, answer at turn {item[1] + 1}: the target's template refuses the "
                             f"messages before it: {e}") from e
        try:
            if qwen38_prompt_reference(msgs, enable_thinking=False) != text:
                mismatch += 1
        except ValueError:
            mismatch += 1
        if len(tokenizer.encode(text, add_special_tokens=False)) >= max_model_len:
            over += 1
        else:
            kept.append(item)
    return kept, over, mismatch


def generate(args: argparse.Namespace, engine=None) -> int:
    """The generation loop. ``engine`` (tests): an object with ``chat(list of messages) -> list of outputs`` (each
    ``.outputs[0].text / .finish_reason / .token_ids`` and ``.prompt_token_ids``), ``tokenizer`` and ``packages``;
    default the vLLM engine built from RECIPE."""
    out_path, in_path = Path(args.output), Path(args.input)
    if out_path.suffix != ".jsonl":
        raise SystemExit("--output must end in .jsonl")
    if out_path.exists() and not args.resume:
        raise SystemExit(f"refusing to overwrite {out_path}; --resume to continue it")
    manifest_path = out_path.with_name(out_path.name + ".manifest.json")
    rows, input_sha = read_rows(in_path)
    R = RECIPE
    allow_changed = bool(getattr(args, "template_changed", False))
    settings = {"model": str(args.model), "model_revision": REVISION, "model_commit": REVISION,
                "input_file": in_path.name, "input_bytes": in_path.stat().st_size, "input_rows": len(rows),
                "input_sha256": input_sha, **{k: R[k] for k in ("mode", "temperature", "top_p", "max_tokens",
                                                                 "enable_thinking", "max_model_len", "max_num_seqs",
                                                                 "gpu_memory_utilization", "tensor_parallel_size",
                                                                 "data_parallel_size", "seed", "chunk_size",
                                                                 "train_max_length")},
                "template_changed_rows": allow_changed}
    content = hashlib.sha256()                           # of every byte the ledger counts
    if args.resume and not manifest_path.exists() and out_path.exists():    # neither: stopped before the first chunk
        raise SystemExit(f"--resume: no ledger {manifest_path.name} next to {out_path}; it cannot be continued "
                         "(move the output away to start this shard again)")
    if args.resume and manifest_path.exists():           # checked before the engine is loaded (minutes on a GPU)
        st0 = json.loads(manifest_path.read_text())
        differs = [k for k, v in settings.items() if (st0.get("settings") or {}).get(k) != v]
        if differs:
            raise SystemExit(f"refusing to resume {out_path}: settings differ in {differs}")
        size0 = out_path.stat().st_size if out_path.exists() else 0
        if size0 < int(st0.get("bytes_written", 0)):
            raise SystemExit(f"{out_path} is shorter than the ledger's bytes_written")
        if size0:
            with out_path.open("rb") as fh:
                left = int(st0["bytes_written"])
                while left and (block := fh.read(min(left, 1 << 20))):
                    content.update(block)
                    left -= len(block)
        if st0.get("output_sha256") not in (None, content.hexdigest()):         # None: an older generator
            raise SystemExit(f"refusing to resume {out_path}: its content is not what its ledger describes")
        if (st0.get("status") == "complete" and st0.get("requests_done") == st0.get("requests_total")
                and size0 == st0.get("bytes_written")):
            n_req, n_out = int(st0["requests_total"]), int(st0.get("turns_regenerated", 0))
            print(f"already complete: {n_out} of {n_req} requests written; nothing to do", flush=True)
            return 0 if n_out >= 0.9 * n_req else 1
    if engine is None:
        model_rec = check_model_dir(args.model, args.verify_weights)
        engine = VllmEngine(args.model)
    else:
        model_rec = {"tokenizer_sha256": None, "weights_verified": False, "test_engine": True}
    requests = list(iter_requests(rows))
    if not requests:
        raise SystemExit("no assistant turns to generate")
    requests, over_context, mismatch = precheck(engine.tokenizer, requests, R["max_model_len"])
    if mismatch and not allow_changed:
        raise SystemExit(f"{mismatch} prompts render differently from the pool's template (reference renderer)")
    state: dict[str, Any] = {}
    if args.resume and manifest_path.exists():
        state = json.loads(manifest_path.read_text())
        differs = [k for k, v in settings.items() if (state.get("settings") or {}).get(k) != v]
        if differs:
            raise SystemExit(f"refusing to resume {out_path}: settings differ in {differs}")
        if int(state.get("requests_total", -1)) != len(requests):
            raise SystemExit("refusing to resume: the request list differs from the ledger's")
        done_bytes = int(state["bytes_written"])
        size = out_path.stat().st_size if out_path.exists() else 0        # none yet: stopped right after the ledger
        if size < done_bytes:
            raise SystemExit(f"{out_path} is shorter than the ledger's bytes_written")
        if size > done_bytes:
            with out_path.open("r+b") as fh:
                fh.truncate(done_bytes)
    done = int(state.get("requests_done", 0))
    written = int(state.get("rows_written", 0))
    regenerated = int(state.get("turns_regenerated", 0))
    truncated = int(state.get("turns_truncated", 0))
    over_window = state.get("turns_over_window", 0)
    rejected: dict[str, int] = dict(state.get("rejected") or {})
    if over_context:
        rejected[f"prompt >= max_model_len ({R['max_model_len']})"] = over_context
    base = {"output": out_path.name, "settings": settings, "requests_total": len(requests),
            "generation_packages": engine.packages, "pool_generation_packages": POOL_ENGINE,
            "pool_revision": POOL_REVISION, "model_check": model_rec,
            "template_reference_mismatch": mismatch}
    if not state:
        write_manifest(manifest_path, {**base, "status": "in-progress", "rows_written": 0, "bytes_written": 0,
                                       "output_sha256": content.hexdigest(), "requests_done": 0,
                                       "turns_regenerated": 0, "turns_truncated": 0,
                                       "turns_over_window": 0, "rejected": rejected})
    with out_path.open("ab") as handle:
        for start in range(done, len(requests), R["chunk_size"]):
            chunk = requests[start: start + R["chunk_size"]]
            outputs = engine.chat([m for _, _, m in chunk])
            for (row_index, turn_index, prefix), output in zip(chunk, outputs):
                completion = output.outputs[0]
                if completion.finish_reason == "length":
                    truncated += 1
                    continue
                out_ids = getattr(completion, "token_ids", None)
                if out_ids is None:
                    over_window = None
                elif over_window is not None:
                    prompt_ids = getattr(output, "prompt_token_ids", None) or ()
                    if len(prompt_ids) + len(out_ids) > R["train_max_length"]:
                        over_window += 1
                answer, error = split_answer(completion.text)
                if error is not None:
                    rejected[error] = rejected.get(error, 0) + 1
                    continue
                line = (json.dumps(make_row(rows[row_index], turn_index, prefix, answer, row_index),
                                   ensure_ascii=False) + "\n").encode("utf-8")
                handle.write(line)
                content.update(line)
                written += 1
                regenerated += 1
            handle.flush()
            os.fsync(handle.fileno())
            done = start + len(chunk)
            write_manifest(manifest_path, {**base, "status": "complete" if done >= len(requests) else "in-progress",
                                           "rows_written": written, "bytes_written": os.fstat(handle.fileno()).st_size,
                                           "output_sha256": content.hexdigest(),
                                           "requests_done": done, "turns_regenerated": regenerated,
                                           "turns_truncated": truncated, "turns_over_window": over_window,
                                           "rejected": rejected})
            print(f"chunk done: {done}/{len(requests)} turns, {written} rows", flush=True)
    if written == 0:
        print("ERROR: no rows written", file=sys.stderr)
        return 1
    return 0 if regenerated >= 0.9 * len(requests) else 1


def precheck_inputs(inputs: Sequence[str], model: str, allow_changed: bool = False, tokenizer=None) -> dict:
    """The generator's prompt check on the CPU, before any GPU is used: every request of every input rendered with
    the target's template (as the engine renders it) and compared with the pool's template (reference renderer),
    and its length against max_model_len. A mismatch refuses unless ``allow_changed`` (regenerated pool rows)."""
    if tokenizer is None:
        check_model_dir(model, False)
        import transformers
        tokenizer = transformers.AutoTokenizer.from_pretrained(model)
    out = {"model": str(model), "template_changed_rows": allow_changed, "inputs": [],
           "totals": {"requests": 0, "over_context": 0, "template_mismatch": 0}}
    for p in inputs:
        rows, sha = read_rows(Path(p))
        reqs = list(iter_requests(rows))
        kept, over, mismatch = precheck(tokenizer, reqs, RECIPE["max_model_len"])
        out["inputs"].append({"file": Path(p).name, "sha256": sha, "requests": len(reqs), "over_context": over,
                              "template_mismatch": mismatch})
        for k, v in (("requests", len(reqs)), ("over_context", over), ("template_mismatch", mismatch)):
            out["totals"][k] += v
    out["ok"] = allow_changed or out["totals"]["template_mismatch"] == 0
    return out


class VllmEngine:
    """vLLM offline with RECIPE (GPU; never constructed by the tests)."""

    def __init__(self, model: str) -> None:
        os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
        import tokenizers
        import torch
        import transformers
        import vllm
        from vllm import LLM, SamplingParams

        R = RECIPE
        self.llm = LLM(model=model, tensor_parallel_size=R["tensor_parallel_size"],
                       data_parallel_size=R["data_parallel_size"], gpu_memory_utilization=R["gpu_memory_utilization"],
                       max_model_len=R["max_model_len"], max_num_seqs=R["max_num_seqs"], trust_remote_code=True,
                       dtype=R["dtype"], seed=R["seed"], enable_prefix_caching=R["enable_prefix_caching"])
        self.params = SamplingParams(temperature=R["temperature"], top_p=R["top_p"], max_tokens=R["max_tokens"])
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(model)
        self.packages = {"vllm": vllm.__version__, "torch": torch.__version__,
                         "transformers": transformers.__version__, "tokenizers": tokenizers.__version__,
                         "env": {k: os.environ.get(k) for k in ("VLLM_ENABLE_V1_MULTIPROCESSING", "VLLM_BATCH_INVARIANT",
                                                                "VLLM_ATTENTION_BACKEND")}}
        if self.packages["vllm"] != POOL_ENGINE["vllm"]:
            print(f"NOTE: vLLM {self.packages['vllm']} (the pool used {POOL_ENGINE['vllm']}); recorded in the ledger",
                  file=sys.stderr)

    def chat(self, messages_list):
        return self.llm.chat(messages_list, self.params, chat_template_kwargs={"enable_thinking": False})


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("pool-index", help="hash every pool row's prompt (CPU)")
    a.add_argument("--pool", required=True)
    a.add_argument("--out", required=True, help="index file (.json.gz)")
    b = sub.add_parser("plan", help="new prompts minus the pool, split into generator inputs (CPU)")
    b.add_argument("--prompts", nargs="+", required=True)
    b.add_argument("--pool-index", default="", help="skip the prompts of this pool (default: no pool)")
    b.add_argument("--out-dir", required=True)
    b.add_argument("--shards", type=int, default=4)
    b.add_argument("--only-ids", default="", help="keep only these ids (a list or a TSV with source_id) and do not "
                                                  "skip pool prompts: regenerate listed pool rows")
    c = sub.add_parser("generate", help="one generation process (one GPU, TP1)")
    c.add_argument("--input", required=True)
    c.add_argument("--output", required=True)
    c.add_argument("--model", required=True, help=f"a local snapshot directory of {MODEL_ID} @ {REVISION}")
    c.add_argument("--resume", action="store_true")
    c.add_argument("--verify-weights", action="store_true", help="hash all 18 weight shards against the pool's")
    c.add_argument("--template-changed", action="store_true",
                   help="regeneration of pool rows whose prompt renders differently under the target's template "
                        "(--only-ids of plan): count reference-renderer mismatches instead of refusing")
    d = sub.add_parser("precheck", help="the prompt template / length check of `generate`, on the CPU")
    d.add_argument("--input", nargs="+", required=True)
    d.add_argument("--model", required=True, help="the target snapshot (only its tokenizer files are read)")
    d.add_argument("--out", required=True)
    d.add_argument("--template-changed", action="store_true", help="as for generate: mismatches are counted")
    args = ap.parse_args(argv)
    if args.cmd == "precheck":
        rec = precheck_inputs(args.input, args.model, args.template_changed)
        Path(args.out).write_text(json.dumps(rec, indent=1) + "\n")
        print(json.dumps(rec["totals"]))
        if not rec["ok"]:
            print(f"{rec['totals']['template_mismatch']} prompts render differently from the pool's template",
                  file=sys.stderr)
            return 2
        return 0
    if args.cmd == "pool-index":
        idx = pool_index(args.pool)
        with gzip.open(args.out, "wt", encoding="utf-8") as fh:
            json.dump(idx, fh)
        print(json.dumps({k: idx[k] for k in ("pool", "pool_sha256", "rows")}
                         | {"prompts": len(idx["prompt_sha256"])}))
        return 0
    if args.cmd == "plan":
        idx = {"pool": None, "pool_sha256": None, "prompt_sha256": [], "source_ids": []}
        if args.pool_index:
            with _open(args.pool_index) as fh:
                idx = json.load(fh)
        rec = plan(args.prompts, idx, args.out_dir, args.shards,
                   read_id_list(args.only_ids) if args.only_ids else None)
        print(json.dumps(rec["counts"]))
        return 0
    return generate(args)


if __name__ == "__main__":
    sys.exit(main())
