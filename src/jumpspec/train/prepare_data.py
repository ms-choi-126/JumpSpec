#!/usr/bin/env python3
"""Build JumpSpec's training rows for Qwen/Qwen3.8-27B from the target's own greedy outputs (CPU only).

    CUDA_VISIBLE_DEVICES= python -m jumpspec.train.prepare_data --out DATA/train_data \
        --snapshot TOKENIZER_SNAPSHOT_AT_37561816 \
        --pool POOL/pool.jsonl --pool-provenance POOL/pool.provenance.json \
        --extra-gen GEN/out-0.jsonl GEN/out-1.jsonl ... \
        --nemotron-dir NEMOTRON_V2/data --codealpaca codealpaca-20k_train.jsonl [--heldout-ids heldout_ref.txt]

With your own prompts, ``--out``, ``--snapshot`` and ``--extra-gen`` are enough: each row carries its ``category``.

The tokenizer is pinned to the target's revision. Rows that are too long are dropped, never cut.

Rules:

* a source row must be a generator "success" row: ``turn_index`` points at the last message, which is the
  assistant turn; ``id == "<source_id>::turn<turn_index>"``; non-empty content; no reasoning content; no think
  marker. Anything else is invalid (counted, never stored).
* prompt: ``apply_chat_template(conversations[:turn_index], tokenize=False, add_generation_prompt=True,
  enable_thinking=False)`` then ``encode(add_special_tokens=False)`` with the transformers tokenizer (the call
  the generation engine made). Response: ``tokenizer.json`` as shipped, special tokens split (a literal
  ``<|im_end|>`` in an answer is text), plus the ``<|im_end|>`` id.
* drops, in this order: prompt longer than 2048 tokens; a U+FFFD in the response; a response that does not
  round-trip through the encoder (not NFC); prompt + response + end-of-turn longer than ``--max-len`` (default
  4096). The last one DROPS the row and never cuts it: every stored row ends with ``<|im_end|>`` and
  ``truncated`` is false everywhere. Rows dropped for length (and only for length) are listed in
  ``over_max_len.tsv.gz``. Responses that reached the generation cap (16384 tokens) were never written by the
  generator (finish_reason "length"), so they are absent here as before.
* duplicate row ids: the first one is kept.
* ``--replace-pool-ids`` (a list of ids): pool rows of these source ids are
  dropped (``drop: replaced by regeneration``) whatever the extra files hold, so a regenerated row replaces its pool
  row and a pool row whose prompt rendering changed is never kept.
* ``--bind NAME=PATH`` records PATH's sha256 in the manifest (``bound_inputs``): the stage runner binds the split
  to the generation merge record and the regeneration list it was made from.
* split by ``source_id`` (whole conversations): ``--heldout-rows`` (2000) rows ordered by
  ``sha256(f"{seed}:{source_id}")``, filling per-category largest-remainder quotas; or exactly the source ids of
  ``--heldout-ids`` that survive here. Seed 20260923. Train rows (optionally a uniform sample of
  ``--train-rows``) and heldout rows are each permuted by ``np.random.default_rng(seed)``; the heldout order does not
  depend on ``--train-rows``.
* categories: Nemotron-Post-Training-Dataset-v2 uuid sets (chat, stem, math, code, first match in that order),
  then CodeAlpaca-20k ids; ids of ``--extra-gen`` rows by prefix (``EXTRA_PREFIXES``); then the row's own
  ``category`` field (chat, stem, math or code). A row joining no category
  makes the build refuse (unless ``--allow-category-mismatch``).

Tokenizer pin: the files of ``--snapshot`` must hash to Qwen/Qwen3.8-27B @ 37561816 (``TOKENIZER_SHA256``);
``--allow-other-revision`` overrides (recorded). The weights at 37561816 are those of 1d4bf0f2, the revision the
earlier pool was generated with (same LFS objects); only chat_template.jinja (adds ``{% generation %}`` tags that
render nothing), tokenizer_config.json and the README differ, and the rendered prompts are the same strings.
Every row's prompt is also rendered by :func:`qwen38_prompt_reference` (a hand-written renderer of the template
for thinking-off text conversations); a difference is counted (``template_reference_mismatch``).

OUTPUT (what the trainer's data loader reads)::

    <out>/train/shard-NNNNN.ids.npy      int32, the rows' ids concatenated (np.load(..., mmap_mode="r"))
    <out>/train/shard-NNNNN.meta.npz     offsets int64 [n+1], prompt_len int32 [n], category uint8 [n]
                                         (index into CATEGORIES), truncated bool [n] (always false here),
                                         row_id str [n], source_id str [n], src_file int16 [n] (index into
                                         manifest["sources"]), src_offset int64 [n] (byte offset of the source line)
    <out>/heldout/shard-NNNNN.*          the same
    <out>/manifest.json                  rules, counts, sources and their ledgers, tokenizer revision + file sha256,
                                         split statistics, output file hashes
    <out>/over_max_len.tsv.gz            rows dropped for length: source_id, row_id, category, subsource,
                                         prompt_len, response_len_incl_eot, total, src_file, src_offset
    <out>/audit_rows.json                flag -> [[src_file, src_offset, row_id], ...] (at most AUDIT_CAP per flag)

Row: ``ids = prompt_ids + response_ids + [<|im_end|>]``; ``prompt_len = len(prompt_ids)`` (the prompt ends with the
generation prompt ``<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n``, so ``ids[prompt_len]`` is the first
response token). JumpSpec's anchor contract: anchors ``s`` with ``prompt_len - 1 <= s`` and ``s + NS + 1 < len``
(NS = 15), slot m at ``s + 1 + m`` predicting ``ids[s + 2 + m]``; the loss never reads a prompt token.
"""

from __future__ import annotations

import os

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
import collections
import gzip
import hashlib
import json
import multiprocessing as mp
import shutil
import sys
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

# ----------------------------------------------------------------------------- constants

MODEL_ID = "Qwen/Qwen3.8-27B"
REVISION = "37561816e66b5b9153b1b64c10968c18c1e6f4a0"           # the target (tokenizer pin)
POOL_REVISION = "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"      # the earlier pool's generation revision
SAME_WEIGHTS = (REVISION, POOL_REVISION)                         # identical safetensors (same LFS sha256)
TOKENIZER_SHA256 = {                                             # files at REVISION
    "tokenizer.json": "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3",
    "tokenizer_config.json": "207c03c41a06a9c3b0cc527d8a56115159c1eac6b59a4ffae85b646e773d074e",
    "chat_template.jinja": "af16f654968d47d09a6c604e00370b12dbc21f76456f59c9e98b82e84d9f6375",
    "vocab.json": "ce99b4cb2983d118806ce0a8b777a35b093e2000a503ebde25853284c9dfa003",
    "merges.txt": "a9d356d7bdf1ef4949e3e748e95b8e10ad9d4e2e838eddc38a0a7b6b94d1db8d",
    "generation_config.json": "e70c136c1b78ddc1fb0905bac8e733a4dc448d4f852a5dd75143fffc70be550e",
}
POOL_TOKENIZER_SHA256 = dict(TOKENIZER_SHA256, **{                # the same files at POOL_REVISION
    "tokenizer_config.json": "b11349aafa7cdc6a320767cf7ceb29ed82f7eda5d65e8e0819e76f0ce947bf27",
    "chat_template.jinja": "c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041",
})
NEMOTRON_REVISION = "5c89e01dd720ae0f4058445ed49c5fb68a03c76e"

NS = 15                    # MASK slots per block (anchor contract)
MAX_LEN = 4096             # prompt + response + end-of-turn; longer rows are dropped
MAX_PROMPT = 2048          # rows whose prompt alone is longer are dropped
SEED = 20260923
HELDOUT_ROWS = 2000
CATEGORIES = ("chat", "stem", "math", "code", "codealpaca", "unknown")
OWN_CATEGORIES = CATEGORIES[:4]       # what a row's own ``category`` field may say
CATEGORY_CODE = {c: i for i, c in enumerate(CATEGORIES)}
# --extra-gen ids: (prefix, category, sub-source), first match wins
EXTRA_PREFIXES = (("extra-math-", "math", "extra-math"), ("extra-code-", "code", "extra-code"),
                  ("extra-chat-", "chat", "extra-chat"), ("extra-stem-", "stem", "extra-stem"))
OVER_COLUMNS = ["source_id", "row_id", "category", "subsource", "prompt_len", "response_len_incl_eot",
                "total", "src_file", "src_offset"]
# what every source ledger must say (the generation recipe of the pool; train_max_length only counts turns)
LEDGER_RECIPE = {"enable_thinking": False, "temperature": 0.0, "top_p": 1.0, "mode": "all-turns",
                 "max_tokens": 16384, "max_model_len": 40960, "seed": 42}
LEDGER_WINDOWS = (3072, 4096)
IM_END = "<|im_end|>"
SPECIAL_LITERALS = ("<|im_end|>", "<|im_start|>", "<|endoftext|>")
HIST_EDGES = [0, 64, 128, 256, 512, 768, 1024, 1536, 2048, 2560, 3072, 4096, 8192, 16384, 1 << 20]
CHUNK_BYTES = 16 << 20
AUDIT_CAP = 5000


def sha256_file(path, limit: int | None = None) -> str:
    h = hashlib.sha256()
    left = limit
    with open(path, "rb") as fh:
        while True:
            n = 1 << 24 if left is None else min(1 << 24, left)
            if n == 0:
                break
            b = fh.read(n)
            if not b:
                break
            h.update(b)
            if left is not None:
                left -= len(b)
    return h.hexdigest()


def sha256_range(path, start: int, end: int) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        fh.seek(start)
        left = end - start
        while left > 0:
            b = fh.read(min(1 << 24, left))
            if not b:
                break
            h.update(b)
            left -= len(b)
    return h.hexdigest()


def npz_content_sha256(path) -> str:
    """sha256 over an .npz's arrays (np.savez writes zip timestamps, so the file hash differs between builds)."""
    h = hashlib.sha256()
    with np.load(path) as z:
        for name in sorted(z.files):
            a = np.ascontiguousarray(z[name])
            h.update(f"{name}|{a.dtype.str}|{a.shape}|".encode())
            h.update(a.tobytes())
    return h.hexdigest()


def hist(values, edges=HIST_EDGES) -> dict[str, int]:
    c, _ = np.histogram(np.asarray(values), bins=edges)
    return {f"[{a},{b})": int(n) for a, b, n in zip(edges[:-1], edges[1:], c) if n}


def prompt_messages(row: dict) -> list[dict[str, str]]:
    """The messages a generator row was conditioned on: ``conversations[:turn_index]`` as {role, content}."""
    conv = row.get("conversations") or []
    ti = row.get("turn_index", len(conv) - 1)
    return [{"role": m["role"], "content": m["content"]} for m in conv[:ti]]


def prompt_hash(messages: Sequence[dict[str, str]]) -> str:
    """A stable hash of a prompt: sha256 of its {role, content} list as compact JSON (UTF-8, keys sorted)."""
    canon = [{"role": m["role"], "content": m["content"]} for m in messages]
    return hashlib.sha256(json.dumps(canon, ensure_ascii=False, separators=(",", ":"),
                                     sort_keys=True).encode("utf-8")).hexdigest()


# ----------------------------------------------------------------------------- the Qwen3.8 template (thinking off)

Q38_REASONING = {
    "xhigh": ("Reasoning effort is set to xhigh. Please think carefully through the task, validate key "
              "assumptions, consider plausible alternatives, and prioritize correctness, consistency, and "
              "clarity in the final answer."),
    "medium": "",
    "low": ("Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the "
            "conclusion without unnecessary elaboration."),
}


def qwen38_prompt_reference(messages: Sequence[dict[str, Any]], *, enable_thinking: bool | None = False,
                            add_generation_prompt: bool = True, reasoning_effort: str | None = None,
                            preserve_thinking: bool | None = None) -> str:
    """Hand-written rendering of Qwen3.8-27B's chat template (the same text at 1d4bf0f2 and 37561816: the newer
    file only adds ``{% generation %}`` tags) for plain-text conversations, without jinja or transformers.

    ``None`` for enable_thinking / reasoning_effort / preserve_thinking means "not passed". Covers string contents,
    the roles system / user / assistant and an assistant ``reasoning_content`` string. Refused (ValueError): tools,
    tool calls, the tool role, image or video parts."""
    if not messages:
        raise ValueError("No messages provided.")
    ri = ""
    if enable_thinking is None or enable_thinking is True:
        effort = "xhigh" if reasoning_effort is None else reasoning_effort
        if effort not in ("xhigh", "medium", "low"):
            raise ValueError(f"Unexpected reasoning effort {reasoning_effort}.")
        ri = Q38_REASONING[effort]
    out = []
    if messages[0]["role"] == "system":
        c = messages[0]["content"]
        if not isinstance(c, str):
            raise ValueError("reference covers string contents only")
        c = c.strip()
        if c:
            out.append("<|im_start|>system\n" + (ri + "\n\n" if ri else "") + c + "<|im_end|>\n")
        elif ri:
            out.append("<|im_start|>system\n" + ri + "<|im_end|>\n")
    elif ri:
        out.append("<|im_start|>system\n" + ri + "<|im_end|>\n")
    last_query = None
    for i in range(len(messages) - 1, -1, -1):
        if messages[i]["role"] == "user":
            c = messages[i]["content"]
            if not isinstance(c, str):
                raise ValueError("reference covers string contents only")
            c = c.strip()
            if not (c.startswith("<tool_response>") and c.endswith("</tool_response>")):
                last_query = i
                break
    if last_query is None:
        raise ValueError("No user query found in messages.")
    for i, m in enumerate(messages):
        role, c = m["role"], m["content"]
        if not isinstance(c, str):
            raise ValueError("reference covers string contents only")
        if m.get("tool_calls"):
            raise ValueError("tool calls are not covered by the reference")
        c = c.strip()
        if role == "system":
            if i != 0:
                raise ValueError("System message must be at the beginning.")
        elif role == "user":
            out.append("<|im_start|>user\n" + c + "<|im_end|>\n")
        elif role == "assistant":
            rc = m.get("reasoning_content")
            rc = rc.strip() if isinstance(rc, str) else ""
            if preserve_thinking is None or preserve_thinking is True or i > last_query:
                out.append("<|im_start|>assistant\n<think>\n" + rc + "\n</think>\n\n" + c)
            else:
                out.append("<|im_start|>assistant\n" + c)
            out.append("<|im_end|>\n")
        else:
            raise ValueError(f"role {role!r} is not covered by the reference")
    if add_generation_prompt:
        out.append("<|im_start|>assistant\n")
        out.append("<think>\n\n</think>\n\n" if enable_thinking is False else "<think>\n")
    return "".join(out)


# ----------------------------------------------------------------------------- tokenizers

class Tokenizers:
    """The two encoders of the rules above, from a snapshot directory (tokenizer files only).

    ``render(messages)`` -> prompt string; ``encode_prompt(str)`` (transformers, the engine's prompt encoder);
    ``encode_response(str)`` / ``decode_response(ids)`` (tokenizer.json as shipped, special tokens split);
    ``im_end_id``; ``audit(...)`` -> extra flags (counted only, never a drop)."""

    def __init__(self, snapshot) -> None:
        import tokenizers
        import transformers
        from transformers import AutoTokenizer

        snap = Path(snapshot)
        self.tok = AutoTokenizer.from_pretrained(str(snap))
        self.raw = tokenizers.Tokenizer.from_file(str(snap / "tokenizer.json"))
        self.raw_split = tokenizers.Tokenizer.from_file(str(snap / "tokenizer.json"))
        self.raw_split.encode_special_tokens = True
        self.im_end_id = self.tok.convert_tokens_to_ids(IM_END)
        assert self.im_end_id == self.raw.token_to_id(IM_END) == 248046, self.im_end_id
        assert self.raw_split.encode("<tool_call>", add_special_tokens=False).ids == [248058]
        assert len(self.raw_split.encode(IM_END, add_special_tokens=False).ids) > 1
        self.versions = {"transformers": transformers.__version__, "tokenizers": tokenizers.__version__,
                         "tokenizer_class": type(self.tok).__name__}

    def render(self, messages) -> str:
        out = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                           enable_thinking=False)
        assert isinstance(out, str)
        return out

    def render_full(self, messages, content: str) -> str:
        return self.tok.apply_chat_template(messages + [{"role": "assistant", "content": content}], tokenize=False,
                                            add_generation_prompt=False, enable_thinking=False)

    def encode_prompt(self, text: str) -> list[int]:
        return self.tok.encode(text, add_special_tokens=False)

    def encode_response(self, text: str) -> list[int]:
        return self.raw_split.encode(text, add_special_tokens=False).ids

    def decode_response(self, ids) -> str:
        return self.raw_split.decode(ids, skip_special_tokens=False)

    def audit(self, messages, prompt_str: str, prompt_ids, content: str, resp) -> list[str]:
        flags = []
        raw_prompt = self.raw.encode(prompt_str, add_special_tokens=False).ids
        if raw_prompt != prompt_ids:
            flags.append("prompt_pretokenizer_regex_differs")
        if self.raw.encode(content, add_special_tokens=False).ids != resp:
            flags.append("response_special_literal_split")
        if self.render_full(messages, content) != prompt_str + content + IM_END + "\n":
            flags.append("end_of_turn_render_mismatch")
        if self.raw.encode(prompt_str + content, add_special_tokens=False).ids != (
                raw_prompt + self.raw.encode(content, add_special_tokens=False).ids):
            flags.append("joint_encoding_differs_at_boundary")
        return flags


def check_snapshot(snapshot, allow_other: bool = False) -> dict[str, Any]:
    """The tokenizer files of ``snapshot`` against the pin. Returns {"sha256": ..., "revision": ..., "pinned": bool};
    raises SystemExit on a difference unless ``allow_other``."""
    snap = Path(snapshot)
    got = {f: (sha256_file(snap / f) if (snap / f).is_file() else None) for f in TOKENIZER_SHA256}
    if got == TOKENIZER_SHA256:
        return {"sha256": got, "revision": REVISION, "pinned": True}
    rev = POOL_REVISION if got == POOL_TOKENIZER_SHA256 else "unknown"
    bad = sorted(f for f in TOKENIZER_SHA256 if got[f] != TOKENIZER_SHA256[f])
    if not allow_other:
        raise SystemExit(f"{snap}: tokenizer files {bad} differ from {MODEL_ID} @ {REVISION} (looks like {rev}); "
                         "pass --allow-other-revision to override (recorded in the manifest)")
    return {"sha256": got, "revision": rev, "pinned": False, "differs": bad}


# ----------------------------------------------------------------------------- sources

@dataclass
class Source:
    """A byte range of a generator output file (one generation shard) and its ledger."""

    path: str
    name: str
    start: int
    end: int
    ledger: dict = field(default_factory=dict)
    extra: bool = False

    @property
    def window(self) -> int:
        return int((self.ledger.get("settings") or {}).get("train_max_length") or MAX_LEN)

    def record(self) -> dict[str, Any]:
        led, st = self.ledger, self.ledger.get("settings") or {}
        return {"path": self.path, "shard": self.name, "start": self.start, "end": self.end,
                "bytes": self.end - self.start, "extra": self.extra,
                "ledger_rows_written": led.get("rows_written"), "ledger_status": led.get("status"),
                "ledger_requests_done": led.get("requests_done"),
                "ledger_turns_over_window": led.get("turns_over_window"),
                "ledger_turns_truncated": led.get("turns_truncated"), "ledger_rejected": led.get("rejected") or {},
                "settings": {k: st.get(k) for k in ("model", "model_commit", "enable_thinking", "temperature", "top_p",
                                                    "max_tokens", "mode", "train_max_length", "max_model_len", "seed",
                                                    "input_sha256")},
                "generation_packages": led.get("generation_packages")}


def check_ledger(name: str, led: dict, snapshot_sha: dict | None = None) -> list[str]:
    """The recipe checks of one generator ledger (status complete; LEDGER_RECIPE; window 3072 or 4096; a model
    commit with the target's weights, or a local directory whose tokenizer files are the pinned ones)."""
    fail = []
    st = led.get("settings") or {}
    if led.get("status") != "complete":
        fail.append(f"{name}: ledger status {led.get('status')!r}")
    for key, want in LEDGER_RECIPE.items():
        if st.get(key) != want:
            fail.append(f"{name}: settings.{key}={st.get(key)!r}, expected {want!r}")
    if st.get("train_max_length") not in LEDGER_WINDOWS:
        fail.append(f"{name}: settings.train_max_length={st.get('train_max_length')!r} not in {LEDGER_WINDOWS}")
    if not isinstance(led.get("turns_over_window"), int) or not isinstance(led.get("turns_truncated"), int):
        fail.append(f"{name}: ledger turns_over_window / turns_truncated not counted")
    if st.get("model_commit") not in SAME_WEIGHTS:
        mdir = Path(str(st.get("model")))
        files = ("tokenizer.json", "vocab.json", "merges.txt")
        got = {f: sha256_file(mdir / f) if (mdir / f).is_file() else None for f in files}
        if got != {f: TOKENIZER_SHA256[f] for f in files}:
            fail.append(f"{name}: model_commit {st.get('model_commit')!r} is not {SAME_WEIGHTS} and its model "
                        "directory's tokenizer files are not the pinned ones")
    return fail


def pool_sources(pool: str, provenance: str, check_sha: bool = True) -> tuple[list[Source], list[str]]:
    """The merged earlier pool as one source per generation shard (the shard's byte range of the merged file, from
    its ledger's bytes_written in shard order), with every ledger checked."""
    prov = json.loads(Path(provenance).read_text())
    fail = []
    size = Path(pool).stat().st_size
    entry = (prov.get("files") or {}).get(Path(pool).name) or {}
    if entry.get("bytes") != size:
        fail.append(f"{pool}: {size} bytes, provenance says {entry.get('bytes')}")
    if prov.get("incomplete") or prov.get("dry_run"):
        fail.append("provenance says incomplete or dry_run")
    gs = prov.get("generation_settings") or {}
    sources, start = [], 0
    with open(pool, "rb") as fh:
        for led in prov.get("per_shard") or []:
            end = start + int(led["bytes_written"])
            if start > 0:
                fh.seek(start - 1)
                if fh.read(1) != b"\n":
                    fail.append(f"shard {led['shard']}: byte {start} is not a line start")
            ledger = {"status": led.get("status"), "rows_written": led.get("rows_written"),
                      "requests_done": led.get("requests_done"), "turns_over_window": led.get("turns_over_window"),
                      "turns_truncated": led.get("turns_truncated"), "rejected": led.get("rejected"),
                      "settings": dict(gs, input_sha256=led.get("input_sha256")),
                      "generation_packages": ((prov.get("generation_context") or {}).get("generation_packages"))}
            fail += check_ledger(f"pool shard {led['shard']}", ledger)
            sources.append(Source(str(pool), f"pool-{led['shard']}", start, end, ledger))
            start = end
    if start != size:
        fail.append(f"ledger bytes sum {start} != file size {size}")
    if check_sha and not fail:
        got = sha256_file(pool)
        if got != entry.get("sha256"):
            fail.append(f"{pool}: sha256 {got} != provenance {entry.get('sha256')}")
    return sources, fail


def extra_sources(paths: Sequence[str]) -> tuple[list[Source], list[str]]:
    """New generator outputs (``<file>.manifest.json`` ledgers): complete, the file size equals bytes_written."""
    out, fail = [], []
    names = [Path(p).name for p in paths]
    if len(set(names)) != len(names):
        fail.append(f"--extra-gen file names must be unique: {names}")
    for p in paths:
        path, led_path = Path(p), Path(str(p) + ".manifest.json")
        if not path.is_file() or not led_path.is_file():
            fail.append(f"{p}: file or its .manifest.json ledger missing")
            continue
        led = json.loads(led_path.read_text())
        size = path.stat().st_size
        if size != led.get("bytes_written"):
            fail.append(f"{path.name}: {size} bytes != ledger bytes_written {led.get('bytes_written')}")
        elif led.get("output_sha256") not in (None, sha256_file(path)):         # None: an older generator
            fail.append(f"{path.name}: its content is not what its ledger describes")
        fail += check_ledger(path.name, led)
        name = path.name[:-len(".jsonl")] if path.name.endswith(".jsonl") else path.name
        out.append(Source(str(path), name, 0, size, led, extra=True))
    return out, fail + check_plans(paths, out)


def check_plans(paths: Sequence[str], sources: Sequence[Source]) -> list[str]:
    """Outputs next to a ``plan.json`` (gen_corpus plan): one for each of its inputs, made from that very input."""
    fail = []
    for folder in sorted({Path(p).resolve().parent for p in paths}):
        if not (folder / "plan.json").is_file():
            continue
        want = {i["sha256"]: i["file"] for i in json.loads((folder / "plan.json").read_text())["inputs"]
                if i["sha256"] != hashlib.sha256().hexdigest()}                 # more shards than prompts: an empty input
        for s in sources:
            if Path(s.path).resolve().parent == folder:
                if want.pop((s.ledger.get("settings") or {}).get("input_sha256"), None) is None:
                    fail.append(f"{s.name}: not made from an input of {folder / 'plan.json'}, or a second output of one")
        fail += [f"{folder}: no output of {name} is given" for name in want.values()]
    return fail


def chunk_ranges(sources: Sequence[Source], limit_bytes: int | None = None) -> list[tuple]:
    """(source index, path, start, end) ranges of about CHUNK_BYTES, each starting at a line start."""
    out = []
    for fi, s in enumerate(sources):
        end_all = s.end
        with open(s.path, "rb") as fh:
            if limit_bytes is not None and s.start + limit_bytes < end_all:
                fh.seek(s.start + limit_bytes)
                fh.readline()
                end_all = min(fh.tell(), end_all)
            start = s.start
            while start < end_all:
                cut = min(start + CHUNK_BYTES, end_all)
                if cut < end_all:
                    fh.seek(cut)
                    fh.readline()
                    cut = min(fh.tell(), end_all)
                out.append((fi, s.path, start, cut))
                start = cut
    return out


# ----------------------------------------------------------------------------- categories

def category_of(sid: str, cat_of: dict[str, str], prefixes=EXTRA_PREFIXES, own: str | None = None) -> str:
    cat = cat_of.get(sid)
    if cat is not None:
        return cat
    for prefix, pcat, _ in prefixes:
        if sid.startswith(prefix):
            return pcat
    return own if own in OWN_CATEGORIES else "unknown"


def subsource_of(sid: str, cat: str, cat_of: dict[str, str], prefixes=EXTRA_PREFIXES) -> str:
    for prefix, _, sub in prefixes:
        if sid.startswith(prefix):
            return sub
    if sid not in cat_of:
        return "own"
    return "codealpaca" if cat == "codealpaca" else f"nemotron-v2/{cat}"


def load_categories(nemotron: str, codealpaca: str) -> tuple[dict[str, str], dict[str, Any]]:
    """uuid -> Nemotron-v2 split (first match in chat, stem, math, code order), then CodeAlpaca-20k ids.
    An empty argument skips that source."""
    cat: dict[str, str] = {}
    info: dict[str, Any] = {"nemotron_revision_expected": NEMOTRON_REVISION, "uuids_per_split": {},
                            "uuids_in_two_splits": 0}
    if nemotron:
        import pyarrow.parquet as pq
    for split in ("chat", "stem", "math", "code") if nemotron else ():
        s = set()
        for f in sorted(Path(nemotron).glob(f"{split}-*.parquet")):
            names = pq.read_schema(f).names
            col = "uuid" if "uuid" in names else "id"
            s.update(pq.read_table(f, columns=[col]).column(0).to_pylist())
        if not s:
            raise SystemExit(f"no parquet for split {split} under {nemotron}")
        info["uuids_per_split"][split] = len(s)
        for u in s:
            if u in cat:
                info["uuids_in_two_splits"] += 1
            else:
                cat[u] = split
    if not codealpaca:
        return cat, info
    ca = set()
    with open(codealpaca, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                ca.add(str(json.loads(line)["id"]))
    info["codealpaca_sha256"] = sha256_file(codealpaca)
    info["codealpaca_ids"] = len(ca)
    for u in ca:
        cat.setdefault(u, "codealpaca")
    return cat, info


# ----------------------------------------------------------------------------- one chunk (worker)

_W: dict[str, Any] = {}     # set before the fork: tok, cat_of, max_len, max_prompt, windows


def process_chunk(task: tuple) -> dict[str, Any]:
    fi, path, start, end = task
    tok, cat_of = _W["tok"], _W["cat_of"]
    max_len, max_prompt, window = _W["max_len"], _W["max_prompt"], _W["windows"][fi]
    with open(path, "rb") as fh:
        fh.seek(start)
        blob = fh.read(end - start)
    c: collections.Counter = collections.Counter()
    ex: dict[str, list] = collections.defaultdict(list)

    def flag(name: str, off: int, rid: Any) -> None:
        c[name] += 1
        if len(ex[name]) < AUDIT_CAP:
            ex[name].append([fi, off, str(rid)])

    rows, over, lens = [], [], []
    over_incl = over_excl = 0
    pos = start
    for line in blob.split(b"\n"):
        off = pos
        pos += len(line) + 1
        if not line.strip():
            continue
        c["rows_read"] += 1
        r = json.loads(line)
        cat = category_of(str(r.get("source_id")), cat_of, own=r.get("category"))
        c["cat_all:" + cat] += 1
        rid = r.get("id")
        conv = r.get("conversations") or []
        ti = r.get("turn_index")
        reason = None
        if r.get("status") != "success":
            reason = f"status={r.get('status')!r}"
        elif not isinstance(ti, int) or ti < 1 or ti != len(conv) - 1:
            reason = "turn_index does not point at the last message"
        elif conv[-1].get("role") != "assistant":
            reason = "last message is not the assistant turn"
        elif rid != f"{r.get('source_id')}::turn{ti}":
            reason = "id is not <source_id>::turn<turn_index>"
        elif not isinstance(conv[-1].get("content"), str) or not conv[-1]["content"]:
            reason = "empty assistant content"
        elif conv[-1].get("reasoning_content") not in ("", None):
            reason = "reasoning_content present (thinking was on?)"
        elif "<think>" in conv[-1]["content"].lower() or "</think>" in conv[-1]["content"].lower():
            reason = "think marker in content"
        if reason is not None:
            flag("invalid: " + reason, off, rid)
            continue
        content = conv[-1]["content"]
        messages = [{"role": m["role"], "content": m["content"]} for m in conv[:ti]]
        prompt_str = tok.render(messages)
        try:
            if qwen38_prompt_reference(messages, enable_thinking=False) != prompt_str:
                flag("template_reference_mismatch", off, rid)
        except ValueError:
            flag("template_reference_not_applicable", off, rid)
        prompt_ids = tok.encode_prompt(prompt_str)
        if any(t in m["content"] for m in messages for t in SPECIAL_LITERALS):
            flag("prompt_contains_special_literal", off, rid)
        if any(unicodedata.normalize("NFC", m["content"]) != m["content"] for m in messages):
            flag("prompt_not_nfc", off, rid)
        resp = tok.encode_response(content)
        back = tok.decode_response(resp)
        if back != content:
            flag("response_text_roundtrip_fail", off, rid)
        if unicodedata.normalize("NFC", content) != content:
            flag("response_not_nfc", off, rid)
        for f in tok.audit(messages, prompt_str, prompt_ids, content, resp):
            flag(f, off, rid)
        P, R = len(prompt_ids), len(resp) + 1
        lens.append((P, R))
        c["cat_valid:" + cat] += 1
        over_incl += (P + R > window)
        over_excl += (P + R - 1 > window)
        if P > max_prompt:
            flag("drop: prompt > %d" % max_prompt, off, rid)
            c["cat_drop:" + cat] += 1
            continue
        if "\ufffd" in content:
            flag("drop: response contains U+FFFD", off, rid)
            c["cat_drop:" + cat] += 1
            continue
        if back != content:
            flag("drop: response text does not round-trip (not NFC)", off, rid)
            c["cat_drop:" + cat] += 1
            continue
        full_ids = list(prompt_ids) + list(resp) + [tok.im_end_id]
        if len(full_ids) > max_len:
            flag("drop: total > %d (dropped, not cut)" % max_len, off, rid)
            c["cat_drop:" + cat] += 1
            over.append((off, rid, r["source_id"], cat, P, R))
            continue
        rows.append((off, rid, r["source_id"], P, np.asarray(full_ids, dtype=np.int32), cat))
    return {"fi": fi, "counts": c, "examples": dict(ex), "rows": rows, "over": over,
            "lens": np.asarray(lens, dtype=np.int32).reshape(-1, 2), "over_incl": over_incl, "over_excl": over_excl}


# ----------------------------------------------------------------------------- split and write

def choose_heldout(source_ids: np.ndarray, cats: np.ndarray, n_heldout: int, seed: int
                   ) -> tuple[set[str], dict[str, int]]:
    """Whole conversations ordered by sha256(seed:source_id), filling per-category largest-remainder quotas. A
    conversation that would overshoot its category's quota is skipped."""
    by_sid: dict[str, list[int]] = collections.defaultdict(list)
    for i, s in enumerate(source_ids):
        by_sid[s].append(i)
    counts = collections.Counter(cats.tolist())
    total = sum(counts.values())
    if total == 0 or n_heldout <= 0:
        return set(), {}
    raw = {k: n_heldout * v / total for k, v in counts.items()}
    quota = {k: int(v) for k, v in raw.items()}
    for k in sorted(raw, key=lambda k: -(raw[k] - quota[k]))[: n_heldout - sum(quota.values())]:
        quota[k] += 1
    order = sorted(by_sid, key=lambda s: hashlib.sha256(f"{seed}:{s}".encode()).hexdigest())
    left = dict(quota)
    chosen: set[str] = set()
    for s in order:
        idx = by_sid[s]
        k = cats[idx[0]]
        if left.get(k, 0) >= len(idx):
            chosen.add(s)
            left[k] -= len(idx)
            if not any(left.values()):
                break
    return chosen, quota


def write_shard(prefix: str, rows: Sequence[dict], max_len: int) -> dict[str, Any]:
    """``prefix.ids.npy`` + ``prefix.meta.npz`` (the format in the module docstring)."""
    lengths = np.fromiter((len(r["ids"]) for r in rows), dtype=np.int64, count=len(rows))
    offsets = np.zeros(len(rows) + 1, dtype=np.int64)
    np.cumsum(lengths, out=offsets[1:])
    flat = np.empty(int(offsets[-1]), dtype=np.int32)
    for r, a, b in zip(rows, offsets[:-1], offsets[1:]):
        flat[a:b] = r["ids"]
    for r in rows:
        if not (0 < r["prompt_len"] < len(r["ids"]) <= max_len):
            raise ValueError(f"{r['row_id']}: prompt_len {r['prompt_len']}, len {len(r['ids'])}")
    tmp_ids, tmp_meta = prefix + ".ids.npy.partial", prefix + ".meta.npz.partial"
    with open(tmp_ids, "wb") as fh:
        np.save(fh, flat)
    with open(tmp_meta, "wb") as fh:
        np.savez(fh, offsets=offsets,
                 prompt_len=np.array([r["prompt_len"] for r in rows], dtype=np.int32),
                 category=np.array([CATEGORY_CODE[r["category"]] for r in rows], dtype=np.uint8),
                 truncated=np.zeros(len(rows), dtype=bool),
                 row_id=np.array([r["row_id"] for r in rows], dtype=str),
                 source_id=np.array([r["source_id"] for r in rows], dtype=str),
                 src_file=np.array([r["src_file"] for r in rows], dtype=np.int16),
                 src_offset=np.array([r["src_offset"] for r in rows], dtype=np.int64))
    os.replace(tmp_ids, prefix + ".ids.npy")
    os.replace(tmp_meta, prefix + ".meta.npz")
    return {"ids": os.path.basename(prefix) + ".ids.npy", "meta": os.path.basename(prefix) + ".meta.npz",
            "rows": len(rows), "tokens": int(offsets[-1])}


def n_anchors(prompt_len: int, length: int, ns: int = NS) -> int:
    return max(0, (length - ns - 2) - (prompt_len - 1) + 1)


def output_files(out: Path) -> dict[str, dict[str, Any]]:
    res = {}
    for p in sorted(out.rglob("*")):
        if not p.is_file() or p.name == "manifest.json":
            continue
        rec = {"bytes": p.stat().st_size, "sha256": sha256_file(p)}
        if p.name.endswith(".meta.npz"):
            rec["content_sha256"] = npz_content_sha256(p)
        res[str(p.relative_to(out))] = rec
    return res


@dataclass
class BuildConfig:
    out: str
    sources: list
    cat_of: dict
    max_len: int = MAX_LEN
    max_prompt: int = MAX_PROMPT
    heldout_rows: int = HELDOUT_ROWS
    heldout_ids: set | None = None
    seed: int = SEED
    train_rows: int = 0
    shard_rows: int = 50_000
    workers: int = 1
    limit_bytes: int | None = None
    allow_category_mismatch: bool = False
    extra_manifest: dict = field(default_factory=dict)
    replace_pool_ids: set | None = None


def build(cfg: BuildConfig, tok) -> dict[str, Any]:
    """Run the rules over ``cfg.sources`` with the encoders ``tok`` and write the split (see the module docstring).
    Returns the manifest; raises SystemExit on a refusal."""
    if cfg.max_len <= cfg.max_prompt:
        raise SystemExit(f"--max-len {cfg.max_len} must exceed max_prompt {cfg.max_prompt}")
    t0 = time.time()
    out = Path(cfg.out)
    if out.exists():
        raise SystemExit(f"REFUSING: {out} exists. Give a new folder.")
    _W.update(tok=tok, cat_of=cfg.cat_of, max_len=cfg.max_len, max_prompt=cfg.max_prompt,
              windows=[s.window for s in cfg.sources])
    tasks = chunk_ranges(cfg.sources, cfg.limit_bytes)
    if cfg.workers > 1:
        with mp.get_context("fork").Pool(cfg.workers) as pool:
            results = list(pool.imap_unordered(process_chunk, tasks))
    else:
        results = [process_chunk(t) for t in tasks]
    counts: collections.Counter = collections.Counter()
    flagged: dict[str, list] = collections.defaultdict(list)
    per_file: dict[int, collections.Counter] = collections.defaultdict(collections.Counter)
    rows, over, lens = [], [], []
    for res in results:
        counts.update(res["counts"])
        for k, v in res["examples"].items():
            flagged[k].extend(v[: max(0, AUDIT_CAP - len(flagged[k]))])
        pf = per_file[res["fi"]]
        pf["rows_read"] += res["counts"]["rows_read"]
        pf["over_incl"] += res["over_incl"]
        pf["over_excl"] += res["over_excl"]
        rows.extend((res["fi"],) + r for r in res["rows"])
        over.extend((res["fi"],) + r for r in res["over"])
        lens.append(res["lens"])
    rows.sort(key=lambda r: (r[0], r[1]))
    over.sort(key=lambda r: (r[0], r[1]))
    for k in flagged:
        flagged[k].sort()
    lens = np.concatenate(lens) if lens else np.zeros((0, 2), np.int32)
    for fi, s in enumerate(cfg.sources):
        want = s.ledger.get("rows_written")
        if cfg.limit_bytes is None and want is not None and per_file[fi]["rows_read"] != want:
            raise SystemExit(f"{s.name}: read {per_file[fi]['rows_read']} rows, ledger says {want}")
    seen: set[str] = set()
    dedup = []
    replace = cfg.replace_pool_ids or set()
    for r in rows:
        if replace and not cfg.sources[r[0]].extra and r[3] in replace:
            counts["drop: replaced by regeneration"] += 1
            continue
        if r[2] in seen:
            counts["drop: duplicate id"] += 1
            continue
        seen.add(r[2])
        dedup.append(r)
    rows = dedup
    row_cat = np.array([r[6] for r in rows], dtype=object)
    cat_all = {k[8:]: v for k, v in counts.items() if k.startswith("cat_all:")}
    if cat_all.get("unknown", 0) and not cfg.allow_category_mismatch:
        raise SystemExit(f"REFUSING: {cat_all['unknown']} source rows join no category: give each prompt row a 'category' "
                         f"of {', '.join(OWN_CATEGORIES)}")

    sids = np.array([r[3] for r in rows], dtype=object)
    if cfg.heldout_ids is not None:
        held_sids = set(cfg.heldout_ids) & set(sids.tolist())
        quota = {"rule": "--heldout-ids", "listed": len(cfg.heldout_ids), "present": len(held_sids)}
        if not held_sids:
            raise SystemExit("REFUSING: no kept row has an id of --heldout-ids")
    else:
        held_sids, quota = choose_heldout(sids, row_cat, cfg.heldout_rows, cfg.seed)
        if cfg.heldout_rows > 0 and not held_sids:
            raise SystemExit(f"REFUSING: no whole conversation fits --heldout-rows {cfg.heldout_rows} (rows per category: "
                             f"{quota}): use a larger one")
    is_held = np.array([s in held_sids for s in sids], dtype=bool)
    held_idx, pool_idx = np.flatnonzero(is_held), np.flatnonzero(~is_held)
    if len(held_idx) and not any(n_anchors(rows[i][4], len(rows[i][5])) for i in held_idx):
        raise SystemExit("REFUSING: every held-out answer is too short to score a drafted block")
    # Two conversations can start with the same prompt. The held-out one keeps it.
    held_prompts = {rows[i][5][:rows[i][4]].tobytes() for i in held_idx}
    unseen = np.array([rows[i][5][:rows[i][4]].tobytes() not in held_prompts for i in pool_idx], dtype=bool)
    free, shared = pool_idx[unseen], int((~unseen).sum())
    if not len(free):
        raise SystemExit(f"REFUSING: no rows are left to train on ({len(held_idx)} went to the held-out split and {shared} "
                         f"more have one of its prompts): use more prompts or a smaller --heldout-rows")
    if cfg.train_rows > len(free):
        raise SystemExit(f"REFUSING: --train-rows {cfg.train_rows}, but only {len(free)} rows are left to train on")
    rng = np.random.default_rng(cfg.seed)
    if cfg.train_rows and cfg.train_rows < len(free):
        train_idx = np.sort(rng.choice(free, size=cfg.train_rows, replace=False))
        selection = f"uniform sample without replacement of {cfg.train_rows} rows (seed {cfg.seed})"
    else:
        train_idx, selection = pool_idx, "all kept rows outside heldout"
    train_idx = train_idx[rng.permutation(len(train_idx))]
    train_idx = train_idx[np.isin(train_idx, free)]         # after the shuffle: the order of the others stays as it was
    # The held-out order is the one of a build with every train row, so that --train-rows never changes the evaluation.
    rng = np.random.default_rng(cfg.seed)
    rng.permutation(len(pool_idx))
    held_idx = held_idx[rng.permutation(len(held_idx))]
    assert not (set(sids[train_idx].tolist()) & set(sids[held_idx].tolist())), "source_id in both splits"

    tmp = Path(str(out) + f".partial-{os.getpid()}")
    if tmp.exists():
        shutil.rmtree(tmp)
    split_info = {}
    for name, idx in (("train", train_idx), ("heldout", held_idx)):
        d = tmp / name
        d.mkdir(parents=True)
        shards = []
        for k in range(0, len(idx), cfg.shard_rows):
            part = [{"ids": rows[i][5], "prompt_len": rows[i][4], "category": str(row_cat[i]), "row_id": rows[i][2],
                     "source_id": rows[i][3], "src_file": rows[i][0], "src_offset": rows[i][1]}
                    for i in idx[k: k + cfg.shard_rows]]
            shards.append(write_shard(str(d / f"shard-{k // cfg.shard_rows:05d}"), part, cfg.max_len))
        P = np.array([rows[i][4] for i in idx], dtype=np.int64)
        L = np.array([len(rows[i][5]) for i in idx], dtype=np.int64)
        A = np.array([n_anchors(p, n) for p, n in zip(P, L)], dtype=np.int64)
        assert int(L.max(initial=0)) <= cfg.max_len
        split_info[name] = {
            "rows": int(len(idx)), "tokens": int(L.sum()), "response_tokens": int((L - P).sum()),
            "truncated_rows": 0, "rows_without_anchor": int((A == 0).sum()), "anchors_total": int(A.sum()),
            "categories": dict(sorted(collections.Counter(row_cat[idx].tolist()).items())),
            "subsources": dict(sorted(collections.Counter(subsource_of(rows[i][3], str(row_cat[i]), cfg.cat_of)
                                                          for i in idx).items())),
            "rows_per_source": dict(sorted(collections.Counter(cfg.sources[rows[i][0]].name for i in idx).items())),
            "length_hist": {"total": hist(L), "prompt": hist(P), "response": hist(L - P)},
            "shards": shards,
        }
    lines = ["\t".join(OVER_COLUMNS)]
    by_cat: collections.Counter = collections.Counter()
    for fi, off, rid, sid, cat, P_, R_ in over:
        by_cat[cat] += 1
        lines.append("\t".join(map(str, (sid, rid, cat, subsource_of(sid, cat, cfg.cat_of), P_, R_, P_ + R_, fi, off))))
    with open(tmp / "over_max_len.tsv.gz", "wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw,
                                                                         mtime=0) as gz:
        gz.write(("\n".join(lines) + "\n").encode())
    (tmp / "audit_rows.json").write_text(json.dumps(flagged, sort_keys=True) + "\n")
    sources = []
    for fi, s in enumerate(cfg.sources):
        rec = s.record()
        rec.update(rows_read=per_file[fi]["rows_read"], ours_over_window_incl_eot=per_file[fi]["over_incl"],
                   ours_over_window_excl_eot=per_file[fi]["over_excl"])
        sources.append(rec)
    kept_cats = collections.Counter(row_cat.tolist())
    manifest = {
        "created_unix": int(time.time()), "script": "jumpspec/train/prepare_data.py",
        "script_sha256": sha256_file(__file__), "argv": sys.argv, "seed": cfg.seed, "selection": selection,
        "full_corpus": cfg.limit_bytes is None and not cfg.train_rows,
        "smoke_only": cfg.limit_bytes is not None,
        "format": {
            "layout": "{split}/shard-NNNNN.ids.npy (int32 flat) + shard-NNNNN.meta.npz",
            "meta_fields": ["offsets", "prompt_len", "category", "truncated", "row_id", "source_id", "src_file",
                            "src_offset"],
            "category_codes": list(CATEGORIES),
            "row": f"ids = prompt_ids + response_ids + [<|im_end|>]; rows longer than max_len {cfg.max_len} are "
                   "dropped (over_max_len.tsv.gz), never cut, so every row ends with <|im_end|> and truncated is "
                   "false",
            "anchors": f"s with prompt_len - 1 <= s and s + {NS} + 1 < len; slot m at s + 1 + m predicts ids[s + 2 + m]",
        },
        "rules": {"max_len": cfg.max_len, "max_prompt": cfg.max_prompt, "ns": NS, "split_key": "source_id",
                  "heldout_rows": int(len(held_idx)), "train_rows_dropped_for_a_heldout_prompt": shared,
                  "over_max_len": "dropped, never cut",
                  "generation_cap": "responses that reached max_tokens 16384 were never written by the generator "
                                    "(finish_reason length; ledger turns_truncated)"},
        "sources": sources,
        "counts": {"rows_read": counts["rows_read"], "rows_valid": int(len(lens)), "rows_kept": len(rows),
                   "invalid_by_reason": {k[9:]: v for k, v in counts.items() if k.startswith("invalid: ")},
                   "drops_by_reason": {k[6:]: v for k, v in counts.items() if k.startswith("drop: ")}},
        "categories": {"all_source_rows": dict(sorted(cat_all.items())), "kept": dict(sorted(kept_cats.items())),
                       "heldout_quota": quota, "prefix_rule": [list(p) for p in EXTRA_PREFIXES]},
        "over_max_len": {"file": "over_max_len.tsv.gz", "columns": OVER_COLUMNS, "rows": len(over),
                         "by_category": dict(sorted(by_cat.items())),
                         "rule_order": f"after prompt > {cfg.max_prompt}, U+FFFD and non-NFC"},
        "splits": split_info,
        "audit": {k: v for k, v in sorted(counts.items()) if not k.startswith(("cat_", "drop: ", "invalid: ",
                                                                                "rows_read"))},
        **cfg.extra_manifest,
    }
    manifest["output_files"] = output_files(tmp)
    manifest["elapsed_s"] = round(time.time() - t0, 1)
    (tmp / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False, default=str) + "\n")
    tmp.rename(out)
    return manifest


def read_source_ids(path) -> set[str]:
    """Ids from a plain list (one per line) or a TSV with a ``source_id`` column."""
    with open(path, encoding="utf-8") as fh:
        lines = [ln.rstrip("\n") for ln in fh if ln.strip()]
    if lines and "\t" in lines[0] and "source_id" in lines[0].split("\t"):
        col = lines[0].split("\t").index("source_id")
        return {ln.split("\t")[col] for ln in lines[1:]}
    return {ln.strip() for ln in lines}


def listed_shards(manifest: dict[str, Any], split: str) -> dict[str, str]:
    """File name -> sha256 of a split's shards, as a manifest of this script records them."""
    return {Path(k).name: v["sha256"] for k, v in manifest.get("output_files", {}).items()
            if k.startswith(f"{split}/") and k.endswith((".ids.npy", ".meta.npz"))}


def shard_hashes(folder: Path) -> dict[str, str]:
    return {p.name: sha256_file(p) for p in sorted(folder.iterdir()) if p.name.endswith((".ids.npy", ".meta.npz"))}


def heldout_from(ref_dir) -> set[str]:
    """The source_ids another build held out (its ``heldout/*.meta.npz``), which must be the files of its manifest."""
    root = Path(ref_dir)
    man = json.loads((root / "manifest.json").read_text()) if (root / "manifest.json").is_file() else {}
    # a prepared directory lists its files, a corpus directory records the hashes of its copy
    want = man.get("splits", {}).get("heldout", {}).get("sha256") or listed_shards(man, "heldout")
    if not want:
        raise SystemExit(f"--heldout-from {ref_dir}: its manifest has no held-out hashes; "
                         "check the split yourself and give its source_ids with --heldout-ids")
    if not (root / "heldout").is_dir() or shard_hashes(root / "heldout") != want:
        raise SystemExit(f"--heldout-from {ref_dir}: heldout/ is not the one of its manifest")
    ref: set[str] = set()
    for f in sorted((root / "heldout").glob("*.meta.npz")):
        with np.load(f) as m:
            ref.update(str(x) for x in m["source_id"].tolist())
    if not ref:
        raise SystemExit(f"--heldout-from {ref_dir}: no heldout/*.meta.npz source_ids")
    return ref


# ----------------------------------------------------------------------------- CLI

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--snapshot", required=True,
                    help=f"a directory with the tokenizer files of {MODEL_ID} @ {REVISION} (sha256-checked)")
    ap.add_argument("--allow-other-revision", action="store_true",
                    help="accept tokenizer files that are not the pinned revision's (recorded in the manifest)")
    ap.add_argument("--pool", default="", help="merged file of an earlier generation run")
    ap.add_argument("--pool-provenance", default="", help="its provenance.json (per-shard ledgers)")
    ap.add_argument("--extra-gen", nargs="*", default=[],
                    help="new generator outputs (gen_corpus.py), each with <file>.manifest.json")
    ap.add_argument("--nemotron-dir", default="",
                    help=f"Nemotron-Post-Training-Dataset-v2 @ {NEMOTRON_REVISION[:8]} data/ (chat/stem/math/code)")
    ap.add_argument("--codealpaca", default="", help="codealpaca-20k_train.jsonl (with ids)")
    ap.add_argument("--max-len", type=int, default=MAX_LEN, help="drop rows longer than this (never cut)")
    ap.add_argument("--heldout-rows", type=int, default=HELDOUT_ROWS)
    ap.add_argument("--heldout-ids", default="",
                    help="a file of source_ids (one per line) to hold out exactly (those present); overrides "
                         "--heldout-rows")
    ap.add_argument("--heldout-from", default="",
                    help="hold out exactly the conversations another build held out (its heldout/*.meta.npz "
                         "source_ids, wherever they survive here): the heldout reference rule")
    ap.add_argument("--train-rows", type=int, default=0, help="uniform sample of train rows; 0 = all")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--workers", type=int, default=min(32, os.cpu_count() or 4))
    ap.add_argument("--shard-rows", type=int, default=50_000)
    ap.add_argument("--limit-bytes", type=int, default=None, help="smoke only: bytes read per source")
    ap.add_argument("--allow-category-mismatch", action="store_true")
    ap.add_argument("--replace-pool-ids", default="",
                    help="drop pool rows of these source ids (a list, or a TSV with a source_id column)")
    ap.add_argument("--bind", action="append", default=[], metavar="NAME=PATH",
                    help="record PATH's sha256 under manifest bound_inputs[NAME] (the stage runner compares them to "
                         "refuse a split made from other inputs)")
    args = ap.parse_args(argv)
    if args.heldout_rows < 1:
        ap.error("--heldout-rows: the trainer needs at least one held-out row")
    if Path(args.out).exists():
        ap.error(f"--out {args.out} exists. Give a new folder.")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    bound = {}
    for b in args.bind:
        name, sep, path = b.partition("=")
        if not sep or not name or not os.path.isfile(path):
            raise SystemExit(f"--bind {b!r}: want NAME=PATH of an existing file")
        bound[name] = {"path": path, "sha256": sha256_file(path)}

    snap_info = check_snapshot(args.snapshot, args.allow_other_revision)
    sources, fail = [], []
    if args.pool:
        if not args.pool_provenance:
            raise SystemExit("--pool needs --pool-provenance")
        s, f = pool_sources(args.pool, args.pool_provenance, check_sha=args.limit_bytes is None)
        sources, fail = sources + s, fail + f
    if args.extra_gen:
        s, f = extra_sources(args.extra_gen)
        sources, fail = sources + s, fail + f
    for f in fail:
        print("SOURCE CHECK FAILED:", f, flush=True)
    if fail:
        return 2
    if not sources:
        raise SystemExit("no sources: give --pool and/or --extra-gen")
    cat_of, cat_info = load_categories(args.nemotron_dir, args.codealpaca)
    tok = Tokenizers(args.snapshot)
    held, held_info = None, None
    if args.heldout_ids and args.heldout_from:
        raise SystemExit("--heldout-ids and --heldout-from: give one")
    if args.heldout_ids:
        held = {ln.strip() for ln in Path(args.heldout_ids).read_text().splitlines() if ln.strip()}
        held_info = {"path": args.heldout_ids, "sha256": sha256_file(args.heldout_ids), "source_ids": len(held)}
    if args.heldout_from:
        held = heldout_from(args.heldout_from)
        man = Path(args.heldout_from) / "manifest.json"
        held_info = {"heldout_from": args.heldout_from, "reference_heldout_source_ids": len(held),
                     "reference_manifest_sha256": sha256_file(man) if man.exists() else None}
    replace = read_source_ids(args.replace_pool_ids) if args.replace_pool_ids else None
    cfg = BuildConfig(out=args.out, sources=sources, cat_of=cat_of, max_len=args.max_len,
                      heldout_rows=args.heldout_rows, heldout_ids=held, seed=args.seed, train_rows=args.train_rows,
                      shard_rows=args.shard_rows, workers=args.workers, limit_bytes=args.limit_bytes,
                      allow_category_mismatch=args.allow_category_mismatch, replace_pool_ids=replace,
                      extra_manifest={"tokenizer": {"model": MODEL_ID, "revision_pinned": REVISION,
                                                    "revision_found": snap_info["revision"],
                                                    "pinned": snap_info["pinned"], "sha256": snap_info["sha256"],
                                                    "this_env": tok.versions, "im_end_id": tok.im_end_id},
                                      "category_join": cat_info,
                                      "heldout_reference": held_info,
                                      "replace_pool_ids": None if replace is None else {
                                          "path": args.replace_pool_ids, "source_ids": len(replace),
                                          "sha256": sha256_file(args.replace_pool_ids)},
                                      "bound_inputs": bound})
    man = build(cfg, tok)
    print(json.dumps({"counts": man["counts"], "train": man["splits"]["train"]["rows"],
                      "heldout": man["splits"]["heldout"]["rows"], "over_max_len": man["over_max_len"]["rows"]}),
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
