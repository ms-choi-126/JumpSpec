"""Data prepare (4096 drop rule, tokenizer pin, split) and the new-prompt generator, with a fake tokenizer and a mocked
engine (no model, no network, no GPU)."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import unicodedata
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from jumpspec.train import gen_corpus as GC
from jumpspec.train import prepare_data as PD

IM_END_ID = 1_114_112 + 7


class FakeTok:
    """Codepoint tokenizer: the prompt is the reference rendering of the template, one id per character; the response
    encoder NFC-normalises (as the real one does), so a non-NFC answer does not round-trip."""

    im_end_id = IM_END_ID
    versions = {"fake": True}

    def render(self, messages):
        return PD.qwen38_prompt_reference(messages, enable_thinking=False)

    def encode_prompt(self, text):
        return [ord(c) for c in text]

    def encode_response(self, text):
        return [ord(c) for c in unicodedata.normalize("NFC", text)]

    def decode_response(self, ids):
        return "".join(chr(i) for i in ids)

    def audit(self, *a):
        return []


TOK = FakeTok()
OVERHEAD = len(TOK.render([{"role": "user", "content": ""}]))     # template characters around the user text


def _row(sid, prompt, answer, status="success", turn=1):
    return {"id": f"{sid}::turn{turn}", "source_id": sid, "turn_index": turn, "status": status,
            "conversations": [{"role": "user", "content": prompt},
                              {"role": "assistant", "content": answer, "reasoning_content": ""}]}


def _ledger(path: Path, rows: int, window: int = 4096, **over):
    settings = {"model": "local", "model_commit": PD.REVISION, "enable_thinking": False, "temperature": 0.0,
                "top_p": 1.0, "mode": "all-turns", "max_tokens": 16384, "max_model_len": 40960, "seed": 42,
                "train_max_length": window}
    settings.update(over)
    led = {"status": "complete", "rows_written": rows, "bytes_written": path.stat().st_size, "requests_done": rows,
           "turns_over_window": 0, "turns_truncated": 0, "rejected": {}, "settings": settings}
    Path(str(path) + ".manifest.json").write_text(json.dumps(led))


def _write(path: Path, rows):
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def _corpus(tmp: Path):
    """A generator file exercising every rule. Returns (path, expected facts)."""
    rows = []
    for i in range(12):                               # ordinary rows over three prefix categories and the join
        sid = (f"extra-math-a{i}", f"extra-code-b{i}", f"extra-code-c{i}", f"u{i}")[i % 4]
        rows.append(_row(sid, f"question {i}", f"answer number {i} " * 30))
    rows.append(_row("u-longprompt", "p" * (2049 - OVERHEAD), "ok"))            # prompt 2049 tokens: dropped
    rows.append(_row("u-fffd", "q", "bad \ufffd byte"))                          # U+FFFD: dropped
    rows.append(_row("u-nfc", "q", "cafe\u0301"))                               # not NFC: dropped
    p = "x"
    P = OVERHEAD + len(p)
    rows.append(_row("u-exact", p, "y" * (4096 - P - 1)))                       # total exactly 4096: kept
    rows.append(_row("u-over", p, "y" * (4096 - P)))                            # total 4097: dropped, listed
    rows.append(_row("u-bad", "q", "a", status="failed"))                       # invalid
    rows.append(_row("u-dup", "q", "first"))
    rows.append(_row("u-dup", "q", "second"))                                   # duplicate id: dropped
    path = tmp / "gen-0.jsonl"
    _write(path, rows)
    _ledger(path, len(rows))
    return path


def _build(tmp: Path, out: str, heldout_rows: int = 3, **kw):
    path = _corpus(tmp) if not (tmp / "gen-0.jsonl").exists() else tmp / "gen-0.jsonl"
    sources, fail = PD.extra_sources([str(path)])
    assert not fail, fail
    cat_of = {f"u{i}": "chat" for i in range(12)} | {k: "chat" for k in ("u-longprompt", "u-fffd", "u-nfc", "u-exact",
                                                                         "u-over", "u-bad", "u-dup")}
    cfg = PD.BuildConfig(out=str(tmp / out), sources=sources, cat_of=cat_of, heldout_rows=heldout_rows, **kw)
    return PD.build(cfg, TOK)


def _load_split(d: Path):
    out = []
    for meta in sorted(d.glob("*.meta.npz")):
        ids = np.load(str(meta).replace(".meta.npz", ".ids.npy"))
        with np.load(meta) as m:
            for i, rid in enumerate(m["row_id"].tolist()):
                a, b = int(m["offsets"][i]), int(m["offsets"][i + 1])
                out.append((rid, ids[a:b], int(m["prompt_len"][i]), bool(m["truncated"][i])))
    return out


def test_rules_and_max_len_drop_never_cut(tmp_path):
    man = _build(tmp_path, "data")
    drops = man["counts"]["drops_by_reason"]
    assert drops["prompt > 2048"] == 1
    assert drops["response contains U+FFFD"] == 1
    assert drops["response text does not round-trip (not NFC)"] == 1
    assert drops["total > 4096 (dropped, not cut)"] == 1
    assert drops["duplicate id"] == 1
    assert man["counts"]["invalid_by_reason"] == {"status='failed'": 1}
    rows = _load_split(tmp_path / "data" / "train") + _load_split(tmp_path / "data" / "heldout")
    assert len(rows) == 12 + 2                      # ordinary + exact + first duplicate
    by_id = {r[0]: r for r in rows}
    assert len(by_id["u-exact::turn1"][1]) == 4096
    for rid, ids, P, trunc in rows:
        assert not trunc and len(ids) <= 4096 and ids[-1] == IM_END_ID and 0 < P < len(ids)
    with gzip.open(tmp_path / "data" / "over_max_len.tsv.gz", "rt") as fh:
        lines = fh.read().splitlines()
    assert lines[0].split("\t") == PD.OVER_COLUMNS
    assert len(lines) == 2 and lines[1].split("\t")[1] == "u-over::turn1"
    assert lines[1].split("\t")[6] == "4097"
    assert man["over_max_len"]["rows"] == 1


def test_prompt_len_and_response_ids(tmp_path):
    _build(tmp_path, "data")
    rows = {r[0]: r for r in _load_split(tmp_path / "data" / "train") + _load_split(tmp_path / "data" / "heldout")}
    rid, ids, P, _ = rows["u-dup::turn1"]
    prompt = TOK.render([{"role": "user", "content": "q"}])
    assert P == len(prompt) and ids[:P].tolist() == TOK.encode_prompt(prompt)
    assert ids[P:-1].tolist() == TOK.encode_response("first")


def test_heldout_split_deterministic(tmp_path):
    a = _build(tmp_path, "a", heldout_rows=4)
    b = _build(tmp_path, "b", heldout_rows=4)
    view = lambda m: {k: v.get("content_sha256", v["sha256"]) for k, v in m["output_files"].items()  # noqa: E731
                      if k.endswith((".ids.npy", ".meta.npz"))}
    assert view(a) == view(b)
    held = {r[0] for r in _load_split(tmp_path / "a" / "heldout")}
    train = {r[0] for r in _load_split(tmp_path / "a" / "train")}
    assert len(held) == 4 and not held & train
    c = _build(tmp_path, "c", heldout_rows=4, seed=7)
    ids = {"extra-math-a0", "u3"}
    d = _build(tmp_path, "d", heldout_ids=ids)
    assert {r[0].split("::")[0] for r in _load_split(tmp_path / "d" / "heldout")} == ids
    assert d["rules"]["heldout_rows"] == 2 and c["splits"]["heldout"]["rows"] == 4


def test_a_heldout_prompt_is_not_trained_on(tmp_path):
    """Two conversations with one prompt: the train side loses it, and the other rows keep their order."""
    path = _corpus(tmp_path)
    plain = _build(tmp_path, "plain", heldout_ids={"u3"})
    assert plain["rules"]["train_rows_dropped_for_a_heldout_prompt"] == 0
    order = [r[0] for r in _load_split(tmp_path / "plain" / "train")]
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    k = next(i for i, r in enumerate(rows) if r["source_id"] == "u7")
    rows[k] = _row("u7", "question 3", "answer number 7 " * 30)
    _write(path, rows)
    _ledger(path, len(rows))
    man = _build(tmp_path, "shared", heldout_ids={"u3"})
    assert man["rules"]["train_rows_dropped_for_a_heldout_prompt"] == 1
    assert man["splits"]["heldout"]["rows"] == 1
    assert [r[0] for r in _load_split(tmp_path / "shared" / "train")] == [x for x in order if x != "u7::turn1"]


def test_choose_heldout_quotas():
    sids = np.array([f"s{i}" for i in range(100)], dtype=object)
    cats = np.array(["chat"] * 50 + ["math"] * 30 + ["code"] * 20, dtype=object)
    chosen, quota = PD.choose_heldout(sids, cats, 10, PD.SEED)
    assert quota == {"chat": 5, "math": 3, "code": 2} and len(chosen) == 10
    assert chosen == PD.choose_heldout(sids, cats, 10, PD.SEED)[0]


def test_ledger_recipe_checked(tmp_path):
    p = tmp_path / "g.jsonl"
    _write(p, [_row("extra-math-x", "q", "a")])
    _ledger(p, 1, temperature=0.7)
    _, fail = PD.extra_sources([str(p)])
    assert any("temperature" in f for f in fail)
    _ledger(p, 1, model_commit="0" * 40)
    _, fail = PD.extra_sources([str(p)])
    assert any("model_commit" in f for f in fail)
    _ledger(p, 1, model_commit=PD.POOL_REVISION, train_max_length=3072)      # the pool's revision and window: fine
    _, fail = PD.extra_sources([str(p)])
    assert not fail, fail


def test_unknown_category_refused(tmp_path):
    p = tmp_path / "gen-0.jsonl"
    _write(p, [_row("zzz-unknown", "q", "a")])
    _ledger(p, 1)
    sources, _ = PD.extra_sources([str(p)])
    try:
        PD.build(PD.BuildConfig(out=str(tmp_path / "o"), sources=sources, cat_of={}), TOK)
    except SystemExit as e:
        assert "category" in str(e)
    else:
        raise AssertionError("an unknown category must refuse")


def test_own_prompts_from_plan_to_split(tmp_path):
    """Prompts with their own ids and categories: no pool, no Nemotron, no CodeAlpaca."""
    cats = ("chat", "stem", "math", "code")
    _write(tmp_path / "prompts.jsonl", [{"id": f"mine-{i}", "category": cats[i % 4],
                                         "conversations": [{"role": "user", "content": f"question {i}"}]}
                                        for i in range(8)])
    assert GC.main(["plan", "--prompts", str(tmp_path / "prompts.jsonl"), "--out-dir", str(tmp_path / "gen"),
                    "--shards", "1"]) == 0
    out = tmp_path / "out-0.jsonl"
    args = argparse.Namespace(input=str(tmp_path / "gen" / "in-0.jsonl"), output=str(out), model="mock", resume=False,
                              verify_weights=False)
    assert GC.generate(args, engine=_MockEngine()) == 0
    sources, fail = PD.extra_sources([str(out)])
    cat_of, _ = PD.load_categories("", "")
    assert not fail and cat_of == {}
    man = PD.build(PD.BuildConfig(out=str(tmp_path / "data"), sources=sources, cat_of=cat_of, heldout_rows=0), TOK)
    assert man["categories"]["kept"] == dict.fromkeys(sorted(cats), 2)
    assert man["splits"]["train"]["subsources"] == {"own": 8}


def test_tokenizer_revision_pin(tmp_path):
    for f in PD.TOKENIZER_SHA256:
        (tmp_path / f).write_text("not the real file")
    try:
        PD.check_snapshot(tmp_path)
    except SystemExit as e:
        assert PD.REVISION in str(e)
    else:
        raise AssertionError("a wrong snapshot must be refused")
    info = PD.check_snapshot(tmp_path, allow_other=True)
    assert info["pinned"] is False and info["revision"] == "unknown"


def test_template_reference_shapes():
    msgs = [{"role": "user", "content": " hi "}]
    assert PD.qwen38_prompt_reference(msgs) == "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    on = PD.qwen38_prompt_reference(msgs, enable_thinking=True)
    assert on.startswith("<|im_start|>system\nReasoning effort is set to xhigh") and on.endswith("<think>\n")


# ----------------------------------------------------------------------------- the generator


def _pool(tmp: Path):
    rows = [_row("p1", "old question one", "old answer"), _row("p2", "old question two", "old answer")]
    path = tmp / "pool.jsonl"
    _write(path, rows)
    return path


def test_plan_skips_pool_prompts(tmp_path):
    idx = GC.pool_index(str(_pool(tmp_path)))
    assert idx["rows"] == 2 and len(idx["prompt_sha256"]) == 2
    new = [{"id": "extra-math-n1", "conversations": [{"role": "user", "content": "old question one"}]},   # in pool (hash)
           {"id": "p2", "conversations": [{"role": "user", "content": "reworded"}]},                 # in pool (id)
           {"id": "extra-math-n2", "conversations": [{"role": "user", "content": "new one"}]},
           {"id": "extra-math-n3", "conversations": [{"role": "user", "content": "new two"},
                                                 {"role": "assistant", "content": ""}]},
           {"id": "extra-math-n4", "conversations": [{"role": "user", "content": "new one"}]},           # duplicate prompt
           {"id": "extra-code-n5", "conversations": [{"role": "user", "content": "new three"}]}]
    pf = tmp_path / "new.jsonl"
    _write(pf, new)
    rec = GC.plan([str(pf)], idx, str(tmp_path / "gen"), 2)
    assert rec["counts"] == {"read": 6, "skipped_in_pool_by_hash": 1, "skipped_in_pool_by_id": 1,
                             "skipped_duplicate": 1, "skipped_invalid": 0, "skipped_not_listed": 0, "written": 3}
    in0 = [json.loads(x) for x in (tmp_path / "gen" / "in-0.jsonl").read_text().splitlines()]
    in1 = [json.loads(x) for x in (tmp_path / "gen" / "in-1.jsonl").read_text().splitlines()]
    assert [r["id"] for r in in0] == ["extra-math-n2", "extra-code-n5"] and [r["id"] for r in in1] == ["extra-math-n3"]
    for r in in0 + in1:
        assert r["conversations"][-1] == {"role": "assistant", "content": ""}
        assert r["conversations"][-2]["role"] == "user" and len(r["conversations"]) == 2


class _MockTokenizer:
    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False):
        return PD.qwen38_prompt_reference(msgs, enable_thinking=enable_thinking)

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]


class _MockEngine:
    """Answers by prompt text: 'long' hits max_tokens, 'think' emits a marker, 'empty' an empty answer."""

    tokenizer = _MockTokenizer()
    packages = {"vllm": "mock"}

    def __init__(self):
        self.calls = []

    def chat(self, messages_list):
        self.calls.append(len(messages_list))
        outs = []
        for msgs in messages_list:
            q = msgs[-1]["content"]
            text, fin = f"  answer to {q}\n", "stop"
            if "long" in q:
                text, fin = "x" * 50, "length"
            elif "think" in q:
                text = "</think> hmm"
            elif "empty" in q:
                text = "   "
            outs.append(SimpleNamespace(outputs=[SimpleNamespace(text=text, finish_reason=fin,
                                                                 token_ids=list(range(len(text))))],
                                        prompt_token_ids=[0] * 10))
        return outs


def test_generate_rows_and_ledger_feed_prepare(tmp_path):
    inp = tmp_path / "in-0.jsonl"
    qs = ["what is two plus two", "a long one", "please think", "empty please", "x" * 41000, "last question"]
    _write(inp, [{"id": f"extra-math-g{i}", "conversations": [{"role": "user", "content": q},
                                                         {"role": "assistant", "content": ""}]}
                 for i, q in enumerate(qs)])
    out = tmp_path / "out-0.jsonl"
    args = argparse.Namespace(input=str(inp), output=str(out), model="mock", resume=False, verify_weights=False)
    rc = GC.generate(args, engine=_MockEngine())
    assert rc == 1            # 2 of 5 requests regenerated: below the 90 % gate, as the pool's generator
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    assert [r["id"] for r in rows] == ["extra-math-g0::turn1", "extra-math-g5::turn1"]
    r = rows[0]
    assert r["source_id"] == "extra-math-g0" and r["turn_index"] == 1 and r["status"] == "success"
    assert r["conversations"][-1] == {"role": "assistant", "content": "answer to what is two plus two",
                                      "reasoning_content": ""}
    led = json.loads((tmp_path / "out-0.jsonl.manifest.json").read_text())
    assert led["status"] == "complete" and led["rows_written"] == 2 and led["turns_truncated"] == 1
    assert led["rejected"] == {"prompt >= max_model_len (40960)": 1, "unexpected <think> marker with thinking "
                               "disabled": 1, "empty answer (thinking disabled)": 1}
    assert led["bytes_written"] == out.stat().st_size and led["requests_total"] == 5
    for k, v in GC.RECIPE.items():
        if k in led["settings"]:
            assert led["settings"][k] == v, k
    # the output is a valid prepare source (same format and ledger as the pool's)
    sources, fail = PD.extra_sources([str(out)])
    assert not fail, fail
    man = PD.build(PD.BuildConfig(out=str(tmp_path / "data"), sources=sources, cat_of={}, heldout_rows=0), TOK)
    assert man["counts"]["rows_kept"] == 2 and man["categories"]["kept"] == {"math": 2}


def test_generate_refuses_overwrite_and_resumes_complete(tmp_path):
    inp = tmp_path / "in-0.jsonl"
    _write(inp, [{"id": "extra-math-r0", "conversations": [{"role": "user", "content": "q"},
                                                      {"role": "assistant", "content": ""}]}])
    out = tmp_path / "out-0.jsonl"
    args = argparse.Namespace(input=str(inp), output=str(out), model="mock", resume=False, verify_weights=False)
    assert GC.generate(args, engine=_MockEngine()) == 0
    try:
        GC.generate(args, engine=_MockEngine())
    except SystemExit:
        pass
    else:
        raise AssertionError("must refuse to overwrite")
    eng = _MockEngine()
    args.resume = True
    assert GC.generate(args, engine=eng) == 0 and eng.calls == []          # nothing left to do
    assert len(out.read_text().splitlines()) == 1


def test_generate_resumes_a_run_that_wrote_nothing_and_names_a_bad_prompt(tmp_path):
    inp = tmp_path / "in-0.jsonl"
    _write(inp, [{"id": "extra-math-r0", "conversations": [{"role": "user", "content": "q"},
                                                      {"role": "assistant", "content": ""}]}])
    args = argparse.Namespace(input=str(inp), output=str(tmp_path / "out-0.jsonl"), model="mock", resume=True,
                              verify_weights=False)
    assert GC.generate(args, engine=_MockEngine()) == 0 and (tmp_path / "out-0.jsonl").exists()

    class Refuses:
        def apply_chat_template(self, *a, **k):
            raise RuntimeError("System message must be at the beginning.")
    with pytest.raises(SystemExit, match="input line 3, answer at turn 2.*beginning"):
        GC.precheck(Refuses(), [(2, 1, [{"role": "user", "content": "q"}])], 100)


def test_an_existing_folder_is_not_replaced(tmp_path):
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "notes.txt").write_text("mine")
    with pytest.raises(SystemExit, match="exists"):
        _build(tmp_path, "data")
    assert (tmp_path / "data" / "notes.txt").read_text() == "mine"


def test_the_outputs_of_a_plan_are_all_there_and_its_own(tmp_path):
    """gen_corpus plan, then one output per input: one missing or one of an earlier plan is refused."""
    idx = {"prompt_sha256": [], "source_ids": [], "pool": None, "pool_sha256": None}

    def plan(name, n):
        pf = tmp_path / f"{name}.jsonl"
        _write(pf, [{"id": f"extra-math-{name}{i}", "conversations": [{"role": "user", "content": f"{name} {i}"}]}
                    for i in range(n)])
        GC.plan([str(pf)], idx, str(tmp_path / name), 3)
        outs = []
        for k in range(min(n, 3)):                          # with 2 prompts the third input is empty
            args = argparse.Namespace(input=str(tmp_path / name / f"in-{k}.jsonl"), model="mock", resume=False,
                                      output=str(tmp_path / name / f"out-{k}.jsonl"), verify_weights=False)
            assert GC.generate(args, engine=_MockEngine()) == 0
            outs.append(args.output)
        return outs

    new, old = plan("new", 6), plan("old", 6)
    assert PD.extra_sources(new)[1] == [] and PD.extra_sources(plan("two", 2))[1] == []
    assert any("no output of in-2.jsonl" in f for f in PD.extra_sources(new[:2])[1])
    for end in ("", ".manifest.json"):
        Path(new[2] + end).write_bytes(Path(old[2] + end).read_bytes())
    fail = PD.extra_sources(new)[1]
    assert any("not made from an input" in f for f in fail) and any("no output of in-2.jsonl" in f for f in fail)
    with pytest.raises(SystemExit, match="earlier plan"):
        plan("new", 6)


def test_generate_resumes_after_only_the_ledger_was_written(tmp_path):
    inp, out = tmp_path / "in-0.jsonl", tmp_path / "out-0.jsonl"
    _write(inp, [{"id": "extra-math-r0", "conversations": [{"role": "user", "content": "q"},
                                                      {"role": "assistant", "content": ""}]}])
    args = argparse.Namespace(input=str(inp), output=str(out), model="mock", resume=False, verify_weights=False)
    assert GC.generate(args, engine=_MockEngine()) == 0
    led = Path(str(out) + ".manifest.json")
    led.write_text(json.dumps(json.loads(led.read_text()) | {"status": "in-progress", "rows_written": 0,
                                                             "bytes_written": 0, "requests_done": 0,
                                                             "output_sha256": hashlib.sha256().hexdigest(),
                                                             "turns_regenerated": 0}))
    out.unlink()
    args.resume = True
    assert GC.generate(args, engine=_MockEngine()) == 0 and len(out.read_text().splitlines()) == 1


def test_a_train_budget_is_met_or_refused(tmp_path):
    rows = [_row(f"extra-math-t{i}", "the same question" if i < 3 else f"question {i}", "an answer " * 30) for i in range(9)]
    _write(tmp_path / "gen-0.jsonl", rows)
    _ledger(tmp_path / "gen-0.jsonl", len(rows))
    held = {"extra-math-t0"}                                 # t1 and t2 have its prompt: 6 rows are left
    for n in (4, 6):
        man = _build(tmp_path, f"n{n}", heldout_ids=held, train_rows=n)
        assert man["splits"]["train"]["rows"] == n and man["rules"]["train_rows_dropped_for_a_heldout_prompt"] == 2
    with pytest.raises(SystemExit, match="only 6 rows"):
        _build(tmp_path, "n7", heldout_ids=held, train_rows=7)
    with pytest.raises(SystemExit, match="No kept row has an id"):
        _build(tmp_path, "none", heldout_ids={"other"})


def test_an_output_of_the_same_size_does_not_pass_for_another(tmp_path, monkeypatch):
    """The content is checked, not only the size: of a complete output, and of the first part of one that goes on."""
    monkeypatch.setitem(GC.RECIPE, "chunk_size", 2)
    inp, out = tmp_path / "in-0.jsonl", tmp_path / "out-0.jsonl"
    _write(inp, [{"id": f"extra-math-r{i}", "conversations": [{"role": "user", "content": f"question {i}"},
                                                              {"role": "assistant", "content": ""}]}
                 for i in range(6)])
    args = argparse.Namespace(input=str(inp), output=str(out), model="mock", resume=False, verify_weights=False)

    class Stops(_MockEngine):
        def chat(self, messages_list):
            if len(self.calls) == 1:
                raise KeyboardInterrupt
            return super().chat(messages_list)
    with pytest.raises(KeyboardInterrupt):
        GC.generate(args, engine=Stops())
    args.resume, first = True, out.read_bytes()
    out.write_bytes(first.replace(b"answer", b"ANSWER"))
    with pytest.raises(SystemExit, match="not what its ledger describes"):
        GC.generate(args, engine=_MockEngine())
    out.write_bytes(first + b'{"half a li')                 # what a kill left after the last counted byte
    assert GC.generate(args, engine=_MockEngine()) == 0 and len(out.read_text().splitlines()) == 6
    assert PD.extra_sources([str(out)])[1] == []
    out.write_bytes(out.read_bytes().replace(b"answer", b"ANSWER"))
    assert any("not what its ledger describes" in f for f in PD.extra_sources([str(out)])[1])
    with pytest.raises(SystemExit, match="not what its ledger describes"):
        GC.generate(args, engine=_MockEngine())


def test_a_heldout_split_that_stays_empty_is_refused(tmp_path):
    """Two answers per conversation: one held-out row holds no whole conversation."""
    rows = [_row(f"extra-math-t{i}", f"question {i}", "an answer " * 30, turn=k) for i in range(6) for k in (1, 3)]
    for first, second in zip(rows[::2], rows[1::2]):
        second["conversations"] = first["conversations"] + second["conversations"]
    _write(tmp_path / "gen-0.jsonl", rows)
    _ledger(tmp_path / "gen-0.jsonl", len(rows))
    with pytest.raises(SystemExit, match="No whole conversation fits"):
        _build(tmp_path, "one", heldout_rows=1)


def test_the_train_budget_leaves_the_evaluation_as_it_is(tmp_path):
    rows = [_row(f"extra-math-e{i}", f"question {i}", "an answer " * 30) for i in range(60)]
    _write(tmp_path / "gen-0.jsonl", rows)
    _ledger(tmp_path / "gen-0.jsonl", len(rows))
    order = []
    for n in (0, 39, 10):                                    # 40 rows are left to train on
        _build(tmp_path, f"n{n}", heldout_rows=20, train_rows=n)
        order.append([r[0] for r in _load_split(tmp_path / f"n{n}" / "heldout")])
    assert len(order[0]) == 20 and order[0] == order[1] == order[2]
