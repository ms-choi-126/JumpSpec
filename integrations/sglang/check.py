"""Serve a target with and without its JumpSpec adapter and compare the two.

    python integrations/sglang/check.py --adapter RUN/adapter [--model Qwen/Qwen3.8-27B] [--gpu 0]

Starts one SGLang server after the other on one GPU, sends the same requests to both, and prints one of
    PASS_EXACT             every greedy answer is the same, token by token
    PASS_WITHIN_TOLERANCE  some differ, and every token is the target's best one or within TIE of it (see below)
    UNDECIDED              JumpSpec is above a limit that the target alone is above too, by at most that limit more, or
                           no answer was long enough to use the drafter
    FAIL
and exits with 0, 0, 2 or 1.
Every request must finish at its length or at its first stop token. The target alone then scores every token of every
greedy answer given the text before it. Sampled requests are only checked for finishing, not for their distribution. The speed is
that of whole requests, prefill included.
"""

import argparse
import concurrent.futures
import json
import math
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

PROMPTS = [
    "A train leaves at 9:40 and arrives at 13:05 after two stops of 7 minutes each. How long was it moving?",
    "Write a Python function that merges two sorted lists without using sort().",
    "Explain why the sky is blue to a ten-year-old.",
    "A box holds 12 red, 8 blue and 5 green balls. What is the chance of drawing two blue balls in a row?",
    "Write a SQL query that returns the three customers with the highest total order value in 2024.",
    "Compare TCP and UDP. When would you choose each one?",
    "Find all real x with x^2 - 5x + 6 = 0 and show each step.",
    "Write a short story about a lighthouse keeper who finds a letter in a bottle.",
]
# Verification scores several rows per step and plain decoding one, so bfloat16 rounding can decide a near tie
# differently. Between batch shapes, the target's own margin at one token was seen to move by up to 2. About 0.3% of the
# target's own tokens are not the best one when it scores them again.
TIE = 1.5
SHARE = 0.01
OWNED = ("--speculative-algorithm", "--jumpspec-adapter-path", "--model-path", "--model", "--config", "--revision",
         "--tokenizer-path", "--host", "--port", "--max-running-requests", "--max-running-requests-cap",
         "--pp-max-micro-batch-size", "--speculative-draft-model-revision")


class Server:
    def __init__(self, args, name, extra):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        self.url, self.log = f"http://127.0.0.1:{port}", Path(args.logs) / f"{name}.log"
        spec = name == "jumpspec"
        self.role = {"model_path": args.model, "speculative_algorithm": "JUMPSPEC" if spec else None,
                     "jumpspec_adapter_path": args.snapshot if spec else None}
        command = [sys.executable, "-m", "sglang.launch_server", "--model-path", args.model, "--host", "127.0.0.1",
                   "--port", str(port), "--dtype", "bfloat16", "--max-running-requests", "8", *extra, *args.server_args]
        # safe path: a folder named sglang where this is run must not be served instead of the installed one
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpu, PYTHONSAFEPATH="1")
        with open(self.log, "w") as f:
            self.process = subprocess.Popen(command, stdout=f, stderr=subprocess.STDOUT, env=env, start_new_session=True)

    def __enter__(self):
        try:
            self.wait()
            self.check_role()
            return self
        except BaseException:                    # also Ctrl-C: never leave a server behind
            self.__exit__()
            raise

    def wait(self):
        end = time.time() + 1800
        while True:
            if self.process.poll() is not None:
                raise SystemExit(f"FAIL  the server stopped while starting. Last lines of {self.log}:\n" + self.tail())
            try:
                urllib.request.urlopen(self.url + "/health_generate", timeout=30).read()
                return
            except (urllib.error.URLError, OSError):
                if time.time() > end:
                    raise SystemExit(f"FAIL  the server did not start in 30 minutes. See {self.log}") from None
                time.sleep(3)

    def check_role(self):
        """What the running server says it is: a comparison of JumpSpec with itself would always pass."""
        info = json.loads(urllib.request.urlopen(self.url + "/server_info", timeout=60).read())
        for name, want in self.role.items():
            if info[name] != want:
                raise SystemExit(f"FAIL  the server runs with {name} {info[name]!r}, not {want!r}. See {self.log}")

    def __exit__(self, *_):
        for sig, wait in ((signal.SIGTERM, 30), (signal.SIGKILL, 10)):
            try:
                os.killpg(self.process.pid, sig)
                self.process.wait(wait)
            except (OSError, subprocess.TimeoutExpired):        # OSError: it has already ended
                pass
        time.sleep(5)

    def tail(self):
        return "\n".join(self.log.read_text(errors="replace").splitlines()[-25:])

    def post(self, body):
        request = urllib.request.Request(self.url + "/generate", json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
        try:
            return json.loads(urllib.request.urlopen(request, timeout=900).read())
        except (urllib.error.URLError, OSError) as e:
            raise SystemExit(f"FAIL  a request failed ({e}). Last lines of {self.log}:\n" + self.tail()) from None

    def generate(self, prompt, tokens, temperature=0.0):
        start = time.time()
        out = self.post({"input_ids": prompt, "sampling_params": {"temperature": temperature, "max_new_tokens": tokens}})
        return {"ids": out["output_ids"], "meta": out["meta_info"], "seconds": time.time() - start, "budget": tokens}

    def gaps(self, prompt, ids):
        """For each token of an answer, how far its log probability is below that of the best token there."""
        meta = self.post({"input_ids": prompt + ids, "sampling_params": {"temperature": 0, "max_new_tokens": 1},
                          "return_logprob": True, "logprob_start_len": len(prompt) - 1, "top_logprobs_num": 1})["meta_info"]
        chosen, best = meta["input_token_logprobs"][-len(ids):], meta["input_top_logprobs"][-len(ids):]
        if [t for _, t, *_ in chosen] != ids or len(best) != len(ids):
            raise SystemExit("FAIL  the target returned no score for some tokens of an answer")
        pairs = [(b[0][0], c[0]) for b, c in zip(best, chosen)]         # a score that is not finite arrives as null
        for i, p in enumerate(pairs):
            if None in p or not all(map(math.isfinite, p)):
                raise SystemExit(f"FAIL  the target's score of token {i} of an answer is not finite: {p}. See {self.log}")
        return [b - c for b, c in pairs]


def run(server, prompts, tokens):
    server.generate(prompts[0], 64)          # warm-up
    result = {"one": [server.generate(p, tokens) for p in prompts]}
    pool = concurrent.futures.ThreadPoolExecutor(len(prompts))
    try:
        # different lengths, so that requests leave the batch at different times
        jobs = [pool.submit(server.generate, p, tokens // 2 + 32 * i) for i, p in enumerate(prompts)]
        result["batch"] = [j.result() for j in jobs]
        jobs = [pool.submit(server.generate, p, tokens // 2, 0.7) for p in prompts]
        result["sampled"] = [j.result() for j in jobs]
    finally:                                 # after Ctrl-C, stop the server and do not wait for its answers
        pool.shutdown(wait=False, cancel_futures=True)
    return result


def drafted(answer):
    """Rounds that verified a draft."""
    return answer["meta"].get("spec_verify_ct", 0) - answer["meta"].get("spec_target_only_ct", 0)


def per_round(ids, rounds):
    return f"{len(ids) / rounds:.2f}" if rounds else "n/a"


def unfinished(answer, stops, spec=False):
    """Why an answer is not a complete one, or an empty string."""
    ids, reason = answer["ids"], answer["meta"]["finish_reason"] or {}
    if not ids or len(ids) > answer["budget"]:
        return f"{len(ids)} of {answer['budget']} tokens"
    if reason.get("type") == "length" and len(ids) != answer["budget"]:
        return f"{len(ids)} of {answer['budget']} tokens"
    if reason.get("type") == "stop" and not (ids[-1] == reason.get("matched") and ids[-1] in stops):
        return "stopped without a stop token"
    if reason.get("type") not in ("length", "stop"):
        return f"finish reason {reason.get('type')}"
    if any(t in stops for t in ids[:-1]):
        return "went on after a stop token"
    if not spec and answer["meta"].get("spec_verify_ct", 0):
        return "the target alone used a drafter"
    return "the drafter never ran" if spec and len(ids) > 1 and drafted(answer) < 1 else ""


def judge(answer, reference, gaps, stops):
    """(text for the table, is it complete, largest gap). `gaps` come from the target alone."""
    if problem := unfinished(answer, stops, spec=True):
        return f"BAD: {problem}", False, 0.0
    worst = max(gaps)
    if worst > TIE:
        at = next(i for i, g in enumerate(gaps) if g > TIE)
        return f"over the limit at {at}", True, worst
    if answer["ids"] == reference["ids"]:
        return "same", True, worst
    pairs = zip(answer["ids"], reference["ids"])
    at = next((i for i, (a, b) in enumerate(pairs) if a != b), min(len(answer["ids"]), len(reference["ids"])))
    return f"near tie at {at}", True, worst


def compare(value, own, limit):
    """Is JumpSpec's value right (0), wrong (1), or undecided (2) because the target's own is above the limit too?"""
    if value <= limit:
        return 0
    return 2 if own > limit and value <= own + limit else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapter", required=True, help="adapter folder or Hugging Face repository")
    ap.add_argument("--adapter-revision", help="branch, tag or commit of a Hugging Face adapter (default: main)")
    ap.add_argument("--model", default="Qwen/Qwen3.8-27B")
    ap.add_argument("--gpu", default=os.environ.get("CUDA_VISIBLE_DEVICES") or "0", help="default: CUDA_VISIBLE_DEVICES, or 0")
    ap.add_argument("--tokens", type=int, default=512)
    ap.add_argument("--logs", default="", help="folder for the server logs (default: a new temporary folder)")
    ap.add_argument("server_args", nargs="*", help="after --: more arguments for both servers")
    args = ap.parse_args()
    # argparse takes a unique beginning of an option for the whole one
    if owned := [a for a in args.server_args if a.startswith("--") and any(o.startswith(a.split("=")[0]) for o in OWNED)]:
        ap.error(f"{', '.join(owned)} would change what is compared. Use --adapter, --adapter-revision and --model. "
                 f"The server takes 8 requests at once.")
    if args.adapter_revision and os.path.isdir(args.adapter):
        ap.error("--adapter-revision is for a Hugging Face adapter, and --adapter is a folder")
    if args.tokens < 64:
        ap.error("--tokens must be at least 64")
    if os.environ.get("SGLANG_USE_MODELSCOPE", "").lower() in ("1", "true") and not os.path.isdir(args.model):
        ap.error("with SGLANG_USE_MODELSCOPE, give --model as a local folder")
    args.logs = args.logs or tempfile.mkdtemp(prefix="jumpspec-check-")
    os.makedirs(args.logs, exist_ok=True)

    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))
    if signal.getsignal(signal.SIGHUP) != signal.SIG_IGN:       # ignored under nohup
        signal.signal(signal.SIGHUP, lambda *_: sys.exit(1))
    direct = [os.environ.get("no_proxy") or os.environ.get("NO_PROXY"), "127.0.0.1"]        # never ask a proxy for the server
    os.environ["no_proxy"] = os.environ["NO_PROXY"] = ",".join(filter(None, direct))
    from huggingface_hub import snapshot_download
    from sglang.srt.speculative.jumpspec_checkpoint import resolve_jumpspec_path
    from transformers import AutoTokenizer, GenerationConfig
    args.snapshot = resolve_jumpspec_path(args.adapter, revision=args.adapter_revision)
    if not os.path.isdir(args.model) and not any(a.startswith("--download-dir") for a in args.server_args):
        # here, because a server has 30 minutes to start
        snapshot_download(args.model, ignore_patterns=["*.bin", "*.pt", "*.pth", "*.gguf", "original/*"])
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    eos = GenerationConfig.from_pretrained(args.model).eos_token_id
    stops = {tokenizer.eos_token_id, *(eos if isinstance(eos, list) else [eos])}
    prompts = [list(tokenizer.apply_chat_template([{"role": "user", "content": p}], tokenize=True, return_dict=False,
                                                  add_generation_prompt=True, enable_thinking=False)) for p in PROMPTS]
    print(f"logs: {args.logs}\n[1/2] {args.model} with {args.adapter}", flush=True)
    with Server(args, "jumpspec", ["--speculative-algorithm", "JUMPSPEC", "--jumpspec-adapter-path", args.snapshot]) as server:
        js = run(server, prompts, args.tokens)
    print(f"[2/2] {args.model} alone", flush=True)
    with Server(args, "target", []) as server:
        ar = run(server, prompts, args.tokens)
        gaps = {(name, kind): [server.gaps(p, x["ids"]) if x["ids"] else [] for p, x in zip(prompts, r[kind])]
                for name, r in (("js", js), ("ar", ar)) for kind in ("one", "batch")}

    bad, worst, same = 0, 0.0, 0
    print("\nprompt  greedy text                                        tokens/round  speedup")
    for i, (a, b) in enumerate(zip(ar["one"], js["one"])):
        texts = []
        for kind in ("one", "batch"):
            text, ok, gap = judge(js[kind][i], ar[kind][i], gaps["js", kind][i], stops)
            texts.append(text)
            same += js[kind][i]["ids"] == ar[kind][i]["ids"]
            bad += not ok
            worst = max(worst, gap)
        rounds = b["meta"].get("spec_verify_ct", 0)
        speed = (len(b["ids"]) * a["seconds"]) / max(len(a["ids"]) * b["seconds"], 1e-9)
        print(f"{i + 1:>6}  alone: {texts[0]:<18} sent together: {texts[1]:<18} {per_round(b['ids'], rounds):>9}  {speed:>7.2f}x")
    for name, r, kinds in (("target alone", ar, ("one", "batch", "sampled")), ("JumpSpec, sampled", js, ("sampled",))):
        for kind in kinds:
            for i, x in enumerate(r[kind]):
                if problem := unfinished(x, stops, spec=r is js):
                    bad += 1
                    print(f"BAD: {name}, prompt {i + 1}, {kind}: {problem}")
    flat = {name: [g for kind in ("one", "batch") for answer in gaps[name, kind] for g in answer] for name in ("js", "ar")}
    share = {name: sum(g > 0 for g in x) / max(len(x), 1) for name, x in flat.items()}
    own = max(flat["ar"], default=math.inf)
    print(f"\ngreedy answers equal to the target's: {same} of {2 * len(prompts)}")
    print(f"largest gap to the target's best token: JumpSpec {worst:.3f}, the target's own answers {own:.3f} (limit {TIE})")
    print(f"tokens below the best one: JumpSpec {share['js']:.2%}, the target's own answers {share['ar']:.2%} (limit {SHARE:.0%})")
    rate = {name: sum(len(x["ids"]) for x in r["one"]) / max(sum(x["seconds"] for x in r["one"]), 1e-9)
            for name, r in (("target", ar), ("jumpspec", js))}
    rounds = sum(x["meta"].get("spec_verify_ct", 0) for x in js["one"])
    limits = {compare(worst, own, TIE), compare(share["js"], share["ar"], SHARE)}
    ran = any(drafted(x) > 0 for kind in ("one", "batch") for x in js[kind])
    print(f"target alone {rate['target']:.0f} tokens/s, JumpSpec {rate['jumpspec']:.0f} tokens/s, "
          f"{rate['jumpspec'] / max(rate['target'], 1e-9):.2f}x, {per_round([t for x in js['one'] for t in x['ids']], rounds)} tokens per round")
    if ran and sum(len(x["ids"]) - 1 for x in js["one"]) < 1.2 * rounds:       # the first token comes from the prefill
        print("note: almost no draft token was accepted. Check that the adapter is trained and made for this target.")
    if bad or 1 in limits:
        print("FAIL")
        return 1
    if 2 in limits:
        print("UNDECIDED: the target's own answers are above the limit too")
        return 2
    if not ran:
        print("UNDECIDED: no greedy answer was long enough to use the drafter")
        return 2
    exact = same == 2 * len(prompts)
    print("PASS_EXACT" if exact else f"PASS_WITHIN_TOLERANCE: {2 * len(prompts) - same} of {2 * len(prompts)} greedy answers differ")
    return 0


if __name__ == "__main__":
    sys.exit(main())
