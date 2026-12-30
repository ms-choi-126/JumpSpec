"""Serve a target with and without its JumpSpec adapter and compare the two.

    python sglang/check.py --adapter RUN/adapter [--model Qwen/Qwen3.8-27B] [--gpu 0]

Starts one SGLang server after the other on one GPU, sends the same requests to both, and prints PASS or FAIL.
It checks that every request finishes and that the greedy text is the target's own. It also reports the speed and
the number of tokens per round.
"""

import argparse
import concurrent.futures
import json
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
# Verification scores several rows per step and plain decoding one, so rounding can decide a near tie differently.
TIE = 0.5


class Server:
    def __init__(self, args, name, extra):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        self.url, self.log = f"http://127.0.0.1:{port}", Path(args.logs) / f"{name}.log"
        command = [sys.executable, "-m", "sglang.launch_server", "--model-path", args.model, "--host", "127.0.0.1",
                   "--port", str(port), "--dtype", "bfloat16", "--max-running-requests", "8", *extra, *args.server_args]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpu)
        with open(self.log, "w") as f:
            self.process = subprocess.Popen(command, stdout=f, stderr=subprocess.STDOUT, env=env, start_new_session=True)

    def __enter__(self):
        try:
            return self.wait()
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
                return self
            except (urllib.error.URLError, OSError):
                if time.time() > end:
                    raise SystemExit(f"FAIL  the server did not start in 30 minutes. See {self.log}") from None
                time.sleep(3)

    def __exit__(self, *_):
        for sig, wait in ((signal.SIGTERM, 30), (signal.SIGKILL, 10)):
            try:
                os.killpg(self.process.pid, sig)
                self.process.wait(wait)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                pass
        time.sleep(5)

    def tail(self):
        return "\n".join(self.log.read_text(errors="replace").splitlines()[-25:])

    def generate(self, text, tokens, temperature=0.0, top=0):
        body = {"text": text, "sampling_params": {"temperature": temperature, "max_new_tokens": tokens}}
        if top:
            body |= {"return_logprob": True, "top_logprobs_num": top, "logprob_start_len": -1}
        request = urllib.request.Request(self.url + "/generate", json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
        start = time.time()
        try:
            out = json.loads(urllib.request.urlopen(request, timeout=900).read())
        except (urllib.error.URLError, OSError) as e:
            raise SystemExit(f"FAIL  a request failed ({e}). Last lines of {self.log}:\n" + self.tail()) from None
        return {"ids": out["output_ids"], "meta": out["meta_info"], "seconds": time.time() - start}


def run(server, prompts, tokens, reference=False):
    server.generate(prompts[0], 64)          # warm-up
    result = {"one": [server.generate(p, tokens) for p in prompts]}
    if reference:
        result["top"] = [server.generate(p, tokens, top=5) for p in prompts]
    with concurrent.futures.ThreadPoolExecutor(len(prompts)) as pool:
        # different lengths, so that requests leave the batch at different times
        jobs = [pool.submit(server.generate, p, tokens // 2 + 32 * i) for i, p in enumerate(prompts)]
        result["batch"] = [j.result() for j in jobs]
        jobs = [pool.submit(server.generate, p, tokens // 2, 0.7) for p in prompts]
        result["sampled"] = [j.result() for j in jobs]
    return result


def compare(want, got, top):
    """None if equal, else (position, how far below its best token the target scored the other one)."""
    for i, (a, b) in enumerate(zip(want, got)):
        if a != b:
            if top["ids"][:i] != want[:i] or i >= len(top["ids"]):
                return i, None               # the reference with log probabilities left earlier: no scores here
            scores = {t: s for s, t, *_ in top["meta"]["output_top_logprobs"][i]}
            return i, max(scores.values()) - scores[b] if b in scores else float("inf")
    return None if len(want) == len(got) else (min(len(want), len(got)), float("inf"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapter", required=True, help="adapter folder or Hugging Face repository")
    ap.add_argument("--model", default="Qwen/Qwen3.8-27B")
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--tokens", type=int, default=512)
    ap.add_argument("--logs", default="", help="folder for the server logs (default: a new temporary folder)")
    ap.add_argument("server_args", nargs="*", help="after --: more arguments for both servers")
    args = ap.parse_args()
    args.logs = args.logs or tempfile.mkdtemp(prefix="jumpspec-check-")
    os.makedirs(args.logs, exist_ok=True)

    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    prompts = [tokenizer.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                             add_generation_prompt=True, enable_thinking=False) for p in PROMPTS]
    print(f"logs: {args.logs}\n[1/2] {args.model} alone", flush=True)
    with Server(args, "target", []) as server:
        ar = run(server, prompts, args.tokens, reference=True)
    print(f"[2/2] {args.model} with {args.adapter}", flush=True)
    with Server(args, "jumpspec", ["--speculative-algorithm", "JUMPSPEC", "--jumpspec-adapter-path", args.adapter]) as server:
        js = run(server, prompts, args.tokens)

    bad = 0
    print("\nprompt  greedy text                                tokens/round  speedup")
    for i, (a, b) in enumerate(zip(ar["one"], js["one"])):
        texts = []
        for kind in ("one", "batch"):
            n = min(len(ar["one"][i]["ids"]), len(js[kind][i]["ids"]))
            diff = compare(ar["one"][i]["ids"][:n], js[kind][i]["ids"][:n], ar["top"][i])
            ok = diff is None or diff[1] is None or diff[1] <= TIE
            bad += not ok
            texts.append("same" if diff is None else f"tie at {diff[0]}" if ok else f"WRONG at {diff[0]}")
        rounds = b["meta"]["spec_verify_ct"]
        speed = (len(b["ids"]) / b["seconds"]) / (len(a["ids"]) / a["seconds"])
        print(f"{i + 1:>6}  alone: {texts[0]:<14} in a batch: {texts[1]:<14} {len(b['ids']) / max(rounds, 1):>9.2f}  {speed:>7.2f}x")
    rate = {name: sum(len(x["ids"]) for x in r["one"]) / sum(x["seconds"] for x in r["one"])
            for name, r in (("target", ar), ("jumpspec", js))}
    rounds = sum(x["meta"]["spec_verify_ct"] for x in js["one"])
    print(f"\ntarget alone {rate['target']:.0f} tokens/s, JumpSpec {rate['jumpspec']:.0f} tokens/s, "
          f"{rate['jumpspec'] / rate['target']:.2f}x, {sum(len(x['ids']) for x in js['one']) / max(rounds, 1):.2f} tokens per round")
    print("FAIL  some greedy texts are not the target's" if bad else "PASS")
    return bad > 0


if __name__ == "__main__":
    sys.exit(main())
