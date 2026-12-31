"""Helpers of the trainer tests: tiny shards, a tiny target and a gloo worker (importable by spawned processes)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import torch

from jumpspec.model.config import HybridConfig
from jumpspec.model.hybrid import HybridLM


def write_shards(path: Path, n_rows: int, seed: int, vocab: int = 97) -> None:
    path.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    lens = rng.integers(30, 60, size=n_rows)
    plen = rng.integers(4, 9, size=n_rows)
    ids = rng.integers(0, vocab - 1, size=int(lens.sum())).astype(np.int32)
    offs = np.r_[0, np.cumsum(lens)].astype(np.int64)
    np.save(path / "shard-00000.ids.npy", ids)
    np.savez(path / "shard-00000.meta.npz", offsets=offs, prompt_len=plen.astype(np.int32),
             category=np.zeros(n_rows, np.uint8), truncated=np.zeros(n_rows, bool),
             row_id=np.array([f"r{i}" for i in range(n_rows)]), source_id=np.array([f"s{i}" for i in range(n_rows)]),
             src_file=np.zeros(n_rows, np.int16), src_offset=np.zeros(n_rows, np.int64))


def tiny_cfg(root: Path, **over) -> dict:
    cfg = {"target_snapshot": "unused", "train_data": str(root / "train"), "heldout_data": str(root / "heldout"),
           "steps": 3, "k": 4, "block": 3, "max_block": 4, "rank": 4, "alpha": 8.0, "bonus_rank": 4,
           "anchors": 6, "seqs_per_step": 4, "max_len": 64, "mask_chunk": 4, "propose_chunk": 4, "verify_chunk": 4,
           "warmup_steps": 1, "lr": 1e-2, "refine_head_lr": 2e-2, "refine_head_rank": 16, "refine_head_message": 8,
           "grad_clip": 5.0, "seed": 7, "dtype": "float64", "ckpt_every": 100, "eval_every": 100, "eval_rows": 2, "eval_anchors": 4,
           "print_every": 1000, "corpus_check": "none", "target_check": "none"}
    cfg.update(over)
    return cfg


def tiny_target() -> HybridLM:
    return HybridLM.random(HybridConfig.tiny(), seed=5, dtype=torch.float64)


def run(cfg: dict, out: str, **kw):
    from jumpspec.train.trainer import train

    torch.set_num_threads(2)
    return train(cfg, Path(out), target=tiny_target(), quiet=True, **kw)


def gloo_worker(rank: int, world: int, port: int, cfg: dict, out: str, result: str) -> None:
    os.environ.update({"MASTER_ADDR": "127.0.0.1", "MASTER_PORT": str(port), "RANK": str(rank),
                       "WORLD_SIZE": str(world), "LOCAL_RANK": str(rank), "CUDA_VISIBLE_DEVICES": ""})
    res = run(cfg, out)
    if rank == 0:
        torch.save({"masters": res["masters"].state_dict(), "norm": res["norm_state"], "aux_norm": res["aux_norm_state"],
                    "loss": res["train"]["loss"]}, result)
    import torch.distributed as dist

    if dist.is_initialized():
        dist.destroy_process_group()


def gloo_worker_kw(rank: int, world: int, port: int, cfg: dict, out: str, kw: dict) -> None:
    """A gloo rank of ``train(cfg, out, **kw)`` (resume / stop_after); the results are read from OUT's checkpoints."""
    os.environ.update({"MASTER_ADDR": "127.0.0.1", "MASTER_PORT": str(port), "RANK": str(rank),
                       "WORLD_SIZE": str(world), "LOCAL_RANK": str(rank), "LOCAL_WORLD_SIZE": str(world),
                       "CUDA_VISIBLE_DEVICES": ""})
    run(cfg, out, **kw)
    import torch.distributed as dist

    if dist.is_initialized():
        dist.destroy_process_group()


def failing_worker(rank: int, world: int, port: int, cfg: dict, out: str, mode: str, result_dir: str) -> None:
    """A gloo rank of ``train`` where ONE rank fails in a rank-local part (mode: "load" = rank 1 cannot read the held-out
    rows; "step" = rank 1 runs out of memory in a sequence of step 2; "save" = rank 0 cannot write checkpoint 2):
    records what this rank raised and when, so the test sees every rank end promptly (not at the process group
    timeout)."""
    import time as _t

    os.environ.update({"MASTER_ADDR": "127.0.0.1", "MASTER_PORT": str(port), "RANK": str(rank),
                       "WORLD_SIZE": str(world), "LOCAL_RANK": str(rank), "LOCAL_WORLD_SIZE": str(world),
                       "CUDA_VISIBLE_DEVICES": "", "JUMPSPEC_PG_TIMEOUT_S": "120"})
    from jumpspec.train import jumpspec_step as STEP
    from jumpspec.train import trainer as TR

    if mode == "load" and rank == 1:
        def no_rows(*a, **k):
            raise FileNotFoundError("simulated: the held-out shards are missing on this node")
        TR.fixed_eval_rows = no_rows
    if mode == "step" and rank == 1:
        real, calls = STEP.sequence, {"n": 0}

        def oom(*a, **k):
            calls["n"] += 1
            if calls["n"] > 2:                   # 2 sequences per rank per step: the first one of step 2
                raise torch.cuda.OutOfMemoryError("simulated: out of memory in a sequence")
            return real(*a, **k)
        STEP.sequence = oom
    if mode == "save" and rank == 0:
        real_save = TR.save_checkpoint

        def full(out_, step, *a, **k):
            if step == 2:
                raise OSError(28, "simulated: no space left on device")
            return real_save(out_, step, *a, **k)
        TR.save_checkpoint = full
    t0 = _t.time()
    try:
        run(cfg, out)
        res = {"raised": None}
    except Exception as e:                       # noqa: BLE001 - recorded for the test
        res = {"raised": type(e).__name__, "msg": str(e)}
    res["elapsed"] = _t.time() - t0
    dump(str(Path(result_dir) / f"rank{rank}.json"), res)


def solo_worker_kw(_rank: int, cfg: dict, out: str, kw: dict) -> None:
    """A world-1 ``train(cfg, out, **kw)`` in its own process (no process group)."""
    os.environ.update({"CUDA_VISIBLE_DEVICES": "", "WORLD_SIZE": "1", "RANK": "0"})
    run(cfg, out, **kw)


def dump(path: str, obj) -> None:
    Path(path).write_text(json.dumps(obj))


def write_corpus_manifest(root: Path, steps: int, block: int = 3, max_len: int = 64, seqs: int = 4) -> Path:
    """A minimal corpus600k-style manifest next to ``root/train`` (the trainer's corpus check reads it)."""
    import hashlib

    shards = []
    for f in sorted((root / "train").glob("*.ids.npy")):
        shards.append({"ids": f.name, "ids_sha256": hashlib.sha256(f.read_bytes()).hexdigest()})
    from jumpspec.train.target_pin import PINS

    pins = json.loads(PINS.read_text())
    pf = pins["files"]
    tok = {"revision": pins["revision"],
           "sha256": {n: pf[n]["sha256"] for n in ("tokenizer.json", "vocab.json", "merges.txt")}}
    man = {"script": "jumpspec/train/corpus600k.py", "splits": {"train": {"shards": shards}}, "tokenizer": tok,
           "epoch": {"block": block, "max_len": max_len, "seqs_per_step": seqs, "steps": steps}}
    (root / "manifest.json").write_text(json.dumps(man))
    return root / "manifest.json"
