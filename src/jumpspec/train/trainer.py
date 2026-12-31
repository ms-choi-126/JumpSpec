"""The JumpSpec trainer.

    torchrun --nproc_per_node G -m jumpspec.train.trainer --config CFG.json --out OUT
             [--resume | --resume-from CKPT | --continue-from CKPT] [--stop-after N]

``--resume`` continues from the last checkpoint in OUT, ``--resume-from`` from a given one with the same config, and
``--continue-from`` starts the later epochs from the last checkpoint of the first.

One optimizer step covers ``seqs_per_step`` sequences (32) over all ranks, so the number of GPUs must divide 32
(:mod:`jumpspec.train.batch_plan`). :func:`jumpspec.train.jumpspec_step.sequence` backpropagates loss sums, which are
added into float32 master gradients. These are reduced over the ranks, divided by the number of valid slots of the main
block and clipped at ``grad_clip``. AdamW then updates the masters, and they are copied back into the model. The LoRA B
matrices train at ``lora_plus_ratio`` times the learning rate, the refinement head at ``refine_head_lr``.

The learning rate warms up linearly over ``warmup_steps`` and then follows a cosine to ``min_lr_ratio * lr``. The later
epochs each repeat a cycle (``lr_restart``, written by :func:`epochs_config`). Weights, optimizer state, random states
and normalizers carry over from the first epoch.

Each checkpoint ``OUT/ckpt-NNNNNNNN/`` holds ``adapters.pt`` (:func:`jumpspec.model.jumpspec.save_adapters`) and
``trainer.pt`` (the rest of the training state). The rows and random numbers of a step do not depend on the number of
ranks, so a run can resume on another number of GPUs. With several nodes, OUT must be on a file system that all of them
share. ``metrics.jsonl`` gets one record per step.
"""

from __future__ import annotations

# Arm the worker's death signal before anything heavy is imported (torch takes ~1.5 s): torch elastic starts each
# worker in its own session, so only PR_SET_PDEATHSIG takes it down when the agent (torchrun) dies, and a worker
# whose agent is already gone must not start at all.
import ctypes
import fcntl
import os
import signal
import socket
import sys


def _arm_worker_death_signal() -> None:
    if not sys.platform.startswith("linux"):
        return
    if ctypes.CDLL(None, use_errno=True).prctl(1, int(signal.SIGKILL), 0, 0, 0) != 0:     # PR_SET_PDEATHSIG = 1
        raise OSError(ctypes.get_errno(), "prctl(PR_SET_PDEATHSIG) failed")
    parent = os.getppid()
    try:
        launcher = open(f"/proc/{parent}/cmdline", "rb").read()
    except OSError:
        launcher = b""
    if parent == 1 or not (b"torch.distributed.run" in launcher or b"torchrun" in launcher):
        sys.stderr.write(f"jumpspec trainer worker: parent {parent} is not the torchrun agent (it died, or this is "
                         f"not a torchrun worker): exiting\n")
        os._exit(70)


if __name__ == "__main__" and "TORCHELASTIC_RUN_ID" in os.environ:
    _arm_worker_death_signal()

import argparse
import contextlib
import json
import math
import re
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch import nn

from jumpspec.model.config import TARGET_REVISION
from jumpspec.model.jumpspec import JumpSpec, save_adapters
from jumpspec.model import refinement_head as HEAD
from jumpspec.model.hybrid import HybridLM, load_hybrid
from jumpspec.train import batch_plan as BP
from jumpspec.train import distill_loss as LOSS
from jumpspec.train import jumpspec_step as STEP
from jumpspec.train import environment as ENVIRONMENT
from jumpspec.train import fast as FAST
from jumpspec.train import guard as GUARD
from jumpspec.train import provenance as PROV
from jumpspec.train import target_pin as TP
from jumpspec.train.data import EpochOrder, TrainShards, assign_equal, draw_index, sequence_cost, usable_rows

DEFAULTS: dict = {
    "k": 32, "block": 15, "max_block": 16, "rank": 128, "alpha": 90.50966799187809, "bonus_rank": 64,
    "targets": ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj", "gate_proj",
                "up_proj", "down_proj"],
    "gdn_mode": "scan", "anchors": 512, "seqs_per_step": 32, "max_len": 4096, "mask_chunk": 64,
    "propose_chunk": 128, "verify_chunk": 128,
    "speed_opts": [],                   # jumpspec.train.fast: the same mathematics, faster (default none)
    "guard": None,                      # jumpspec.train.guard: go back and lower the lr when a run diverges (None: off)
    "lr": 3e-4, "warmup_steps": 200, "min_lr_ratio": 0.0, "betas": [0.9, 0.999], "adam_eps": 1e-8,
    "weight_decay": 0.0, "grad_clip": 1.0, "lora_plus_ratio": 16.0, "lr_restart": None,
    "epoch_schedule": None,             # epochs 2-4 only: restart | continual (epochs_config); None: epoch 1, or a
                                        # free lr_restart
    "aux_weight": 1.0, "refine_head_topk": 16, "refine_head_rank": 1024, "refine_head_message": 512,
    "refine_head_readout_init": "pca", "refine_head_lr": 6e-4, "refine_head_loss_weight": 2.262235,
    "refine_head_mass_threshold": 1e-4, "temperature_weights": [0.5, 0.5], "accept_topk": 16,
    "seed": 20260923, "dtype": "bfloat16", "checkpoint_steps": [], "ckpt_every": 250, "keep_last": 3, "eval_every": 1000,
    "eval_rows": 32, "eval_anchors": 64, "print_every": 1, "target_revision": TARGET_REVISION,
    "context_gdn": "auto", "tf32": False, "corpus_check": "corpus600k", "target_check": "pins", "smoke": False,
    "corpus_manifest_sha256": None,     # make_configs writes it
    "dump_grad_steps": [],              # for comparisons: the reduced, normalised flat gradient (before the clip) saved
    "dump_grad_dtype": "float32",       # ... in this dtype
    "peak_probe_len": 0,                # after the last step: one extra fwd/bwd on a row tiled to this length (memory)
    "save_checkpoints": True,           # False (smoke configs only): no checkpoint at all, so no resume
    "evidence_final": False,            # after the last step: OUT/evidence-<step>.pt = masters(step) - masters(0), bf16
}
GRAD_DUMP_DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16}
SMOKE_MAX_STEPS = 100        # a config marked smoke (make_configs: smoke.json only) is a short measurement run
REQUIRED = ("target_snapshot", "train_data", "heldout_data", "steps")
SPEED_KEYS = ("speed_opts", "mask_chunk", "propose_chunk", "verify_chunk")      # how the step is computed, not what
SCHEDULE_KEYS = ("steps", "lr_restart", "epoch_schedule", "checkpoint_steps", "ckpt_every", "keep_last", "eval_every",
                 "print_every", "refine_head_lr", "guard") + SPEED_KEYS
EPOCH_SCHEDULES = ("restart", "continual")     # the first is the default
CONTINUAL_PEAK = 3e-5
DEFAULT_EPOCHS = 3            # epoch2_3.json trains to 3E by default; 4 (4E) by config (make_configs --epochs 4)
MAX_EPOCHS = 4
RESUME_KEYS = ("ckpt_every", "keep_last", "eval_every", "print_every", "guard") + SPEED_KEYS   # may change on a resume
DTYPES = {"bfloat16": torch.bfloat16, "float32": torch.float32, "float64": torch.float64}


# --------------------------------------------------------------------------------------------------
# Config


def validate(cfg: dict) -> dict:
    out = dict(DEFAULTS)
    out.update(cfg)
    cfg = out
    unknown = sorted(set(cfg) - set(DEFAULTS) - set(REQUIRED) - {"name", "comment"})
    if unknown:
        raise ValueError(f"unknown config keys {unknown}")
    missing = [k for k in REQUIRED if k not in cfg]
    if missing:
        raise ValueError(f"missing config keys {missing}")
    LOSS.check_recipe(cfg)
    if cfg["gdn_mode"] not in ("scan", "split"):
        raise ValueError("gdn_mode must be 'scan' or 'split'")
    if cfg["block"] + 1 != cfg["max_block"]:
        raise ValueError("the recipe drafts block = max_block - 1 slots")
    if not 1 <= cfg["block"] <= 15:
        raise ValueError("block must be 1 to 15")
    if missing := sorted(set(DEFAULTS["targets"]) - set(cfg["targets"])):
        raise ValueError(f"targets lacks {missing}: the engines load an adapter on every projection")
    if float(cfg["aux_weight"]) != 1.0:
        raise ValueError("aux_weight must be 1.0")
    for key in ("steps", "warmup_steps", "anchors", "seqs_per_step", "mask_chunk", "max_len", "k", "block", "rank",
                "bonus_rank", "refine_head_topk", "refine_head_rank", "refine_head_message"):
        v = cfg[key]
        if isinstance(v, bool) or not isinstance(v, int) or v < (0 if key == "warmup_steps" else 1):
            raise ValueError(f"{key} must be a positive integer")
    if not FAST.check(cfg["speed_opts"]):
        del cfg["speed_opts"]           # off: not in the saved config
    if GUARD.check(cfg["guard"]) is None:
        del cfg["guard"]                # off: likewise
    if not cfg["grad_clip"] > 0:
        raise ValueError("grad_clip must be > 0")
    if cfg["context_gdn"] not in ("auto", "torch", "triton"):
        raise ValueError("context_gdn must be auto, torch or triton")
    if cfg["corpus_check"] not in ("corpus600k", "none"):
        raise ValueError("corpus_check must be corpus600k or none (tests)")
    if cfg["target_check"] not in TP.MODES:
        raise ValueError(f"target_check must be one of {TP.MODES}")
    if not (isinstance(cfg["dump_grad_steps"], list) and all(isinstance(x, int) for x in cfg["dump_grad_steps"])):
        raise ValueError("dump_grad_steps must be a list of step numbers")
    if isinstance(cfg["peak_probe_len"], bool) or not isinstance(cfg["peak_probe_len"], int) or cfg["peak_probe_len"] < 0:
        raise ValueError("peak_probe_len must be a non-negative integer")
    if not isinstance(cfg["smoke"], bool):
        raise ValueError("smoke must be true or false")
    if cfg["dump_grad_dtype"] not in GRAD_DUMP_DTYPES:
        raise ValueError(f"dump_grad_dtype must be one of {sorted(GRAD_DUMP_DTYPES)}")
    for key in ("save_checkpoints", "evidence_final"):
        if not isinstance(cfg[key], bool):
            raise ValueError(f"{key} must be true or false")
    if not cfg["save_checkpoints"] and not cfg["smoke"]:
        raise ValueError("save_checkpoints false (no checkpoint, no resume) is for smoke configs only")
    if cfg["smoke"] and cfg["steps"] > SMOKE_MAX_STEPS:
        raise ValueError(f"a smoke config runs at most {SMOKE_MAX_STEPS} steps")
    if cfg["target_check"] == "name" and not cfg["smoke"]:
        raise ValueError("target_check 'name' (no pin check) is a smoke-only override: real training needs 'pins'")
    if not isinstance(cfg["tf32"], bool):
        raise ValueError("tf32 must be true or false")
    if cfg["dtype"] not in DTYPES:
        raise ValueError(f"dtype must be one of {sorted(DTYPES)}")
    rs = cfg["lr_restart"]
    if rs is not None:
        need = {"from_step", "cosine_steps", "peak", "warmup", "cycle_steps"}
        if not isinstance(rs, dict) or set(rs) != need:
            raise ValueError(f"lr_restart must have exactly {sorted(need)}")
        f, h, w, c = rs["from_step"], rs["cosine_steps"], rs["warmup"], rs["cycle_steps"]
        if not (cfg["warmup_steps"] < f < cfg["steps"] and f <= h and 0 <= w < c and float(rs["peak"]) > 0):
            raise ValueError("lr_restart needs warmup_steps < from_step < steps, from_step <= cosine_steps, "
                             "0 <= warmup < cycle_steps, peak > 0")
        n, rest = (cfg["steps"] - f) // c, (cfg["steps"] - f) % c
        if rest:
            raise ValueError("cycle_steps must cut steps - from_step into whole cycles")
        ends = [f + j * c for j in range(1, n + 1)]
        if any(x not in cfg["checkpoint_steps"] for x in ends):
            raise ValueError(f"checkpoint_steps must hold every cycle end {ends}")
    es = cfg["epoch_schedule"]
    if es is not None:
        if es not in EPOCH_SCHEDULES:
            raise ValueError(f"epoch_schedule must be one of {EPOCH_SCHEDULES} (or absent)")
        if rs is None:
            raise ValueError(f"epoch_schedule {es} is for epochs 2-4: it needs lr_restart (epochs_config writes both)")
        want = epoch_cycle(cfg, es, rs["from_step"])
        if dict(rs, peak=float(rs["peak"])) != want:
            raise ValueError(f"lr_restart {rs} is not the {es} rule {want} (epochs_config writes it)")
    return cfg


def epoch_cycle(cfg: dict, schedule: str, epoch_steps: int) -> dict:
    """lr_restart of epochs 2.. under ``schedule``: ``restart`` = the epoch-1 schedule again in every epoch (peak lr,
    warmup warmup_steps, cosine to the floor at the epoch end); ``continual`` = peak 3e-5, warmup floor(E / 100)."""
    E = int(epoch_steps)
    full = {**DEFAULTS, **cfg}
    if schedule == "restart":
        peak, warm = float(full["lr"]), int(full["warmup_steps"])
    elif schedule == "continual":
        peak, warm = CONTINUAL_PEAK, E // 100
    else:
        raise ValueError(f"epoch_schedule must be one of {EPOCH_SCHEDULES}, not {schedule!r}")
    return {"from_step": E, "cosine_steps": E, "peak": peak, "warmup": warm, "cycle_steps": E}


def epochs_config(epoch1: dict, epoch_steps: int, epochs: int = DEFAULT_EPOCHS,
                  schedule: str = EPOCH_SCHEDULES[0]) -> dict:
    """Epochs 2 .. ``epochs`` (3 by default, at most 4) from an epoch-1 config: one cycle per epoch
    (:func:`epoch_cycle`; ``restart`` by default), saves at every epoch end, ``epoch_schedule`` recorded. Everything but
    the schedule keys stays as in epoch 1."""
    if isinstance(epochs, bool) or not isinstance(epochs, int) or not 2 <= epochs <= MAX_EPOCHS:
        raise ValueError(f"epochs must be 2..{MAX_EPOCHS}, not {epochs!r}")
    E = int(epoch_steps)
    out = dict(epoch1)
    out["steps"] = epochs * E
    out["epoch_schedule"] = schedule
    out["lr_restart"] = epoch_cycle(epoch1, schedule, E)
    out["checkpoint_steps"] = sorted(set(epoch1.get("checkpoint_steps", [])) | {j * E for j in range(1, epochs + 1)})
    return out


def continual_config(epoch1: dict, epoch_steps: int, epochs: int = 4, peak: float = CONTINUAL_PEAK) -> dict:
    """The continual cycle with a free ``peak`` and no ``epoch_schedule`` record (tests)."""
    E = int(epoch_steps)
    out = dict(epoch1)
    out["steps"] = epochs * E
    out["lr_restart"] = {"from_step": E, "cosine_steps": E, "peak": peak, "warmup": E // 100, "cycle_steps": E}
    out["checkpoint_steps"] = sorted(set(epoch1.get("checkpoint_steps", [])) | {j * E for j in range(1, epochs + 1)})
    return out


def lr_at(step: int, cfg: dict) -> float:
    rs = cfg.get("lr_restart")
    if rs is not None and step > rs["from_step"]:
        v = (step - rs["from_step"] - 1) % rs["cycle_steps"] + 1
        peak, warm, cyc = float(rs["peak"]), rs["warmup"], rs["cycle_steps"]
        if v <= warm:
            return peak * v / warm
        floor = cfg["min_lr_ratio"] * cfg["lr"]
        frac = min(1.0, (v - warm) / max(1, cyc - warm))
        return floor + (peak - floor) * 0.5 * (1.0 + math.cos(math.pi * frac))
    total = cfg["steps"] if rs is None else rs["cosine_steps"]
    lr, warm = cfg["lr"], cfg["warmup_steps"]
    if step <= warm:
        return lr * step / warm
    frac = min(1.0, (step - warm) / max(1, total - warm))
    floor = cfg["min_lr_ratio"] * lr
    return floor + (lr - floor) * 0.5 * (1.0 + math.cos(math.pi * frac))


# --------------------------------------------------------------------------------------------------
# Master weights and optimizer groups


class Masters:
    """Float32 (or wider) master copies of the trainable tensors and their gradients."""

    def __init__(self, named: dict[str, nn.Parameter]) -> None:
        self.names = list(named)
        self.params = [named[n] for n in self.names]
        self.tensors = [nn.Parameter(p.detach().to(torch.promote_types(p.dtype, torch.float32)).clone())
                        for p in self.params]
        for m in self.tensors:
            m.grad = torch.zeros_like(m)

    def accumulate(self) -> None:
        pairs = [(p, m) for p, m in zip(self.params, self.tensors) if p.grad is not None]
        if pairs:
            torch._foreach_add_([m.grad for _, m in pairs], [p.grad.to(m.dtype) for p, m in pairs])
            for p, _ in pairs:
                p.grad = None

    def zero_grad(self) -> None:
        for m in self.tensors:
            m.grad.zero_()

    def flat_grad(self) -> torch.Tensor:
        return torch.cat([m.grad.reshape(-1) for m in self.tensors])

    def set_flat_grad(self, flat: torch.Tensor) -> None:
        i = 0
        for m in self.tensors:
            m.grad.copy_(flat[i:i + m.numel()].view_as(m))
            i += m.numel()

    @torch.no_grad()
    def write_back(self) -> None:
        for p, m in zip(self.params, self.tensors):
            p.copy_(m)

    def state_dict(self) -> dict:
        return {n: m.detach().cpu().clone() for n, m in zip(self.names, self.tensors)}

    def load_state_dict(self, state: dict) -> None:
        if list(state) != self.names:
            raise KeyError("checkpoint masters do not name this model's trainable tensors in order")
        with torch.no_grad():
            for n, m in zip(self.names, self.tensors):
                if tuple(state[n].shape) != tuple(m.shape) or state[n].dtype != m.dtype:
                    raise ValueError(f"{n}: saved {tuple(state[n].shape)} {state[n].dtype}")
                m.copy_(state[n].to(m.device))
        self.write_back()


def optimizer_groups(masters: Masters, cfg: dict) -> list[dict]:
    """Three groups with their multiple of the learning rate, each in the masters' order: the LoRA B matrices (the
    bonus-token projection's too) at lora_plus_ratio, the refinement head at refine_head_lr / lr, the rest at 1."""
    is_r = [n.startswith("refine_head.") for n in masters.names]
    is_b = [n.endswith("lora_b") and not r for n, r in zip(masters.names, is_r)]
    T = masters.tensors
    groups = [{"params": [m for m, b, r in zip(T, is_b, is_r) if not b and not r], "lr_mult": 1.0},
              {"params": [m for m, b in zip(T, is_b) if b], "lr_mult": float(cfg["lora_plus_ratio"])}]
    if any(is_r):
        groups.append({"params": [m for m, r in zip(T, is_r) if r],
                       "lr_mult": float(cfg["refine_head_lr"]) / float(cfg["lr"])})
    return groups


def set_lr(opt, cfg: dict, step: int, scale: float = 1.0) -> float:
    """lr of every group for ``step`` (lr_at x the group's multiplier x the guard's factor)."""
    lr = lr_at(step, cfg) * scale
    for g in opt.param_groups:
        g["lr"] = lr * g["lr_mult"]
    return lr


# --------------------------------------------------------------------------------------------------
# Model and distributed helpers


def check_snapshot_revision(snap: Path, revision: str) -> None:
    """An HF hub snapshot directory is named by its commit, which must be the target's revision (the file-by-file
    check is :func:`jumpspec.train.target_pin.check`, run before the load)."""
    TP.check_name(snap, revision)


def refine_head_state_of(ckpt: Path) -> dict | None:
    """The refinement head in ``ckpt/adapters.pt``, for :func:`build_model`: a resumed run uses the saved basis and does
    not compute it again."""
    state = torch.load(Path(ckpt) / "adapters.pt", map_location="cpu", weights_only=True)
    if "refine_head" not in state:
        return None
    meta = state["meta"]
    return {"state": state["refine_head"], "meta": {k: meta[k] for k in HEAD.META_KEYS}}


def build_model(cfg: dict, device, target: HybridLM | None = None, refine_head_state: dict | None = None) -> JumpSpec:
    if target is None:
        snap = Path(cfg["target_snapshot"])
        check_snapshot_revision(snap, cfg["target_revision"])
        target = load_hybrid(snap, dtype=DTYPES[cfg["dtype"]], device=device)
    return JumpSpec(target, k=cfg["k"], block=cfg["block"], max_block=cfg["max_block"], rank=cfg["rank"],
                  alpha=cfg["alpha"], bonus_rank=cfg["bonus_rank"], targets=cfg["targets"], seed=cfg["seed"],
                  gdn_mode=cfg["gdn_mode"],
                  refine_head=dict(rank=cfg["refine_head_rank"], message=cfg["refine_head_message"],
                                   topk=cfg["refine_head_topk"], readout_init=cfg["refine_head_readout_init"]),
                  refine_head_state=refine_head_state)


def context_backend(cfg: dict, device):
    """The context pass's GDN scan: the vendored fla chunk kernel ("triton", the default on a GPU) or the torch block
    form. Both give the same reads and boundary states (tests/test_fla_interpret.py)."""
    return _triton() if ENVIRONMENT.gdn_backend(cfg["context_gdn"], device) == "triton" else None


def _triton():
    from jumpspec.model.gdn_triton import TritonGDN

    return TritonGDN()


def init_distributed() -> tuple[int, int, bool, torch.device]:
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    if torch.cuda.is_available() and os.environ.get("CUDA_VISIBLE_DEVICES", None) != "":
        local = int(os.environ.get("LOCAL_RANK", "0"))
        torch.cuda.set_device(local)
        device, backend = torch.device("cuda", local), "nccl"
    else:
        device, backend = torch.device("cpu"), "gloo"
    on = world > 1
    if on and not dist.is_initialized():
        dist.init_process_group(backend, timeout=timedelta(seconds=pg_timeout_s()))
    return rank, world, on, device


def pg_timeout_s() -> int:
    """The process group's collective timeout (JUMPSPEC_PG_TIMEOUT_S, default 3600 s; torch's own default is 600 s):
    long enough for 32 ranks loading the target from a shared filesystem and for the slowest checkpoint write, short
    enough that a rank stuck outside the guarded parts (see rank_local) ends the run within the hour."""
    v = int(os.environ.get("JUMPSPEC_PG_TIMEOUT_S", "3600"))
    if v < 60:
        raise ValueError(f"JUMPSPEC_PG_TIMEOUT_S={v}: at least 60 s")
    return v


def agree_ok(err: BaseException | None, what: str, on: bool, device) -> None:
    """After a rank-local part: every rank learns (one MAX all-reduce, also a barrier) whether any rank failed in it,
    and all of them raise together (the failed rank its own error), so no rank waits in a later collective for the
    process group timeout. Without a process group it just re-raises ``err``."""
    if on:
        f = torch.tensor([0 if err is None else 1], dtype=torch.int64, device=device)
        dist.all_reduce(f, op=dist.ReduceOp.MAX)
        if int(f.item()) and err is None:
            raise RuntimeError(f"another rank failed during {what} (its error is in its log): this rank stops too")
    if err is not None:
        raise err


@contextlib.contextmanager
def rank_local(what: str, on: bool, device):
    """A block with no collectives in it whose failure on one rank (a missing snapshot or shard on one node, an OOM
    while loading, a full disk) is made everyone's at its end (agree_ok)."""
    err = None
    try:
        yield
    except Exception as e:          # noqa: BLE001 - re-raised below, on this rank, after the other ranks know
        err = e
    agree_ok(err, what, on, device)


def all_reduce(t: torch.Tensor, on: bool, op=None) -> torch.Tensor:
    if on:
        dist.all_reduce(t, op=dist.ReduceOp.SUM if op is None else op)
    return t


def step_rows(order: EpochOrder, step: int, S: int) -> list[int]:
    """The rows of global step ``step``, by sequence index k (a pure function of seed and step: no world size)."""
    return [order.row(draw_index(step, k, S)) for k in range(S)]


def sequence_indices(shards: TrainShards, order: EpochOrder, step: int, cfg: dict, rank: int, world: int) -> list[int]:
    """This rank's sequence indices k of the step: exactly seqs_per_step / world of them (the batch plan)."""
    S = cfg["seqs_per_step"]
    if world == 1:
        return list(range(S))
    costs = []
    for row in step_rows(order, step, S):
        costs.append(sequence_cost(int(shards.length[row]), int(shards.prompt_len[row]), cfg["max_len"],
                                   cfg["block"], cfg["anchors"], cfg["mask_chunk"]))
    return assign_equal(costs, world)[rank]


def local_world_size(world: int) -> int:
    """Ranks on this node (torchrun's LOCAL_WORLD_SIZE; the world size when it is unset, i.e. one node)."""
    return int(os.environ.get("LOCAL_WORLD_SIZE", world))


def _digest_i64(text: str) -> list[int]:
    import hashlib

    h = hashlib.sha256(text.encode()).digest()
    return [int.from_bytes(h[i:i + 8], "little", signed=True) for i in range(0, 32, 8)]


def same_on_all_ranks(text: str, on: bool, device) -> bool:
    """True when every rank passed the same ``text`` (its sha256 compared by an all-reduce MIN and MAX)."""
    if not on:
        return True
    d = torch.tensor(_digest_i64(text), dtype=torch.int64, device=device)
    lo, hi = d.clone(), d.clone()
    dist.all_reduce(lo, op=dist.ReduceOp.MIN)
    dist.all_reduce(hi, op=dist.ReduceOp.MAX)
    return bool(torch.equal(lo, hi))


def raise_everywhere(bad: bool, msg: str, on: bool, device, exc=RuntimeError) -> None:
    """An error that every rank raises together, so that no rank waits in a collective when only some see it."""
    if on:
        f = torch.tensor([1 if bad else 0], dtype=torch.int64, device=device)
        dist.all_reduce(f, op=dist.ReduceOp.MAX)
        if int(f.item()) and not bad:
            e = exc("another rank stopped (its message is in its log)")
            e.jumpspec_input_error = True
            raise e
    if bad:
        e = exc(msg)
        e.jumpspec_input_error = True
        raise e


# "Before the first step" = _PHASE["loop"] False: a bad config or input ends with rc 2, a failure with rc 1.
_PHASE = {"loop": False}


def is_input_error(e: BaseException) -> bool:
    """Bad input or setup found before training (config, batch plan, OUT, checkpoint, corpus, snapshot), as
    opposed to a failure (OOM, NCCL, a crash): not worth an automatic retry."""
    return bool(getattr(e, "jumpspec_input_error", False)) or isinstance(e, (ValueError, FileExistsError,
                                                                         FileNotFoundError))


def rng_text(data_rng) -> str:
    return json.dumps(data_rng.bit_generator.state, sort_keys=True, default=str)


def replicas_agree(masters: "Masters", on: bool) -> bool:
    """The masters are the same on every rank (per tensor: float64 sum and sum of squares, all-reduced MIN vs MAX)."""
    if not on:
        return True
    with torch.no_grad():
        v = torch.stack([torch.stack([m.detach().double().sum(), m.detach().double().square().sum()])
                         for m in masters.tensors]).reshape(-1)
    lo, hi = v.clone(), v.clone()
    dist.all_reduce(lo, op=dist.ReduceOp.MIN)
    dist.all_reduce(hi, op=dist.ReduceOp.MAX)
    return bool(torch.equal(lo, hi))


def shared_fs_probe(out: Path, rank: int, on: bool, device) -> None:
    """Every rank must see OUT as rank 0 writes it (rank 0 alone writes checkpoints, every rank reads them on resume):
    rank 0 writes a random token into OUT, every rank reads it back."""
    if not on:
        return
    import secrets

    tok = torch.tensor([secrets.randbits(62) if rank == 0 else 0], dtype=torch.int64, device=device)
    dist.broadcast(tok, 0)
    probe = out / f".fsprobe-{int(tok.item()):016x}"
    werr = ""
    if rank == 0:
        try:
            probe.write_text(str(int(tok.item())))
            _fsync(probe)
        except OSError as e:
            werr = f"rank 0 cannot write {probe}: {e}"
    raise_everywhere(bool(werr), werr, on, device)
    try:
        ok = probe.read_text() == str(int(tok.item()))
    except OSError:
        ok = False
    bad = torch.tensor([0 if ok else 1], dtype=torch.int64, device=device)
    dist.all_reduce(bad)
    dist.barrier()
    if rank == 0:
        probe.unlink(missing_ok=True)
    if int(bad.item()):
        raise RuntimeError(f"{int(bad.item())} rank(s) cannot read {out} as rank 0 wrote it: OUT must be on a filesystem "
                           f"that every node shares (checkpoints are written by rank 0 and read by every rank)")


# --------------------------------------------------------------------------------------------------
# Checkpoints


STOP_NOW, STOP_AT_CKPT = 1, 2


def stop_request(path: Path) -> int:
    """The safe-stop request in ``path`` (--stop-file): 0 none; STOP_AT_CKPT if the file says
    ``ckpt`` (stop at the next scheduled checkpoint); STOP_NOW otherwise (checkpoint at the end of the current step,
    then stop). Either way no finished step is lost and ``--resume`` continues bit-identically."""
    try:
        text = path.read_text().strip().lower()
    except FileNotFoundError:
        return 0
    return STOP_AT_CKPT if text == "ckpt" else STOP_NOW


def latest_ckpt(out: Path) -> Path | None:
    c = GUARD.checkpoints(out)
    return c[-1] if c else None


def save_checkpoint(out: Path, step: int, model: JumpSpec, masters: Masters, opt, data_rng, cfg: dict, device,
                    norm_state: dict, aux_norm_state: dict, corpus_sha256: str | None = None,
                    run_record: dict | None = None, layout: dict | None = None, guard: dict | None = None,
                    off_schedule: bool = False) -> Path:
    """``layout``: the world size and batch plan of the run that writes it (information: any world size that splits
    the global batch resumes it)."""
    d = out / f"ckpt-{step:08d}"
    if d.exists():
        raise FileExistsError(f"{d} exists")
    tmp = Path(str(d) + ".tmp")
    tmp.mkdir(parents=True, exist_ok=True)
    if layout is not None:          # the world record (one segment per start / resume), inside the atomic rename
        (tmp / "world.json").write_text(json.dumps(world_record(layout), indent=1))
    # the export reads its provenance from adapters.pt (an epoch2_3 dir has no manifest.json of its own)
    save_adapters(model, tmp / "adapters.pt", extra={"config": cfg, "step": step, "corpus_manifest_sha256": corpus_sha256,
                                                     "run": run_record, **({"guard": guard["record"]} if guard else {})})
    torch.save({"step": step, "config": cfg, "masters": masters.state_dict(), "optimizer": opt.state_dict(),
                "data_rng": data_rng.bit_generator.state, "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                "norm_state": norm_state, "aux_norm_state": aux_norm_state, "corpus_sha256": corpus_sha256,
                **({"layout": layout} if layout is not None else {}),
                **({"guard": guard} if guard is not None else {})}, tmp / "trainer.pt")
    if off_schedule:
        (tmp / GUARD.OFF_SCHEDULE).touch()
    for f in [tmp / "adapters.pt", tmp / "trainer.pt"] + ([tmp / "world.json"] if layout is not None else []) + [tmp]:
        _fsync(f)
    tmp.rename(d)
    _fsync(out)
    return d


def world_record(layout: dict) -> dict:
    """``world.json`` of a checkpoint: the world that wrote it and every segment of the run so far (from_step ..
    to_step, nodes, world size, GPU name): a resume on another world size is a new segment."""
    return {"nodes": layout["nnodes"], "gpus_per_node": layout["local_world_size"], "world_size": layout["world_size"],
            "gpu_name": layout.get("gpu_name"), "global_batch": layout["batch_plan"]["global_batch"],
            "batch_plan": layout["batch_plan"], "segments": layout.get("segments", [])}


def _fsync(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def prune_checkpoints(out: Path, cfg: dict) -> list[str]:
    """Keep the newest ``keep_last`` checkpoints plus every ``checkpoint_steps`` one (epoch ends: never deleted). One that
    only a stop wrote does not count, and goes once the run has saved a later one."""
    keep = int(cfg["keep_last"])
    if keep <= 0:
        return []
    protected = {f"ckpt-{s:08d}" for s in cfg["checkpoint_steps"]}
    done = GUARD.checkpoints(out)
    on = [p for p in done if not (p / GUARD.OFF_SCHEDULE).exists()]
    old = [p for p in on if p.name not in protected][:-keep] + [p for p in done if p not in on and on and p < on[-1]]
    import shutil

    # renamed first: a kill while it is deleted must not leave half a checkpoint under its name
    for p in old:
        p.rename(p.with_name(f"deleting-{p.name}"))
    for p in out.glob("deleting-ckpt-*"):           # also what such a kill left, but no other folder
        if re.fullmatch(r"deleting-ckpt-\d{8}", p.name):
            shutil.rmtree(p)
    return [p.name for p in old]


def config_diff(a: dict, b: dict, allowed=()) -> list[str]:
    return [k for k in sorted(set(a) | set(b))
            if k not in allowed and k not in ("name", "comment") and a.get(k) != b.get(k)]


def load_trainer_state(path: Path, cfg: dict, masters: Masters, opt, data_rng, device, *, continuing: bool,
                       corpus_sha256: str | None = None):
    state = torch.load(path / "trainer.pt", map_location="cpu", weights_only=False)
    saved = state.get("corpus_sha256")
    if saved is not None and corpus_sha256 is not None and saved != corpus_sha256:
        raise ValueError(f"{path}: trained on corpus manifest {saved[:12]}, train_data now has {corpus_sha256[:12]} "
                         f"(another corpus)")
    diff = config_diff(state["config"], cfg, SCHEDULE_KEYS if continuing else RESUME_KEYS)
    if diff:
        raise ValueError(f"{path}: config differs in {diff}"
                         + (" (only the schedule keys may change when continuing)" if continuing else ""))
    if continuing:
        rs = cfg.get("lr_restart")
        if rs is None or rs["from_step"] != int(state["step"]):
            raise ValueError(f"continuing from step {state['step']} needs lr_restart.from_step = that step")
    masters.load_state_dict({k: v.to(device) for k, v in state["masters"].items()})
    opt.load_state_dict(state["optimizer"])
    if continuing:   # the group multipliers are the new config's (refinement head: refine_head_lr / lr)
        for g, new in zip(opt.param_groups, optimizer_groups(masters, cfg)):
            g["lr_mult"] = new["lr_mult"]
    data_rng.bit_generator.state = state["data_rng"]
    torch.set_rng_state(state["torch_rng"])
    if state["cuda_rng"] is not None and device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda_rng"], device)
    return int(state["step"]), state["norm_state"], state["aux_norm_state"], state.get("layout"), state.get("guard")


# --------------------------------------------------------------------------------------------------
# Eval and records


def fixed_eval_rows(heldout: TrainShards, cfg: dict) -> list[int]:
    rows = usable_rows(heldout, cfg["max_len"], cfg["block"])
    pick = np.random.default_rng([0xE7A1, int(cfg["seed"])]).permutation(len(rows))[: cfg["eval_rows"]]
    return sorted(int(rows[i]) for i in pick)


def round_record(counters: np.ndarray, block: int) -> dict:
    rounds, starts = float(counters[0]), float(counters[1])
    return {"rounds": int(rounds), "start_rounds": int(starts), "mean_a": float(counters[2]) / rounds if rounds else None,
            "a_hist": [int(x) for x in counters[4:4 + block + 1]]}


@torch.no_grad()
def evaluate(model: JumpSpec, cfg: dict, heldout: TrainShards, rows: list[int], rank: int, world: int, on: bool,
             rho, aux_rho) -> dict:
    """Main block statistics (no grad) on fixed heldout rows, ``eval_anchors`` anchors each (fixed seeds)."""
    sc = STEP.StepConfig.from_cfg({**cfg, "anchors": cfg["eval_anchors"]})
    dev = model.target.device
    stats, rounds = LOSS.BlockStats.zeros(cfg["block"], dev), np.zeros(STEP.N_ROUND)
    for j, r in enumerate(rows):
        if j % world != rank:
            continue
        ids, P = heldout.get(r)
        o = STEP.sequence(model, ids[: cfg["max_len"]], P, np.random.default_rng([0xE7A2, int(cfg["seed"]), r]), sc,
                        rho, aux_rho, grad=False, gdn_backend=context_backend(cfg, dev))
        stats, rounds = stats + o.stats, rounds + o.rounds
    vec = all_reduce(torch.cat([stats.vector(), torch.as_tensor(rounds, dtype=torch.float64, device=dev)]), on)
    st = LOSS.BlockStats.from_vector(vec[: -STEP.N_ROUND])
    return {"event": "eval", **LOSS.summarize(st), "rounds": round_record(vec[-STEP.N_ROUND:].cpu().numpy(), cfg["block"])}


START_ONLY_EVENTS = ("gdn_backend",)    # logged at every start before any step; not evidence of a trained run


class Log:
    def __init__(self, out: Path, lead: bool) -> None:
        self.path, self.lead = out / "metrics.jsonl", lead

    def holds_run(self) -> bool:
        """True when an earlier start logged anything beyond start-up records (a fresh start writes the
        gdn_backend record before the "already holds a run" check, so that record alone is not a run)."""
        if not self.path.exists():
            return False
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                ev = json.loads(line).get("event")
            except ValueError:
                return True                     # unreadable: count it as a run
            if ev not in START_ONLY_EVENTS:
                return True
        return False

    def has_eval(self, step: int) -> bool:
        """Was the held-out evaluation of ``step`` logged after the last time the step was trained?"""
        done = False
        for line in self.path.read_text(encoding="utf-8").splitlines() if self.path.exists() else ():
            try:
                rec = json.loads(line)
            except ValueError:                      # a line cut off by the interruption
                continue
            if rec.get("step") == step and rec.get("event") in ("train", "eval"):
                done = rec["event"] == "eval"
        return done

    def write(self, rec: dict) -> None:
        if self.lead:
            with open(self.path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")


# --------------------------------------------------------------------------------------------------
# The loop


def train(cfg: dict, out: Path, *, resume: bool = False, continue_from: Path | None = None,
          stop_after: int | None = None, target: HybridLM | None = None, quiet: bool = False,
          stop_file: Path | None = None, resume_from: Path | None = None) -> dict:
    _PHASE["loop"] = False
    cfg = validate(cfg)
    if sum(x is not None and x is not False for x in (resume or None, continue_from, resume_from)) > 1:
        raise ValueError("resume, resume_from and continue_from are exclusive")
    # before the rendezvous and the model load, so that a wrong number of GPUs stops the run at once
    bplan = BP.plan_from_env(cfg["seqs_per_step"], int(os.environ.get("WORLD_SIZE", "1")))
    rank, world, on, device = init_distributed()
    local_world = local_world_size(world)
    raise_everywhere(world % local_world != 0,
                     f"WORLD_SIZE {world} is not a multiple of LOCAL_WORLD_SIZE {local_world} (unequal nodes)", on,
                     device, ValueError)
    # rank-local parts sit in rank_local blocks (no collectives inside): a failure on one rank or node ends every rank
    # at the block's end instead of leaving the others in a collective until the process group timeout
    with rank_local("the start checks", on, device):
        if target is None and os.environ.get("JUMPSPEC_TEST_MODE") != "1":
            for key in ("corpus_check", "target_check"):        # "none" is for the tests (tiny models) only
                if cfg[key] == "none":
                    raise ValueError(f"{key} 'none' is accepted only in the tests (JUMPSPEC_TEST_MODE=1)")
        if device.type != "cuda" and target is None and os.environ.get("JUMPSPEC_ALLOW_CPU") != "1":
            raise RuntimeError("no CUDA device (JUMPSPEC_ALLOW_CPU=1 allows the CPU, for tests)")
        if device.type == "cuda" and (forced := ENVIRONMENT.forced_precision()):
            raise RuntimeError(f"unset {', '.join(forced)}: it lowers the precision of the GDN recurrence")
    found = ENVIRONMENT.versions()
    if rank == 0 and device.type == "cuda" and (other := ENVIRONMENT.differences(found)):
        print(f"WARNING: {'; '.join(other)}", file=sys.stderr, flush=True)
    if rank == 0 and cfg["gdn_mode"] != "scan":
        print(f"WARNING: gdn_mode {cfg['gdn_mode']} cannot be exported: the servers need scan", file=sys.stderr, flush=True)
    S, block = cfg["seqs_per_step"], cfg["block"]
    lead = rank == 0
    with rank_local("the batch plan check and OUT", on, device):
        if bplan.world != world or bplan.micro * bplan.accum * world != S:
            raise RuntimeError(f"batch plan {bplan.as_dict()} does not match world {world} and seqs_per_step {S}")
        out.mkdir(parents=True, exist_ok=True)
    shared_fs_probe(out, rank, on, device)
    with rank_local("completing an interrupted rollback", on, device):      # before any rank looks for a checkpoint
        if lead:
            GUARD.finish(out)
    with rank_local("opening the log and finding the checkpoint", on, device):
        log = Log(out, lead)
        prior_run = log.holds_run()             # judged BEFORE this start writes anything
        src = latest_ckpt(out) if resume else (resume_from if resume_from is not None else continue_from)
        kept = GUARD.read(out) if cfg.get("guard") else None
        again = GUARD.restart(out, kept, src) if latest_ckpt(out) is None and (resume or src is not None) else None
        if again is not None and not (again[0] / "trainer.pt").exists():
            raise FileNotFoundError(f"{out} has no checkpoint yet and goes on from {again[0]}, which is not there")
        if resume and src is None and again is None:
            raise FileNotFoundError(f"--resume: no checkpoint under {out}")
    if resume_from is not None:
        raise_everywhere(not (Path(resume_from) / "trainer.pt").exists(),
                         f"--resume-from {resume_from}: no trainer.pt", on, device, FileNotFoundError)
        holds_another = lead and latest_ckpt(out) is not None and latest_ckpt(out).resolve() != Path(resume_from).resolve()
        raise_everywhere(bool(holds_another), f"{out} already holds checkpoints of its own: use --resume, or a new OUT for "
                                              f"--resume-from {resume_from}", on, device, FileExistsError)
        resume = True                               # a plain resume (same config), from that checkpoint
    if continue_from is not None:
        raise_everywhere(lead and latest_ckpt(out) is not None, f"{out} already holds checkpoints: use --resume", on,
                         device, FileExistsError)
    if again is not None:                           # stopped before its first checkpoint in OUT
        src, resume = again[0], not again[1]
    guard = GUARD.Guard(cfg["guard"], cfg["grad_clip"]) if cfg.get("guard") else None
    with rank_local("reading the guard record", on, device):
        beside = GUARD.read(Path(src).parent) if guard is not None and src is not None else None
        guard_rec = GUARD.fresh()
    # every rank must start the same run: same source, config, plan, stop settings (a per-node mismatch would leave
    # ranks in different collectives later)
    start_key = json.dumps({"resume": bool(resume), "src": str(src), "cfg": cfg, "stop_after": stop_after,
                            "stop_file": stop_file is not None, "plan": bplan.as_dict(), "guard": [kept, beside]},
                           sort_keys=True, default=str)
    if not same_on_all_ranks(start_key, on, device):
        raise RuntimeError(f"the ranks disagree on the run to start (source {src}, config, --stop-after, --stop-file or "
                           f"batch plan differ between nodes): every node must get the same OUT, config and arguments")
    layout = {"world_size": world, "local_world_size": local_world, "nnodes": world // local_world,
              "batch_plan": bplan.as_dict(),
              "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"}
    with rank_local("checking the corpus and the target snapshot, loading the model and the data", on, device):
        corpus_man = PROV.corpus_manifest(cfg)
        if corpus_man is not None and corpus_man.get("smoke_only") and not cfg["smoke"]:
            raise ValueError(f"{PROV.manifest_path(cfg)} is a corpus for short tests: only a smoke config can train on it")
        PROV.verify_corpus(cfg, ids=False)                  # changed since make_configs checked every file?
        corpus_sha = PROV.corpus_sha256(cfg)
        tok_rec = PROV.tokenizer_check(cfg)
        if corpus_man is not None and cfg["corpus_manifest_sha256"] != corpus_sha:
            raise ValueError(f"config corpus_manifest_sha256 {str(cfg['corpus_manifest_sha256'])[:12]} != the corpus "
                             f"manifest of train_data {corpus_sha[:12]}: a stale config or another corpus (re-run "
                             f"configs)")
        target_rec = TP.check(cfg) if target is None else {"mode": "in-memory target (tests)"}
        model = build_model(cfg, device, target, refine_head_state=refine_head_state_of(Path(src)) if src is not None else None)
        masters = Masters(model.trainable())
        opt = torch.optim.AdamW(optimizer_groups(masters, cfg), lr=cfg["lr"], betas=tuple(cfg["betas"]),
                                eps=cfg["adam_eps"], weight_decay=cfg["weight_decay"])
        shards = TrainShards(cfg["train_data"], ns=block)
        order = EpochOrder(shards, cfg["max_len"], block, cfg["seed"])
        run_rec = PROV.run_record(device) if lead else None
        if run_rec is not None:
            run_rec["target_check"] = target_rec
            run_rec["tokenizer_check"] = tok_rec
            run_rec["smoke"] = cfg["smoke"]
            run_rec["corpus_smoke_only"] = bool(corpus_man and corpus_man.get("smoke_only"))
        PROV.check_epoch(corpus_man, len(order) // S, cfg)
        heldout = TrainShards(cfg["heldout_data"], ns=block)
        eval_rows = fixed_eval_rows(heldout, cfg)
    if on:   # every rank starts from rank 0's tensors and refinement head codes (in place: the optimizer holds the same tensors)
        for m in masters.tensors:
            dist.broadcast(m.data, 0)
        masters.write_back()
        if model.refine_head is not None:
            dist.broadcast(model.refine_head.codes, 0)
    data_rng = np.random.default_rng(cfg["seed"])
    norm_state, aux_norm_state = LOSS.initial_norm_state(), LOSS.initial_norm_state()
    start, saved_layout, guard_seen = 0, None, None
    with rank_local("loading the checkpoint" if src is not None else "writing the run manifest", on, device):
        if src is not None:
            start, norm_state, aux_norm_state, saved_layout, guard_seen = load_trainer_state(
                Path(src), cfg, masters, opt, data_rng, device, continuing=not resume, corpus_sha256=corpus_sha)
            if guard is not None:
                guard_rec = GUARD.record(out, src, start, kept, (guard_seen or {}).get("record"), beside,
                                         again is not None)
                if again is None and Path(src).resolve().parent != out.resolve():
                    guard_rec["start"] = GUARD.start_of(src, out, next_epoch=not resume)
                    guard_rec["rollbacks"] = [{k: v for k, v in r.items() if k != "from"} for r in guard_rec["rollbacks"]]
        elif lead:
            if prior_run:
                if any(out.glob("*ckpt-*[0-9]")):
                    raise FileExistsError(f"{out} already holds a run; pass --resume or a new --out")
                log.write({"event": "restart", "step": 0, "reason": "the earlier start saved no checkpoint"})
            if (out / GUARD.FILE).exists():         # of an earlier start: this run is new
                GUARD.save(out, guard_rec)
            (out / "manifest.json").write_text(json.dumps({
                "config": cfg, "argv": sys.argv, "world_size": world, "layout": layout, "torch": torch.__version__,
                "device": str(device),
                "usable_rows": len(order), "steps_per_epoch": len(order) // S, "trainable_tensors": len(masters.names),
                "trainable_parameters": int(sum(m.numel() for m in masters.tensors)),
                "corpus_manifest_sha256": corpus_sha, "run": run_rec}, indent=1))
    if guard is not None:
        done = [guard_rec["lr_scale"], *([r["alarm_step"], r["to_step"]] for r in guard_rec["rollbacks"])]
        if not same_on_all_ranks(json.dumps(done), on, device):
            raise RuntimeError(f"{src}: the ranks read different guard records")
        with rank_local("writing the guard record", on, device):    # only now: no rank reads it any more
            if lead and src is not None:
                GUARD.save(out, guard_rec)
        if resume and guard_seen is not None:
            guard.restore(guard_seen)
        back = guard_rec["rollbacks"][-1] if guard_rec["rollbacks"] else {}
        if back.get("to_step") == start and "best" in back:      # stopped right after a rollback to this checkpoint
            guard.restore({"best": back["best"], "loss": [], "gnorm": []})
    if src is not None:
        segments = [dict(s) for s in (saved_layout or {}).get("segments", [])]
        if not (same_on_all_ranks(rng_text(data_rng), on, device) and replicas_agree(masters, on)):
            raise RuntimeError(f"{src}: the ranks loaded different states (data RNG or masters)")
        log.write({"event": "resume" if resume else "continue", "step": start, "from": Path(src).name,
                   "world_size": world, "saved_world_size": (saved_layout or {}).get("world_size"),
                   "batch_plan": bplan.as_dict(), "saved_batch_plan": (saved_layout or {}).get("batch_plan"),
                   "lr_next": lr_at(start + 1, cfg) * guard_rec["lr_scale"], "speed": {k: cfg.get(k) for k in SPEED_KEYS}})
    else:
        segments = []
    segments.append({"from_step": start + 1, "to_step": start, "nodes": layout["nnodes"], "world_size": world,
                     "gpus_per_node": local_world, "gpu_name": layout["gpu_name"]})
    layout["segments"] = segments                # the last one's to_step moves with every checkpoint
    if src is not None and not cfg["save_checkpoints"]:
        raise ValueError("this config saves no checkpoints: it cannot resume or continue")
    init_masters = None
    if cfg["evidence_final"] and start != 0:
        raise ValueError("evidence_final needs a run from step 0")
    if cfg["evidence_final"] and lead:          # the update is taken against the weights at step 0 (host copy)
        init_masters = [m.detach().to("cpu", copy=True) for m in masters.tensors]
    sc = STEP.StepConfig.from_cfg(cfg)
    FAST.use(cfg.get("speed_opts", ()))
    gdn_backend = context_backend(cfg, device)
    if device.type == "cuda":   # fp32 matmuls of the branch attention / GDN capture on TF32 tensor cores (opt-in)
        torch.backends.cuda.matmul.allow_tf32 = bool(cfg["tf32"])
    last = cfg["steps"] if stop_after is None else min(cfg["steps"], stop_after)
    record: dict = {}
    t_start = time.time()
    nsum = LOSS.N_SUMS
    _PHASE["loop"] = True

    def eval_due(at: int) -> bool:
        return at % cfg["eval_every"] == 0 or at in cfg["checkpoint_steps"] or at == cfg["steps"]

    def eval_and_log(at: int) -> None:
        with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):       # eval leaves RNG as is
            log.write({**evaluate(model, cfg, heldout, eval_rows, rank, world, on, LOSS.norm_used(norm_state),
                                  LOSS.norm_used(aux_norm_state)), "step": at})

    if resume and start and eval_due(start) and Path(src).resolve().parent == out.resolve():
        # stopped between the checkpoint and its evaluation: after the last step nothing else would run it
        missing = torch.tensor([float(lead and not log.has_eval(start))], dtype=torch.float64, device=device)
        if float(all_reduce(missing, on)):
            eval_and_log(start)
    step = start
    while step < last:
        step += 1
        t0 = time.time()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        seeds = data_rng.integers(0, 2 ** 63 - 1, size=S, dtype=np.int64)   # the same on every rank
        masters.zero_grad()
        rho, aux_rho = LOSS.norm_used(norm_state), LOSS.norm_used(aux_norm_state)
        stats, aux_stats = LOSS.BlockStats.zeros(block, device), LOSS.BlockStats.zeros(block, device)
        sums, aux_sums = LOSS.zero_sums(device), LOSS.zero_sums(device)
        rounds, tokens = np.zeros(STEP.N_ROUND), 0
        rows = step_rows(order, step, S)
        mine = sequence_indices(shards, order, step, cfg, rank, world)
        raise_everywhere(len(mine) != bplan.per_rank,
                         f"rank {rank}: {len(mine)} sequences at step {step}, the batch plan says {bplan.per_rank}",
                         on, device)
        # [count, row] per sequence index k, summed over the ranks below; ran[2, 0] counts the ranks whose sequences
        # failed (an OOM, a bad shard read): carried by the same all-reduce, so every rank stops at this step
        ran = np.zeros((3, S))
        err = None
        try:
            for kk in mine:
                ran[0, kk] += 1.0
                ran[1, kk] = float(rows[kk])
                ids, P = shards.get(rows[kk])
                ids = ids[: cfg["max_len"]]
                o = STEP.sequence(model, ids, P, np.random.default_rng(int(seeds[kk])), sc, rho, aux_rho,
                                after_backward=masters.accumulate, gdn_backend=gdn_backend)
                stats = stats + o.stats
                LOSS.accumulate(sums, o.sums)
                aux_stats = aux_stats + o.aux_stats
                LOSS.accumulate(aux_sums, o.aux_sums)
                rounds += o.rounds
                tokens += len(ids)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
        except Exception as e:                     # noqa: BLE001 - re-raised below once every rank knows
            err = e
            ran[2, 0] = 1.0
        ran = all_reduce(torch.as_tensor(ran, dtype=torch.float64, device=device), on).cpu().numpy()
        if ran[2, 0] > 0:
            if err is not None:
                raise err
            raise RuntimeError(f"step {step}: {int(ran[2, 0])} other rank(s) failed in their sequences (the error is in "
                               f"their log): this rank stops too")
        raise_everywhere(not (np.array_equal(ran[0], np.ones(S))
                              and np.array_equal(ran[1], np.asarray(rows, dtype=np.float64))),
                         f"step {step}: the ranks did not run each of the {S} rows exactly once (counts "
                         f"{ran[0].tolist()})", on, device)
        busy = torch.tensor([time.time() - t0], dtype=torch.float64, device=device)
        busy_max = float(all_reduce(busy.clone(), on, dist.ReduceOp.MAX if on else None))
        busy_min = float(all_reduce(busy.clone(), on, dist.ReduceOp.MIN if on else None))
        nb = stats.vector().numel()
        vec = all_reduce(torch.cat([stats.vector(), aux_stats.vector(), sums[:nsum], aux_sums[:nsum],
                                    torch.as_tensor(np.r_[rounds, tokens], dtype=torch.float64, device=device)]), on)
        maxes = all_reduce(torch.cat([sums[nsum:], aux_sums[nsum:]]), on, dist.ReduceOp.MAX if on else None)
        stats = LOSS.BlockStats.from_vector(vec[:nb])
        aux_stats = LOSS.BlockStats.from_vector(vec[nb:2 * nb])
        sums = torch.cat([vec[2 * nb:2 * nb + nsum], maxes[:LOSS.N_MAX]])
        aux_sums = torch.cat([vec[2 * nb + nsum:2 * nb + 2 * nsum], maxes[LOSS.N_MAX:]])
        round_totals, tokens = vec[2 * nb + 2 * nsum:-1].cpu().numpy(), int(vec[-1])
        grad = all_reduce(masters.flat_grad(), on)
        n_valid = float(stats.n_valid)
        masters.set_flat_grad(grad / max(n_valid, 1.0))
        if step in cfg["dump_grad_steps"] and lead:      # to compare two versions of the code
            gd = GRAD_DUMP_DTYPES[cfg["dump_grad_dtype"]]
            torch.save({"step": step, "names": masters.names, "dtype": cfg["dump_grad_dtype"],
                        "flat_grad": masters.flat_grad().detach().float().to(gd).cpu()}, out / f"grad-{step:08d}.pt")
        grad_norm = float(torch.nn.utils.clip_grad_norm_(masters.tensors, cfg["grad_clip"]))
        alarm = guard.see(float(LOSS.summarize(stats)["loss"]), grad_norm) if guard is not None else None
        if alarm is not None:                       # before the optimizer step: this batch changes nothing
            start, norm_state, aux_norm_state = roll_back(
                alarm, step, out, cfg, masters, opt, data_rng, device, on, lead, log, guard, guard_rec,
                corpus_sha)
            now = dict(segments[-1], from_step=start + 1, to_step=start)
            segments[:] = [dict(s, to_step=min(s["to_step"], start)) for s in segments if s["from_step"] <= start] + [now]
            step, t_start = start, time.time()
            continue
        lr = set_lr(opt, cfg, step, guard_rec["lr_scale"])
        opt.step()
        masters.write_back()
        norm_state = LOSS.norm_update(norm_state, sums, n_valid)
        aux_norm_state = LOSS.norm_update(aux_norm_state, aux_sums, float(aux_stats.n_valid))
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        dt = time.time() - t0
        record = {"event": "train", "step": step, "lr": lr, "grad_norm": grad_norm,
                  "clipped": grad_norm > cfg["grad_clip"], **LOSS.summarize(stats), "n_seq": S, "tokens": tokens,
                  "world_size": world, "rows": rows, "time_s": dt, "busy_max_s": busy_max, "busy_min_s": busy_min,
                  "elapsed_s": time.time() - t_start,
                  "distill": LOSS.step_record(sums, rho, n_valid, block, norm_state),
                  "rounds": round_record(round_totals, block),
                  "aux": {**LOSS.summarize(aux_stats),
                          "distill": LOSS.step_record(aux_sums, aux_rho, float(aux_stats.n_valid), block,
                                                      aux_norm_state)}}
        if device.type == "cuda":
            mine = torch.cuda.max_memory_allocated(device) / 2 ** 30
            peak = all_reduce(torch.tensor([mine], device=device), on, dist.ReduceOp.MAX if on else None)
            record["peak_mem_gib"] = float(peak)
            record["peak_reserved_gib"] = torch.cuda.max_memory_reserved(device) / 2 ** 30
        log.write(record)
        if lead and not quiet and (step % cfg["print_every"] == 0 or step == last):
            mem = f" peak_mem {record['peak_mem_gib']:.1f} GiB" if "peak_mem_gib" in record else ""
            print(f"step {step}/{cfg['steps']} loss {record['loss']:.4f} run {record['accept_run']:.3f} "
                  f"gnorm {grad_norm:.3f} lr {lr:.2e} step_time {dt:.2f} s (rank busy {busy_min:.1f}-{busy_max:.1f})"
                  f"{mem} eta {(time.time() - t_start) / (step - start) * (cfg['steps'] - step) / 3600:.1f} h",
                  flush=True)
        milestone = step in cfg["checkpoint_steps"]
        scheduled = step % cfg["ckpt_every"] == 0 or milestone or step == cfg["steps"]
        saved = cfg["save_checkpoints"] and (scheduled or step == last)
        if saved:                                   # before the eval: a crash in the eval loses no step
            check_replicas(masters, data_rng, on, device, step)
            segments[-1]["to_step"] = step
            err = None
            if lead:
                try:
                    save_checkpoint(out, step, model, masters, opt, data_rng, cfg, device, norm_state,
                                    aux_norm_state, corpus_sha, run_rec, layout,
                                    guard.state(guard_rec) if guard is not None else None, not scheduled)
                    gone = prune_checkpoints(out, cfg)
                    if gone:
                        log.write({"event": "pruned", "step": step, "removed": gone})
                except Exception as e:             # noqa: BLE001 - a full disk ends every rank, not rank 0 alone
                    err = e
            agree_ok(err, f"saving checkpoint {step}", on, device)      # also the barrier after the save
        if eval_due(step):
            eval_and_log(step)
        if stop_file is not None and step < last:
            req = torch.tensor([stop_request(Path(stop_file)) if lead else 0], dtype=torch.float64, device=device)
            req = int(all_reduce(req, on, dist.ReduceOp.MAX if on else None))     # every rank stops at this step
            if req == STOP_NOW or (req == STOP_AT_CKPT and (saved or not cfg["save_checkpoints"])):
                if not saved and cfg["save_checkpoints"]:
                    check_replicas(masters, data_rng, on, device, step)
                    segments[-1]["to_step"] = step
                err = None
                if lead:
                    try:
                        if not saved and cfg["save_checkpoints"]:
                            save_checkpoint(out, step, model, masters, opt, data_rng, cfg, device, norm_state,
                                            aux_norm_state, corpus_sha, run_rec, layout,
                                            guard.state(guard_rec) if guard is not None else None, True)
                        try:                 # removed after it was read: still a stop request
                            Path(stop_file).rename(Path(f"{stop_file}.done-{step:08d}"))
                        except FileNotFoundError:
                            pass
                        log.write({"event": "stopped", "step": step, "mode": "now" if req == STOP_NOW else "ckpt",
                                   "checkpoint": f"ckpt-{step:08d}" if cfg["save_checkpoints"] else None})
                        print(f"stopped at step {step} on request ({stop_file}); " +
                              (f"checkpoint ckpt-{step:08d}; resume continues from it" if cfg["save_checkpoints"]
                               else "no checkpoint (this config saves none)"), flush=True)
                    except Exception as e:         # noqa: BLE001 - every rank ends with it
                        err = e
                agree_ok(err, f"the safe stop at step {step}", on, device)   # also the barrier after the stop
                return {"train": record, "model": model, "masters": masters, "norm_state": norm_state,
                        "aux_norm_state": aux_norm_state, "stopped": step}
    if init_masters is not None and last == cfg["steps"]:
        torch.save({"step": last, "names": masters.names, "dtype": "bfloat16", "of": "masters(step) - masters(0)",
                    "delta": {n: (m.detach().cpu() - m0).to(torch.bfloat16)
                              for n, m, m0 in zip(masters.names, masters.tensors, init_masters)}},
                   out / f"evidence-{last:08d}.pt")
        del init_masters
    if cfg["peak_probe_len"] and last == cfg["steps"]:
        log.write(peak_probe(model, masters, shards, cfg, sc, norm_state, aux_norm_state, device, gdn_backend, on))
    return {"train": record, "model": model, "masters": masters, "norm_state": norm_state, "aux_norm_state": aux_norm_state,
            "stopped": None}


def roll_back(alarm: str, step: int, out: Path, cfg: dict, masters: Masters, opt, data_rng, device,
              on: bool, lead: bool, log, guard, rec: dict, corpus_sha) -> tuple:
    """The guard's alarm at ``step``: every rank reloads the same clean checkpoint and lowers the lr (jumpspec.train.guard).
    Returns (step, normalisers)."""
    rule = guard.rule
    log.write({"event": "guard_alarm", "step": step, "reason": alarm, "lr_scale": rec["lr_scale"]})
    if lead:
        print(f"GUARD step {step}: {alarm}", flush=True)
    ck, own = GUARD.clean_ckpt(out, step, rule["window"], rec)
    if not same_on_all_ranks(str(ck), on, device):
        raise RuntimeError(f"step {step}: the ranks see different checkpoints in {out}")
    if len(rec["rollbacks"]) >= rule["max_rollbacks"]:
        raise RuntimeError(f"step {step}: DIVERGED again ({alarm}) after {len(rec['rollbacks'])} rollbacks: stopped. The "
                           f"last clean checkpoint is {ck}")
    if ck is None:
        raise RuntimeError(f"step {step}: DIVERGED ({alarm}) before the first checkpoint: start again with a lower lr")
    masters.zero_grad()
    at, norm_state, aux_norm_state, *_ = load_trainer_state(ck, cfg, masters, opt, data_rng, device,
                                                            continuing=not own, corpus_sha256=corpus_sha)
    if not (same_on_all_ranks(rng_text(data_rng), on, device) and replicas_agree(masters, on)):
        raise RuntimeError(f"{ck}: the ranks loaded different states (data RNG or masters)")
    rec["lr_scale"] *= rule["lr_factor"]
    rec["rollbacks"].append({"alarm_step": step, "reason": alarm, "to_step": at, "lr_scale": rec["lr_scale"],
                             **({"best": guard.best} if math.isfinite(guard.best) else {}),
                             **({"from": GUARD.start_of(ck, out, next_epoch=not own)}
                                if ck.resolve().parent != out.resolve() else {})})
    guard.reset()
    err, moved = None, []
    if lead:
        try:
            moved = GUARD.go_back(out, rec, at)
        except Exception as e:                     # noqa: BLE001 - every rank ends with it
            err = e
    agree_ok(err, f"the rollback at step {step}", on, device)
    log.write({"event": "rollback", "step": at, "from_step": step, "to": ck.name, "lr_scale": rec["lr_scale"],
               "set_aside": moved})
    if lead:
        print(f"GUARD: back to step {at} ({ck.name}); every lr from here x {rec['lr_scale']:.3g}", flush=True)
    return at, norm_state, aux_norm_state


def check_replicas(masters: Masters, data_rng, on: bool, device, step: int) -> None:
    """Before rank 0 writes a checkpoint for everyone: masters and data RNG are the same on every rank."""
    if not (replicas_agree(masters, on) and same_on_all_ranks(rng_text(data_rng), on, device)):
        raise RuntimeError(f"step {step}: the ranks' masters or data RNG differ, so no checkpoint is written")


def peak_probe(model, masters, shards, cfg, sc, norm_state, aux_norm_state, device, gdn_backend, on) -> dict:
    """Worst-case memory: one forward / backward of the longest train row tiled to ``peak_probe_len`` tokens (its
    prompt kept), after the run (nothing trained: the gradient is dropped, no optimizer step, no RNG of the run)."""
    i = int(np.argmax(np.minimum(shards.length, cfg["max_len"])))
    ids, P = shards.get(i)
    n = int(cfg["peak_probe_len"])
    row = np.concatenate([ids[:P], np.resize(ids[P:], max(n - P, 1))])[:n]
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.time()
    oom = False
    try:
        STEP.sequence(model, row, P, np.random.default_rng(0), sc, LOSS.norm_used(norm_state),
                    LOSS.norm_used(aux_norm_state), after_backward=masters.accumulate, gdn_backend=gdn_backend)
    except torch.cuda.OutOfMemoryError:    # an optional probe: record it, the run stays complete
        oom = True
        for p in model.parameters():
            p.grad = None
        if device.type == "cuda":
            torch.cuda.empty_cache()
    masters.zero_grad()
    rec = {"event": "peak_probe", "tokens": int(len(row)), "prompt_len": int(P), "source_row": i,
           "seconds": time.time() - t0, "oom": oom}
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        rec["oom"] = bool(all_reduce(torch.tensor([float(oom)], device=device), on,
                                     dist.ReduceOp.MAX if on else None).item())
        mine = torch.cuda.max_memory_allocated(device) / 2 ** 30
        rec["peak_mem_gib"] = float(all_reduce(torch.tensor([mine], device=device), on, dist.ReduceOp.MAX if on else None))
        rec["peak_reserved_gib"] = torch.cuda.max_memory_reserved(device) / 2 ** 30
    return rec



LOG_QUIET_S = 600          # longer than one step or the compilation at the start


def lock_run(out: Path):
    """Allows one trainer per output directory. The lock ends with the process. Where the lock may not
    hold (another node, a file system without locks), a log written in the last LOG_QUIET_S seconds counts as one."""
    out.mkdir(parents=True, exist_ok=True)
    handle, locked = open(out / ".lock", "a+"), True
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise FileExistsError(f"another trainer is running on {out}") from None
    except OSError as e:                # a file system without locks
        locked = False
        print(f"WARNING: {out} cannot be locked ({e}): do not start a second run on it", file=sys.stderr)
    handle.seek(0)
    last_host, host, metrics = handle.read().strip(), socket.gethostname(), out / "metrics.jsonl"
    if last_host and not (locked and last_host == host) and metrics.exists():
        quiet = time.time() - metrics.stat().st_mtime
        if quiet < LOG_QUIET_S:
            raise FileExistsError(f"a trainer on {last_host} wrote to {metrics} {quiet:.0f} s ago. If it has stopped, "
                                  f"start again in {LOG_QUIET_S - quiet:.0f} s")
    handle.truncate(0)
    handle.write(host)
    handle.flush()
    return handle


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="JumpSpec trainer on the hybrid target")
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--continue-from", default=None)
    ap.add_argument("--resume-from", default=None, help="resume (same config) from this checkpoint dir")
    ap.add_argument("--stop-after", type=int, default=None)
    ap.add_argument("--stop-file", default=None, help="when this file appears: checkpoint, then stop")
    a = ap.parse_args(argv)
    if sum(bool(x) for x in (a.resume, a.continue_from, a.resume_from)) > 1:
        raise SystemExit("--resume, --resume-from and --continue-from are exclusive")
    try:
        cfg = json.loads(Path(a.config).read_text())
        cfg.update(FAST.from_env(os.environ.get(FAST.ENV)))
        lock = lock_run(Path(a.out)) if os.environ.get("RANK", "0") == "0" else None    # noqa: F841 (held until exit)
        train(cfg, Path(a.out), resume=a.resume, continue_from=Path(a.continue_from) if a.continue_from else None,
              stop_after=a.stop_after, stop_file=Path(a.stop_file) if a.stop_file else None,
              resume_from=Path(a.resume_from) if a.resume_from else None)
    except Exception as e:
        if _PHASE["loop"] or not is_input_error(e):
            raise
        print(f"{type(e).__name__}: {e}", file=sys.stderr, flush=True)
        return 2
    if dist.is_initialized():
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    sys.exit(main())
