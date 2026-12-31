"""Write a training checkpoint as a JumpSpec adapter folder, the format SGLang loads.

    python -m jumpspec.train.export --ckpt RUN/epoch2_3/ckpt-NNNNNNNN --out ADAPTER_DIR

Reads ``adapters.pt`` only, so no target weights are needed. The folder holds ``jumpspec_config.json`` and
``model.safetensors`` (what the server reads), and ``training.json`` (step, training config, corpus manifest sha256).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from pathlib import Path

import torch

from jumpspec.model.config import TARGET_REPO
from jumpspec.model.jumpspec import check_format

FORMAT_VERSION = 1
CONFIG, WEIGHTS, TRAINING = "jumpspec_config.json", "model.safetensors", "training.json"


def export_state(state: dict, base_model: str = TARGET_REPO) -> tuple[dict, dict, dict]:
    """(tensors, adapter config, training record) of an ``adapters.pt`` payload."""
    meta, params = state["meta"], state["params"]
    check_format(meta)
    if "refine_head" not in state:
        raise ValueError("the checkpoint has no refinement head")
    if meta["gdn_mode"] != "scan" or meta["max_block"] != meta["block"] + 1:
        raise ValueError(f"the server needs gdn_mode scan and max_block = block + 1, not {meta['gdn_mode']}, "
                         f"{meta['max_block']} and {meta['block']}")
    tensors = {"slot_embed": params["slot_embed"], "bonus.lora_a": params["bonus_projection.lora_a"],
               "bonus.lora_b": params["bonus_projection.lora_b"]}
    tensors |= {n.removeprefix("target."): t for n, t in params.items() if n.startswith("target.layers.")}
    if len(tensors) != len(params):
        raise ValueError(f"unknown tensors {sorted(set(params) - {'slot_embed'})[:4]}")
    last = meta["n_layers"] - 1
    head = state["refine_head"]["params"]
    names = {"readout": f"readouts.{last}.weight", "write": f"writes.{last}.weight", "message": "message.weight",
             "receiver_gate": "receiver_gate.weight", "predecessor_gate": "predecessor_gate.weight", "bias": "bias"}
    if set(head) != set(names.values()):
        raise ValueError(f"unexpected refinement head tensors {sorted(head)}")
    tensors |= {f"head.{new}": head[old] for new, old in names.items()}
    tensors |= {f"head.basis.{n}": state["refine_head"]["basis"][n].to(torch.float64)
                for n in ("directions", "values", "mean")}
    # Codes of a few tokens, so that the server can tell another target of the same shape.
    tensors["head.basis.check_tokens"] = torch.as_tensor(state["refine_head"]["check_ids"], dtype=torch.int64)
    tensors["head.basis.check_codes"] = state["refine_head"]["check_codes"].to(torch.float32)
    if bad := [n for n, t in tensors.items() if not torch.isfinite(t).all()]:
        raise ValueError(f"tensors with values that are not finite: {bad[:4]}")
    if meta["rank"] < 1 or meta["bonus_rank"] < 1 or not math.isfinite(meta["alpha"]):
        raise ValueError(f"alpha {meta['alpha']} and the ranks {meta['rank']} and {meta['bonus_rank']} must be a "
                         f"finite number and positive integers")
    config = {"format_version": FORMAT_VERSION, "base_model_name_or_path": base_model,
              "num_hidden_layers": meta["n_layers"], "hidden_size": params["slot_embed"].shape[1],
              "draft_start_layer": meta["join_layer"], "block_size": meta["block"], "lora_rank": meta["rank"],
              "lora_scale": meta["alpha"] / meta["rank"], "bonus_rank": meta["bonus_rank"],
              "head": {"rank": meta["refine_head_rank"], "message_size": meta["refine_head_message"],
                       "top_k": meta["refine_head_topk"]}}
    extra = state.get("extra", {})
    record = {"step": extra.get("step"), "seed": meta["seed"], "config": extra.get("config"),
              "corpus_manifest_sha256": extra.get("corpus_manifest_sha256")}
    if guard := extra.get("guard"):                 # the learning rates that ran are the schedule times lr_scale
        record["lr_scale"] = guard["lr_scale"]
        record["rollbacks"] = [{k: r[k] for k in ("alarm_step", "to_step", "lr_scale")} for r in guard["rollbacks"]]
    return {n: t.detach().contiguous().clone() for n, t in tensors.items()}, config, record


def public_record(record: dict) -> dict:
    """The training record without the paths of the machine it ran on."""
    config = {k: v for k, v in (record["config"] or {}).items()
              if k not in ("target_snapshot", "train_data", "heldout_data", "comment")}
    return dict(record, config=config)


def export(ckpt, out, base_model: str = TARGET_REPO) -> dict:
    """Write the adapter folder. ``out`` must not exist: nothing is overwritten."""
    from safetensors.torch import save_file

    ckpt, out = Path(ckpt), Path(out)
    if out.exists():
        raise FileExistsError(f"{out} exists")
    state = torch.load(ckpt / "adapters.pt" if ckpt.is_dir() else ckpt, map_location="cpu", weights_only=True)
    tensors, config, record = export_state(state, base_model)
    if (named := re.fullmatch(r"ckpt-([0-9]{8})", ckpt.resolve().name)) and record["step"] != int(named[1]):
        raise ValueError(f"{ckpt} holds the adapter of step {record['step']}")
    tmp = out.parent / f".{out.name}.tmp-{os.getpid()}"
    tmp.mkdir(parents=True)
    save_file(tensors, str(tmp / WEIGHTS), metadata={"format": "pt"})
    (tmp / CONFIG).write_text(json.dumps(config, indent=2) + "\n")
    (tmp / TRAINING).write_text(json.dumps(public_record(record), indent=2) + "\n")
    tmp.rename(out)
    return config


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="write a checkpoint as an adapter folder for SGLang")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base-model", default=TARGET_REPO)
    a = ap.parse_args(argv)
    print(json.dumps(export(a.ckpt, a.out, a.base_model), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
