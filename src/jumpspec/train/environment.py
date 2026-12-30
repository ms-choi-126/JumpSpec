"""What a run needs from its machine: the versions the recipe was trained with, and the kernel of the context pass.

Training was run with torch 2.13.0 (CUDA 13.0) and Triton 3.7.1. Other versions start with a warning, not an error.
"""

from __future__ import annotations

import os

import torch

TESTED = {"torch": "2.13.0", "cuda": "13.0", "triton": "3.7.1"}


def versions() -> dict:
    try:
        import triton

        tv = triton.__version__
    except ImportError:
        tv = None
    return {"torch": str(torch.__version__), "cuda": torch.version.cuda, "triton": tv}


def differences(found: dict) -> list[str]:
    """One line per version that is not the tested one."""
    return [f"{k} {found.get(k)} (tested with {want})" for k, want in TESTED.items()
            if not (found.get(k) or "").startswith(want)]


def forced_precision(env=None) -> list[str]:
    """Environment settings that make cuBLAS compute float32 products in a lower precision whatever torch asks for."""
    env = os.environ if env is None else env
    names = ("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", "CUBLAS_EMULATE_SINGLE_PRECISION")
    return [f"{n}={env[n]}" for n in names if env.get(n) not in (None, "", "0")]


def gdn_backend(want: str, device) -> str:
    """The Gated DeltaNet kernel of the context pass: ``auto`` is Triton on a GPU and plain torch elsewhere."""
    if want != "auto":
        return want
    return "triton" if torch.device(device).type == "cuda" else "torch"
