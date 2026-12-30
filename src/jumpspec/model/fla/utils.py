# Adapt from https://github.com/fla-org/flash-linear-attention/blob/main/fla/utils.py
# -*- coding: utf-8 -*-
# Vendored from sglang 0.5.18 (sglang/kernels/ops/attention/fla/utils.py), modified: reduced to what the GDN
# forward kernels import; device facts read through torch.cuda instead of triton's runtime (no sglang import;
# a CPU-only process, e.g. TRITON_INTERPRET=1, imports cleanly); test helpers, XPU / AMD / MUSA branches and the
# autocast wrappers removed; ceil_blocks added (host-side ceil(a / b)).

import contextlib
import functools
import inspect
import os
from functools import lru_cache
from typing import Any, Callable, Dict, Optional, Tuple

import torch
import triton

FLA_CACHE_RESULTS = os.getenv("FLA_CACHE_RESULTS", "1") == "1"

SUPPORTS_AUTOTUNE_CACHE = (
    "cache_results" in inspect.signature(triton.autotune).parameters
)

autotune_cache_kwargs = (
    {"cache_results": FLA_CACHE_RESULTS} if SUPPORTS_AUTOTUNE_CACHE else {}
)

INTERPRET = os.getenv("TRITON_INTERPRET", "0") == "1"


def ceil_blocks(a, b):
    """ceil(a / b) for non-negative integers (python ints or integer tensors)."""
    return (a + b - 1) // b


def tensor_cache(fn: Callable[..., torch.Tensor]) -> Callable[..., torch.Tensor]:
    """
    A decorator that caches the most recent results of a function with tensor inputs (identity match, 4 entries).
    """

    cache_entries: Tuple[Optional[Tuple], Optional[Dict], Any] = []
    cache_size = 4

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        nonlocal cache_entries, cache_size
        for i, entry in enumerate(cache_entries):
            last_args, last_kwargs, last_result = entry
            if len(args) == len(last_args) and len(kwargs) == len(last_kwargs):
                if all(a is b for a, b in zip(args, last_args)) and all(
                    k in last_kwargs and v is last_kwargs[k] for k, v in kwargs.items()
                ):
                    cache_entries = (
                        cache_entries[:i]
                        + cache_entries[i + 1 :]
                        + [(args, kwargs, last_result)]
                    )
                    return last_result

        result = fn(*args, **kwargs)

        if len(cache_entries) >= cache_size:
            cache_entries = cache_entries[1:]
        cache_entries.append((args, kwargs, result))
        return result

    return wrapper


def _device_ctx(tensor: Optional[torch.Tensor]):
    if tensor is not None and tensor.is_cuda:
        return torch.cuda.device(tensor.device.index)
    return contextlib.nullcontext()


def input_guard(fn: Callable[..., torch.Tensor]) -> Callable[..., torch.Tensor]:
    """
    A decorator to make sure all input tensors are contiguous and set the device based on input tensors.
    """

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        contiguous_args = (
            i if not isinstance(i, torch.Tensor) else i.contiguous() for i in args
        )
        contiguous_kwargs = {
            k: (v if not isinstance(v, torch.Tensor) else v.contiguous())
            for k, v in kwargs.items()
        }
        tensor = next((a for a in list(args) + list(kwargs.values()) if isinstance(a, torch.Tensor)), None)
        with _device_ctx(tensor):
            return fn(*contiguous_args, **contiguous_kwargs)

    return wrapper


contiguous = input_guard

# NVIDIA only (Hopper sm_90, Blackwell sm_100 / sm_103). Under TRITON_INTERPRET=1 (CPU tests)
# every device fact below takes its "no GPU" value, as upstream does when its device query fails.
is_nvidia = (not INTERPRET) and torch.cuda.is_available() and torch.version.cuda is not None
_capability = torch.cuda.get_device_capability(0) if is_nvidia else (0, 0)
is_nvidia_hopper = is_nvidia and (
    "NVIDIA H" in torch.cuda.get_device_name(0) or _capability[0] >= 9
)
# Nvidia Ampere or newer
is_tf32_supported = is_nvidia and _capability[0] >= 8
is_gather_supported = hasattr(triton.language, "gather")


class Backend:
    ADA = 101376  # RTX 4090
    AMPERE = 166912  # A100
    HOPPER = 232448  # H100
    DEFAULT = 102400  # Default

    @classmethod
    def get_shared_memory(cls, arch: str) -> int:
        return getattr(cls, arch.upper(), cls.DEFAULT)


@lru_cache(maxsize=None)
def check_shared_mem(arch: str = "none", tensor_idx: int = 0) -> bool:
    if not is_nvidia:
        return False
    try:
        props = torch.cuda.get_device_properties(tensor_idx)
        max_shared_memory = getattr(props, "shared_memory_per_block_optin", 0)
        return max_shared_memory >= Backend.get_shared_memory(arch)
    except Exception:
        return False
