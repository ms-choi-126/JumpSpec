# Adapted from https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/gated_delta_rule/chunk.py
# -*- coding: utf-8 -*-
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang
# Vendored from sglang 0.5.18 (sglang/kernels/ops/attention/fla/chunk.py), modified: forward only (no autograd
# Function, no in-kernel l2norm, no XPU kernels, no head_first path); the float32 refusal dropped (the CPU
# interpreter tests run float32); returns (o, h) with h the per-chunk states [B, NT, H, V, K] (h[:, i] = the state
# before chunk i) and the final state written in place into initial_state[initial_state_indices].

from typing import Optional

import torch

from .chunk_delta_h import chunk_gated_delta_rule_fwd_h
from .chunk_fwd import chunk_gated_delta_rule_fwd_intra
from .chunk_o import chunk_fwd_o
from .cumsum import chunk_local_cumsum
from .index import prepare_chunk_indices
from .utils import input_guard

CHUNK_SIZE = 64


def chunk_gated_delta_rule_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor,
    initial_state_indices: torch.Tensor,
    cu_seqlens: Optional[torch.LongTensor] = None,
    chunk_indices: torch.LongTensor | None = None,
):
    g = chunk_local_cumsum(
        g, chunk_size=CHUNK_SIZE, cu_seqlens=cu_seqlens, chunk_indices=chunk_indices
    )

    # fused kkt + solve_tril + recompute_w_u
    w, u, A = chunk_gated_delta_rule_fwd_intra(
        k=k,
        v=v,
        g=g,
        beta=beta,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
    )

    h, v_new = chunk_gated_delta_rule_fwd_h(
        k=k,
        w=w,
        u=u,
        g=g,
        initial_state=initial_state,
        initial_state_indices=initial_state_indices,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
    )
    o = chunk_fwd_o(
        q=q,
        k=k,
        v=v_new,
        h=h,
        g=g,
        scale=scale,
        cu_seqlens=cu_seqlens,
    )
    return o, h


@torch.compiler.disable
@input_guard
def chunk_gated_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor,
    initial_state_indices: torch.Tensor,
    cu_seqlens: Optional[torch.LongTensor] = None,
):
    r"""
    q, k ``[B, T, Hg, K]`` (already l2-normalized by the caller), v ``[B, T, H, V]``, g (log decay) and beta
    ``[B, T, H]``; ``initial_state`` ``[N, H, V, K]`` (float32; updated in place to the final state),
    ``initial_state_indices`` ``[N]`` int. Returns (o ``[B, T, H, V]`` in q's dtype, h ``[B, NT, H, V, K]``).
    """
    assert q.dtype == k.dtype == v.dtype
    assert len(beta.shape) == 3, "beta must be of shape [B, T, H]"
    if cu_seqlens is not None and q.shape[0] != 1:
        raise ValueError("the batch size must be 1 with cu_seqlens")
    chunk_indices = (
        prepare_chunk_indices(cu_seqlens, CHUNK_SIZE) if cu_seqlens is not None else None
    )
    o, h = chunk_gated_delta_rule_fwd(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        scale=scale,
        initial_state=initial_state,
        initial_state_indices=initial_state_indices,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
    )
    return o.to(q.dtype), h
