"""Shared test helpers (CPU only)."""

from __future__ import annotations

import torch


def close(a, b, tol: float, what: str = "") -> None:
    a, b = torch.as_tensor(a).double(), torch.as_tensor(b).double()
    assert a.shape == b.shape, f"{what}: shapes {tuple(a.shape)} vs {tuple(b.shape)}"
    err = (a - b).abs().max().item() if a.numel() else 0.0
    scale = max(b.abs().max().item() if b.numel() else 0.0, 1e-30)
    assert err <= tol * max(1.0, scale), f"{what}: max err {err:.3e} (scale {scale:.3e}, tol {tol:.1e})"


def setup() -> None:
    torch.set_num_threads(8)
    torch.manual_seed(0)
