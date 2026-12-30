"""Vendored Triton kernels of Gated DeltaNet (fla, via sglang 0.5.18) and SGLang's batch-invariant ops.

Kept here so that training needs neither sglang nor flash-linear-attention installed.
Licenses and the sha256 of every original file: ``NOTICE``. Import ``jumpspec.model.fla.chunk`` /
``jumpspec.model.fla.fused_sigmoid_gating_recurrent`` only where a GPU (or ``TRITON_INTERPRET=1``) is available.
"""
