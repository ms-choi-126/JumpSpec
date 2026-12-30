"""GPU backend of the GDN arithmetic: the vendored fla / sglang Triton kernels behind :mod:`jumpspec.model.gdn`'s
interface.

* :meth:`TritonGDN.context_scan` (``HybridLM.context(..., gdn_backend=TritonGDN())``): fla's chunked forward
  (``chunk_gated_delta_rule``, 64-row chunks). Its per-chunk states ``h`` are exactly the boundary states the
  context record keeps (``gdn.BOUNDARY`` = 64): ``h[i]`` is the state before chunk i = after ``64 i`` rows, and the
  kernel writes the final state into its initial-state slot.
* :meth:`TritonGDN.verify_scan`: sglang's target-verify kernel (``fused_sigmoid_gating_delta_rule_update`` with an
  intermediate-state buffer and ``disable_state_update``): R rows per branch from a given state, the state after
  every row kept (decode's rollback picks one of them). :meth:`TritonGDN.verify_scan_raw` is the same kernel on raw
  post-conv q, k and the gate projections a, b (in-kernel l2norm and gating), i.e. sglang's exact verify path.

Layouts. :mod:`jumpspec.model.gdn` uses heads-first ``[.., HV, T, D]`` rows and states ``S[Dk, Dv]`` ("math layout").
The kernels use ``[B, T, H, D]`` rows and store states ``[.., HV, Dv, Dk]`` (K contiguous); fla's ``h`` is
``[B, NT, H, Dv, Dk]``. Every conversion happens here.

Numerics. The kernels accumulate states in float32. ``io_dtype`` (default: the inputs' dtype) is the dtype q, k, v
enter the chunked kernel in; sglang feeds bfloat16, in which case ``h`` (hence the inner boundary states) is
stored in bfloat16 while the final state stays float32. On sm_80+ the chunked kernel's block-merge products use
TF32 (as upstream). :func:`ieee_merge_variant` (diagnostics only)
is the same kernels with those products in IEEE fp32; the release kernel is unchanged.

Pinning. :data:`KERNEL_VERSIONS` names the vendored source (sglang 0.5.18; fla upstream, whose headers name no
commit) and the sha256 of the original and the vendored files, plus the Triton version: the bench writes it into
every result json, so an AR / JumpSpec comparison states the exact GDN kernels it ran.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import torch

FLA_DIR = Path(__file__).resolve().parent / "fla"
VENDORED_FROM = "sglang 0.5.18"
# sha256 of the original files (site-packages/sglang/..., version 0.5.18) the vendored copies were made from.
ORIGINAL_SHA256 = {
    "kernels/ops/attention/fla/op.py": "592dc573983a1a20a00e1cea3b2d5a2a43ec8881d6bb45ad7a1f1faebb1cb7d0",
    "kernels/ops/attention/fla/index.py": "bb0b99067ba9f2f24d4c52fa75e6c008ce3837c519e20c18c0bad1e4a3c5db0e",
    "kernels/ops/attention/fla/cumsum.py": "4f5efb6cfdf25137bbdde22c84fe28783b5fc4b6bd83ce4b57ffee1924ef7a78",
    "kernels/ops/attention/fla/wy_fast.py": "067afef050b30951d6e24f08ada0fbd1434acdd0fb6f4f253c8f5c40c363b50c",
    "kernels/ops/attention/fla/chunk_fwd.py": "e6ee7b4601ca12ccda6fd93050acedae25d2b6e6a27a27ebf194a58533a4140c",
    "kernels/ops/attention/fla/chunk_delta_h.py": "580a24d2e91c885ef180f5135978c3cc35f01e96a17776baa4b13fe06533bb60",
    "kernels/ops/attention/fla/chunk_o.py": "c5e5b0f7ccdaa744c5e0eede8ec73a5767b322132a72ce46a56f04bfe4c07564",
    "kernels/ops/attention/fla/chunk.py": "8edab1f6fc35b86300a91dc6afd61c2456bd7a4ed3986564456977fdb098f2b2",
    "kernels/ops/attention/fla/utils.py": "72afecb7e66a2f3bed4058901859dbab6aec233ecf7ddc595a9d21e123ead20f",
    "kernels/ops/attention/fla/fused_sigmoid_gating_recurrent.py":
        "b6c85121c6b2c04a14691db04e808ed173da772c8d9b3f6a12d6ce5b01987472",
    "srt/batch_invariant_ops/batch_invariant_ops.py": "9a9fdb89d84f8c392ae9a46f46c0a846b332e78f4ae77c24f240f8db55e6a6e4",
}


def _vendored_sha256() -> dict:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(FLA_DIR.glob("*.py"))}


def kernel_versions() -> dict:
    """What a result json records about the GDN kernels (computed now: the vendored files' sha256 as installed)."""
    try:
        import triton

        tv = triton.__version__
    except Exception:          # a CPU-only install without triton: the torch reference runs
        tv = None
    return {"gdn_kernels": f"fla gated delta rule, vendored from {VENDORED_FROM}",
            "vendored_from": VENDORED_FROM,
            "fla_upstream": "fla-org/flash-linear-attention (commit not named in the vendored headers)",
            "original_sha256": dict(ORIGINAL_SHA256), "vendored_sha256": _vendored_sha256(), "triton": tv}


KERNEL_VERSIONS = kernel_versions()


_MERGE_TF32 = '_MERGE_DOT_PRECISION = tl.constexpr("tf32")'
_IEEE: dict = {}


def ieee_merge_variant(workdir=None) -> dict:
    """DIAGNOSTICS ONLY: a copy of the vendored chunked forward whose block-merge dot products (``chunk_fwd.py``'s
    ``_MERGE_DOT_PRECISION``) are IEEE fp32 instead of TF32: an error that this variant does not show
    comes from those TF32 products. Written to ``workdir`` (default a new temp dir) and imported as
    ``jumpspec.model.fla._ieee_chunk_fwd`` / ``_ieee_chunk`` (siblings of the vendored modules, which stay untouched).
    Returns {"chunk": its chunk_gated_delta_rule, "sha256": sha256 of the two variant files, "change": ...}."""
    if "chunk" in _IEEE:
        return _IEEE
    import importlib.util
    import sys
    import tempfile

    fwd = (FLA_DIR / "chunk_fwd.py").read_text()
    chk = (FLA_DIR / "chunk.py").read_text()
    if fwd.count(_MERGE_TF32) != 1 or chk.count("from .chunk_fwd import ") != 1:
        raise RuntimeError("the vendored chunk_fwd.py / chunk.py changed: the IEEE merge variant cannot be derived")
    fwd = fwd.replace(_MERGE_TF32, '_MERGE_DOT_PRECISION = tl.constexpr("ieee")')
    chk = chk.replace("from .chunk_fwd import ", "from ._ieee_chunk_fwd import ")
    d = Path(workdir) if workdir is not None else Path(tempfile.mkdtemp(prefix="jumpspec_ieee_merge_"))
    d.mkdir(parents=True, exist_ok=True)
    mods = {}
    for name, text in (("_ieee_chunk_fwd", fwd), ("_ieee_chunk", chk)):
        path = d / f"{name}.py"
        path.write_text(text)
        full = f"jumpspec.model.fla.{name}"
        spec = importlib.util.spec_from_file_location(full, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[full] = mod
        spec.loader.exec_module(mod)
        mods[name] = mod
    _IEEE.update(chunk=mods["_ieee_chunk"].chunk_gated_delta_rule,
                 sha256=hashlib.sha256((fwd + "\0" + chk).encode()).hexdigest(),
                 change="chunk_fwd.py _MERGE_DOT_PRECISION tf32 -> ieee (block-merge tl.dot products)")
    return _IEEE


class TritonGDN:
    """The Triton GDN backend. ``io_dtype``: the dtype q, k, v enter the chunked kernel in (None = as given).
    ``ieee_merge``: DIAGNOSTICS ONLY, the context scan through :func:`ieee_merge_variant`."""

    def __init__(self, io_dtype: torch.dtype | None = None, ieee_merge: bool = False) -> None:
        from jumpspec.model.fla.chunk import chunk_gated_delta_rule
        from jumpspec.model.fla.fused_sigmoid_gating_recurrent import fused_sigmoid_gating_delta_rule_update

        self._chunk = ieee_merge_variant()["chunk"] if ieee_merge else chunk_gated_delta_rule
        self._verify = fused_sigmoid_gating_delta_rule_update
        self.io_dtype = io_dtype

    # ---------------------------------------------------------------- the context pass

    def context_scan(self, Q, K, V, g, beta):
        """``gdn.prepare``'s heads-first ``Q``, ``K`` ``[HV, T, Dk]``, ``V`` ``[HV, T, Dv]``, ``g``, ``beta``
        ``[HV, T]`` (q, k already l2-normalized, q scaled) -> (reads ``[HV, T, Dv]`` in Q's dtype, boundary states
        ``[ceil(T / 64) + 1, HV, Dk, Dv]`` float32: entry i = the state after ``64 i`` rows, the last = after all)."""
        HV, T, Dk = Q.shape
        Dv = V.shape[-1]
        dt = self.io_dtype or V.dtype
        q = Q.transpose(0, 1)[None].to(dt).contiguous()                  # [1, T, HV, Dk]
        k = K.transpose(0, 1)[None].to(dt).contiguous()
        v = V.transpose(0, 1)[None].to(dt).contiguous()                  # [1, T, HV, Dv]
        gg = g.transpose(0, 1)[None].float().contiguous()                # [1, T, HV]
        bb = beta.transpose(0, 1)[None].float().contiguous()
        state = torch.zeros(1, HV, Dv, Dk, dtype=torch.float32, device=Q.device)
        idx = torch.zeros(1, dtype=torch.int32, device=Q.device)
        if T == 0:
            return Q.new_zeros(HV, 0, Dv), state.transpose(-1, -2)
        o, h = self._chunk(q, k, v, gg, bb, 1.0, state, idx)
        inner = h[0].float().transpose(-1, -2)                           # [NT, HV, Dk, Dv]
        bounds = torch.cat([inner, state.transpose(-1, -2)], dim=0)      # + the final state
        return o[0].transpose(0, 1).to(Q.dtype), bounds

    # ---------------------------------------------------------------- verify rows

    def _run_verify(self, S0, q, k, v, a, b, A_log, dt_bias, *, precomputed: bool, l2norm: bool, scale: float):
        nb, R, HV, Dv = v.shape
        Dk = k.shape[-1]
        dev = v.device
        h0 = S0.float().transpose(-1, -2).contiguous()                   # [nb, HV, Dv, Dk]
        idx = torch.arange(nb, dtype=torch.int32, device=dev)
        buf = torch.empty(nb, R, HV, Dv, Dk, dtype=torch.float32, device=dev)
        o = self._verify(A_log=A_log, a=a, dt_bias=dt_bias, softplus_beta=1.0, softplus_threshold=20.0, q=q, k=k,
                         v=v, b=b, initial_state_source=h0, initial_state_indices=idx, scale=scale,
                         use_qk_l2norm_in_kernel=l2norm, precomputed_gates=precomputed, disable_state_update=True,
                         intermediate_states_buffer=buf, intermediate_state_indices=idx)
        reads = o.transpose(1, 2)                                        # [nb, HV, R, Dv]
        states = buf.permute(0, 2, 1, 4, 3)                              # [nb, HV, R, Dk, Dv]
        return reads, states

    def verify_scan(self, S0, Q, K, V, g, beta):
        """``nb`` branches of R rows from states ``S0`` ``[nb, HV, Dk, Dv]`` (heads-first prepared inputs ``[nb, HV,
        R, ..]`` as :func:`gdn.block` takes) -> (reads ``[nb, HV, R, Dv]`` in Q's dtype, states after every row
        ``[nb, HV, R, Dk, Dv]`` float32). ``S0`` itself is not modified."""
        nb, HV, R, Dk = Q.shape
        dt = self.io_dtype or V.dtype
        q = Q.transpose(1, 2).to(dt).contiguous()                        # [nb, R, HV, Dk]
        k = K.transpose(1, 2).to(dt).contiguous()
        v = V.transpose(1, 2).to(dt).contiguous()
        a = g.transpose(1, 2).float().contiguous()                       # [nb, R, HV]
        b = beta.transpose(1, 2).float().contiguous()
        dummy = torch.zeros(HV, dtype=torch.float32, device=V.device)
        reads, states = self._run_verify(S0, q, k, v, a, b, dummy, dummy, precomputed=True, l2norm=False, scale=1.0)
        return reads.to(Q.dtype), states

    def verify_scan_raw(self, S0, q, k, v, a, b, A_log, dt_bias):
        """sglang's verify path: raw post-conv ``q``, ``k`` ``[nb, R, Hk, Dk]``, ``v`` ``[nb, R, HV, Dv]``, gate
        projections ``a``, ``b`` ``[nb, R, HV]``; l2norm, the ``Dk ** -0.5`` scale and the gating in the kernel.
        Returns what :meth:`verify_scan` returns."""
        Dk = k.shape[-1]
        reads, states = self._run_verify(S0, q.contiguous(), k.contiguous(), v.contiguous(), a.contiguous(),
                                         b.contiguous(), A_log.float().contiguous(), dt_bias.contiguous(),
                                         precomputed=False, l2norm=True, scale=Dk ** -0.5)
        return reads.to(v.dtype), states
