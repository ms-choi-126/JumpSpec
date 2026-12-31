"""jumpspec.train.fast: every speed option gives the plain code's plan, statistics and gradient (CPU, float64, a tiny hybrid)."""
from __future__ import annotations

import unittest

import numpy as np
import torch

from jumpspec.model.config import HybridConfig
from jumpspec.model.jumpspec import JumpSpec
from jumpspec.model.hybrid import HybridLM
from jumpspec.train import distill_loss as LOSS
from jumpspec.train import jumpspec_step as STEP
from jumpspec.train import fast as FAST
from jumpspec.train import trainer as T
from jumpspec.train.trainer import DEFAULTS, Masters

CASES = [(o,) for o in FAST.OPTS] + [FAST.OPTS]


def setup(mode: str, seed: int = 0, dtype=torch.float64):
    torch.manual_seed(seed)
    model = JumpSpec(HybridLM.random(HybridConfig.tiny("ggga" * 2, vocab=96), seed=1, dtype=dtype), k=4, rank=4,
                   alpha=8.0, bonus_rank=4, gdn_mode=mode, refine_head=dict(rank=8, message=8, topk=16))
    g = torch.Generator().manual_seed(5)
    with torch.no_grad():
        for p in model.trainable().values():
            p.add_((torch.randn(p.shape, generator=g, dtype=torch.float64) * 0.02).to(p.dtype))
    rng = np.random.default_rng(3)
    ids = rng.integers(0, 95, size=330)
    return model, Masters(model.trainable()), ids


def run(model, masters, ids, opts, chunk=16, accept=None):
    """``accept``: planted acceptance (the tiny model accepts almost nothing, so no two ends would coincide)."""
    FAST.use(opts, compile=False)
    old = STEP.accepted
    if accept is not None:
        STEP.accepted = lambda d, x, starts: accept(np.asarray(starts))
    try:
        masters.zero_grad()
        rho = LOSS.norm_used(LOSS.initial_norm_state())
        sc = STEP.StepConfig.from_cfg({**DEFAULTS, "anchors": 90, "mask_chunk": chunk, "speed_opts": list(opts)})
        out = STEP.sequence(model, ids, 70, np.random.default_rng(11), sc, rho, rho, after_backward=masters.accumulate)
        return out, masters.flat_grad().detach().double().clone()
    finally:
        STEP.accepted = old
        FAST.use(())


def to_next_stop(starts):
    """Rounds stop at the next multiple of 6 (capped by the block), so neighbouring rounds share their end."""
    return np.minimum((6 - starts % 6) % 6, 15)


class TestFast(unittest.TestCase):
    def same(self, a, b, tol=1e-6):
        (x, g), (y, h) = a, b
        for k in ("u", "a", "e", "drafts", "labels"):
            np.testing.assert_array_equal(x.plan[k], y.plan[k])
        for s, t in ((x.stats.vector(), y.stats.vector()), (x.aux_stats.vector(), y.aux_stats.vector()), (x.sums, y.sums),
                     (x.aux_sums, y.aux_sums)):
            np.testing.assert_allclose(s.numpy(), t.numpy(), rtol=1e-6, atol=1e-7)
        self.assertLess(float((g - h).norm() / h.norm()), tol)

    def test_same_gradient(self):
        for mode in ("scan", "split"):
            model, masters, ids = setup(mode)
            base = run(model, masters, ids, (), accept=to_next_stop)
            self.assertLess(len(np.unique(base[0].plan["e"])), 0.6 * len(base[0].plan["e"]))
            self.assertGreater(float(base[1].norm()), 0)
            for opts in CASES:
                with self.subTest(mode=mode, opts=opts):
                    self.same(run(model, masters, ids, opts, accept=to_next_stop), base)

    def test_layer_functions(self):
        """The compiled layers' arithmetic (it runs in the model dtypes only, float32 and bf16)."""
        for mode in ("scan", "split"):
            for dtype, tol in ((torch.float32, 1e-5), (torch.bfloat16, 2e-2)):
                with self.subTest(mode=mode, dtype=dtype):
                    model, masters, ids = setup(mode, dtype=dtype)
                    base = run(model, masters, ids, (), accept=to_next_stop)
                    keep, n = {k: getattr(FAST, k) for k in ("attn_layer", "gdn_layer")}, {"attn_layer": 0, "gdn_layer": 0}
                    FAST.FN.clear()
                    for k, f in keep.items():
                        def counted(*a, _k=k, _f=f):
                            n[_k] += 1
                            return _f(*a)
                        setattr(FAST, k, counted)
                    try:
                        out, g = run(model, masters, ids, ("compiled",), accept=to_next_stop)
                    finally:
                        for k, f in keep.items():
                            setattr(FAST, k, f)
                        FAST.FN.clear()
                    self.assertGreater(min(n.values()), 0)
                    np.testing.assert_array_equal(out.plan["drafts"], base[0].plan["drafts"])
                    self.assertLess(float((g - base[1]).norm() / base[1].norm()), tol)

    def test_a_wrong_layer_is_seen(self):
        model, masters, ids = setup("scan", dtype=torch.float32)
        base = run(model, masters, ids, (), accept=to_next_stop)[1]
        for name, i, j in (("gdn_layer", 6, 7), ("attn_layer", 5, 6)):       # A_log and dt_bias, q_norm and k_norm swapped
            keep = getattr(FAST, name)
            at = 5 if name == "gdn_layer" else 6

            def wrong(*a, _f=keep):
                a = list(a)
                w = list(a[at])
                w[i], w[j] = w[j], w[i]
                a[at] = tuple(w)
                return _f(*a)
            setattr(FAST, name, wrong)
            FAST.FN.clear()
            try:
                g = run(model, masters, ids, ("compiled",), accept=to_next_stop)[1]
            finally:
                setattr(FAST, name, keep)
                FAST.FN.clear()
            self.assertGreater(float((g - base).norm() / base.norm()), 1e-3, name)

    def test_environment_switch(self):
        self.assertEqual(FAST.from_env(None), {})
        on, off = FAST.from_env("on"), FAST.from_env("off")
        self.assertEqual(on["speed_opts"], list(FAST.OPTS))
        self.assertEqual({**on, **off}["speed_opts"], [])
        self.assertFalse({"compiled", "accept_fused"} & set(FAST.from_env("nocompile")["speed_opts"]))
        with self.assertRaises(ValueError):
            FAST.from_env("yes")
        need = {"target_snapshot": "x", "train_data": "x", "heldout_data": "x", "steps": 10}
        plain = T.validate(need)
        self.assertNotIn("speed_opts", plain)                     # off: not in the saved config
        fast = T.validate({**need, **on})
        for allowed in (T.RESUME_KEYS, T.SCHEDULE_KEYS):
            self.assertEqual(T.config_diff(plain, fast, allowed), [])
            self.assertEqual(T.config_diff(fast, plain, allowed), [])

    def test_own_acceptance(self):
        model, masters, ids = setup("scan")
        self.same(run(model, masters, ids, FAST.OPTS), run(model, masters, ids, ()))

    def test_a_wrong_count_is_seen(self):
        model, masters, ids = setup("scan")
        base = run(model, masters, ids, (), accept=to_next_stop)
        keep = LOSS.chunk_loss
        LOSS.chunk_loss = lambda *a, count=None, **k: keep(*a, count=None if count is None else count * 0 + 1, **k)
        try:
            _, g = run(model, masters, ids, ("aux_unique",), accept=to_next_stop)
        finally:
            LOSS.chunk_loss = keep
        self.assertGreater(float((g - base[1]).norm() / base[1].norm()), 1e-2)

    def test_every_option_is_used(self):
        model, masters, ids = setup("scan")
        for opt, name in (("gdn_shared", "state_at"), ("compiled", "rows"), ("accept_fused", "accept_dense")):
            keep, n = getattr(FAST, name), [0]

            def counted(*a, _f=keep, **k):
                n[0] += 1
                return _f(*a, **k)
            setattr(FAST, name, counted)
            try:
                run(model, masters, ids, (opt,))
                self.assertGreater(n[0], 0, opt)
                n[0] = 0
                run(model, masters, ids, ())
                self.assertEqual(n[0], 0, opt)
            finally:
                setattr(FAST, name, keep)

    def test_names(self):
        for bad in ("compiled", ["x"], ["compiled", "compiled"]):
            with self.assertRaises(ValueError):
                FAST.check(bad)
        self.assertEqual(DEFAULTS["speed_opts"], [])


if __name__ == "__main__":
    unittest.main()
