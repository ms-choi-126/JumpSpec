"""The JumpSpec branches and the training sequence against naive one-block-at-a-time references (tiny hybrid, float64).

Covers both GDN modes of the MASK rows, the proposer / acceptance / endpoint logic, the states of the drafted
tokens, the auxiliary block, chunking over anchors, the wiring of the loss and the refinement head, and every trainable gradient.
"""

from __future__ import annotations

import numpy as np
import torch

from _naive import naive_block, naive_join_state
from _util import close, setup
from jumpspec.model.config import HybridConfig
from jumpspec.model.jumpspec import JumpSpec, load_adapters, save_adapters
from jumpspec.model.hybrid import HybridLM
from jumpspec.train import distill_loss as LOSS
from jumpspec.train import jumpspec_step as STEP
from jumpspec.train.data import block_labels, sample_anchors

RHO = (1.3, 0.8, 1.1, 0.9)
AUX_RHO = (0.7, 1.4, 1.2, 0.6)


def make_model(mode: str, seed: int = 5) -> JumpSpec:
    cfg = HybridConfig.tiny()
    target = HybridLM.random(cfg, seed=seed, dtype=torch.float64)
    enc = JumpSpec(target, k=4, block=3, max_block=4, rank=4, alpha=8.0, bonus_rank=4, seed=1, gdn_mode=mode,
                 refine_head=dict(rank=16, message=8, topk=4))
    g = torch.Generator().manual_seed(99)
    with torch.no_grad():   # move every zero-initialised tensor off zero so each path carries signal
        for n, p in enc.trainable().items():
            if n.endswith("lora_b") or n.startswith("refine_head.writes") or n.endswith("predecessor_gate.weight"):
                p.copy_(torch.randn(p.shape, generator=g, dtype=p.dtype) * 0.3)
    return enc


def make_ids(enc: JumpSpec, P: int, T: int, seed: int = 0) -> np.ndarray:
    """A prompt, then tokens that are mostly the drafter's own slot-0 guess (so many rounds accept drafts)."""
    rng = np.random.default_rng(seed)
    V = enc.target.config.vocab_size
    ids = list(rng.integers(0, V - 1, size=P + 1))
    with torch.no_grad():
        for j in range(P, T - 1):
            if rng.random() < 0.75:
                t = torch.tensor(ids)
                rec = enc.context(t[:j])
                ctx = enc.capture(rec, [j - 1])
                pre = enc.mask_block(rec.resid[enc.join_layer][j - 1][None], [j - 1], torch.tensor([ids[j]]), ctx)
                ids.append(int(enc.logits(pre)[0, 0].argmax()))
            else:
                ids.append(int(rng.integers(0, V - 1)))
    return np.asarray(ids, dtype=np.int64)


def test_mask_block_matches_naive():
    setup()
    for mode in ("scan", "split"):
        enc = make_model(mode)
        ids = torch.randint(0, 96, (90,), generator=torch.Generator().manual_seed(3))
        rec = enc.context(ids)
        ends = np.array([0, 5, 63, 64, 70])
        bonus = ids[torch.as_tensor(ends + 1)]
        join_state = rec.resid[enc.join_layer][torch.as_tensor(ends)]
        got = enc.mask_block(join_state, ends, bonus, enc.capture(rec, ends))
        for j, e in enumerate(ends.tolist()):
            ref = naive_block(enc, ids, e, join_state[j], int(bonus[j]))
            close(got[j], ref, 1e-10, f"{mode} block at end {e}")


def test_verify_rows_fork_equals_causal_pass():
    setup()
    enc = make_model("scan")
    ids = torch.randint(0, 96, (80,), generator=torch.Generator().manual_seed(4))
    rec = enc.context(ids)
    ends = np.array([3, 40, 63])
    drafts = torch.randint(0, 96, (3, 3), generator=torch.Generator().manual_seed(5))
    got = enc.verify_rows_state(drafts, ends, enc.capture(rec, ends))
    for j, u in enumerate(ends.tolist()):
        for r in range(3):
            ref = naive_join_state(enc, torch.cat([ids[:u + 1], drafts[j, :r + 1]]))
            close(got[j, r], ref, 1e-10, f"verify row {r} after {u}")


def _naive_sequence(enc: JumpSpec, ids: np.ndarray, P: int, cfg: STEP.StepConfig, seed: int):
    """The whole sequence the slow way; returns (drafts, a, e, loss, stats, sums, aux stats, aux sums)."""
    T, B = len(ids), cfg.block
    u = sample_anchors(np.random.default_rng(seed), P, T, cfg.anchors, ns=B)
    t_ids = torch.as_tensor(ids)
    full = enc.target.context(t_ids, resid_layers=[enc.join_layer, enc.n])
    join_states = full.resid[enc.join_layer]
    drafts, a = np.zeros((len(u), B), dtype=np.int64), np.zeros(len(u), dtype=np.int64)
    main_states = []
    with torch.no_grad():
        for j, uu in enumerate(u.tolist()):
            if uu == P - 1:
                main_states.append(join_states[uu])
                continue
            pre = naive_block(enc, t_ids, uu - 1, join_states[uu - 1], int(ids[uu]))
            drafts[j] = enc.logits(pre).argmax(-1).numpy()
            ok = drafts[j] == ids[uu + 1: uu + 1 + B]
            a[j] = int(np.cumprod(ok).sum())
            main_states.append(naive_join_state(enc, torch.cat([t_ids[:uu + 1], torch.as_tensor(drafts[j])])))
    e = u + a
    span = np.arange(B)[None, :]
    pos = np.clip(e[:, None] + 1 + span, 0, T - 1)
    rows = np.unique(pos)
    with torch.no_grad():
        teacher = LOSS.make_teacher(enc.target.logits(full.resid[enc.n][torch.as_tensor(rows)]), k=cfg.accept_topk)
    ti = torch.as_tensor(np.searchsorted(rows, pos).reshape(-1))
    labels = torch.as_tensor(block_labels(ids, P, e, B))
    senders = torch.as_tensor(ids[pos])
    out = []
    total = 0.0
    for x0, rho, w in ((main_states, RHO, 1.0), ([join_states[x] for x in e.tolist()], AUX_RHO, cfg.aux_weight)):
        pre = torch.stack([naive_block(enc, t_ids, int(x), x0[j], int(ids[x + 1])) for j, x in enumerate(e.tolist())])
        loss, st, sm = LOSS.chunk_loss(enc.logits(pre), labels, teacher, ti, rho, head=enc.refine_head, pre=pre,
                                      senders=senders, lm_head_weight=enc.target.lm_head.weight,
                                      final_norm=enc.target.final_norm, accept_topk=cfg.accept_topk,
                                      refine_weight=cfg.refine_weight, mass_threshold=cfg.mass_threshold)
        total = total + w * loss
        out.append((st, sm))
    return drafts, a, e, total, out


def test_sequence_matches_naive():
    setup()
    for mode in ("scan", "split"):
        enc = make_model(mode)
        P, T = 8, 40
        ids = make_ids(enc, P, T)
        cfg = STEP.StepConfig(block=3, anchors=29, mask_chunk=4, propose_chunk=3, verify_chunk=5, aux_weight=0.7)
        params = enc.trainable()
        for p in params.values():
            p.grad = None
        got = STEP.sequence(enc, ids, P, np.random.default_rng(11), cfg, RHO, AUX_RHO)
        fast = {n: p.grad.clone() for n, p in params.items()}
        for p in params.values():
            p.grad = None
        drafts, a, e, loss, ((st, sm), (hst, hsm)) = _naive_sequence(enc, ids, P, cfg, 11)
        loss.backward()
        assert (got.plan["u"] == P - 1).any(), "the test should cover a start round"
        assert (got.plan["a"] > 0).sum() >= 5 and (got.plan["a"] == 0).sum() >= 3, got.plan["a"]
        assert np.array_equal(got.plan["drafts"], drafts) and np.array_equal(got.plan["e"], e), mode
        close(got.stats.vector(), st.vector(), 1e-10, f"{mode} stats")
        close(got.sums, sm, 1e-9, f"{mode} sums")
        close(got.aux_stats.vector(), hst.vector(), 1e-10, f"{mode} aux stats")
        close(got.aux_sums, hsm, 1e-9, f"{mode} aux sums")
        for n, p in params.items():
            close(fast[n], p.grad, 1e-8, f"{mode} grad {n}")
        assert got.rounds[0] == 29 and got.rounds[2] == a.sum()



def test_mask_chunk_does_not_change_the_loss_or_grads():
    """``mask_chunk`` is a speed knob only : doubling it gives the same
    fp64 stats, sums and gradients (chunks of 4 vs 8 vs all 29 anchors at once)."""
    setup()
    enc = make_model("scan")
    P, T = 8, 40
    ids = make_ids(enc, P, T)
    params = enc.trainable()
    runs = []
    for mc in (4, 8, 29):
        cfg = STEP.StepConfig(block=3, anchors=29, mask_chunk=mc, propose_chunk=3, verify_chunk=5, aux_weight=0.7)
        for q in params.values():
            q.grad = None
        o = STEP.sequence(enc, ids, P, np.random.default_rng(11), cfg, RHO, AUX_RHO)
        runs.append((o, {n: q.grad.clone() for n, q in params.items()}))
    (base, g0), rest = runs[0], runs[1:]
    for o, g in rest:
        assert np.array_equal(o.plan["e"], base.plan["e"])
        close(o.stats.vector(), base.stats.vector(), 1e-12, "stats")
        close(o.sums, base.sums, 1e-11, "sums")
        close(o.aux_sums, base.aux_sums, 1e-11, "aux sums")
        for n in g0:
            close(g[n], g0[n], 1e-11, f"grad {n}")

def test_adapter_checkpoint_roundtrip(tmp_path):
    setup()
    enc = make_model("scan")
    save_adapters(enc, tmp_path / "adapters.pt")
    target2 = HybridLM.random(HybridConfig.tiny(), seed=5, dtype=torch.float64)
    back = load_adapters(target2, tmp_path / "adapters.pt")
    a, b = enc.trainable(), back.trainable()
    assert list(a) == list(b)
    for n in a:
        assert torch.equal(a[n].detach(), b[n].detach()), n
    ids = torch.randint(0, 96, (30,), generator=torch.Generator().manual_seed(1))
    rec1, rec2 = enc.context(ids), back.context(ids)
    with torch.no_grad():
        x1 = enc.mask_block(rec1.resid[enc.join_layer][[10]], [10], ids[[11]], enc.capture(rec1, [10]))
        x2 = back.mask_block(rec2.resid[back.join_layer][[10]], [10], ids[[11]], back.capture(rec2, [10]))
    assert torch.equal(x1, x2)
