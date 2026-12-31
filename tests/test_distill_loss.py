"""The distillation loss: analytic gradients vs autograd re-statements, the normaliser, a full chunk vs a float64 reference."""

from __future__ import annotations


import torch
import torch.nn.functional as F

from _util import close, setup
from jumpspec.model import refinement_head as HEAD
from jumpspec.train import distill_loss as D

V, B, A, H = 40, 5, 4, 16


def _case(seed=0, dtype=torch.float64, ignore_tail=True):
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(A * B, V, generator=g, dtype=dtype) * 2.0
    U = A * B + 2
    t_logits = torch.randn(U, V, generator=g, dtype=dtype) * 2.0
    t_index = torch.randperm(U, generator=g)[:A * B]
    labels = torch.randint(0, V, (A, B), generator=g)
    # make some labels the student's / teacher's argmax so a0 is not tiny
    labels[0] = logits.view(A, B, V)[0].argmax(-1)
    if ignore_tail:
        labels[1, 3:] = D.IGNORE
        labels[2, 1] = D.IGNORE           # a hole: slots after it are unsupervised too
    return logits, t_logits, t_index, labels


def _agreement_bruteforce(p, q, S):
    """A over the ids S of each row: sum_x 1 / sum_y max(p_y / p_x, q_y / q_x) (x with p_x > 0, q_x > 1e-30)."""
    out = []
    for n in range(p.shape[0]):
        tot = 0.0
        for x in sorted(set(S[n].tolist())):
            if p[n, x] > 0 and q[n, x] > 1e-30:
                tot += 1.0 / torch.maximum(p[n] / p[n, x], q[n] / q[n, x]).sum()
        out.append(tot)
    return torch.tensor(out, dtype=torch.float64)


def _reach(acc, sup):
    r = torch.ones_like(acc)
    for m in range(1, acc.shape[1]):
        r[:, m] = r[:, m - 1] * (acc[:, m - 1].clamp(0, 1) * sup[:, m - 1])
    return r * sup


def test_backbone_gradient_matches_autograd():
    setup()
    logits, t_logits, t_index, labels = _case()
    teacher = D.make_teacher(t_logits, 16)
    sup = D.supervised(labels)
    rho = (0.7, 1.3)
    s = (0.5 / rho[0], 0.5 / rho[1])
    z = logits.clone().requires_grad_(True)
    out = D.backbone_rows(z, labels.reshape(-1), sup.reshape(-1), B, teacher, t_index, s, k=16, topk=16, slice_rows=8)
    out.loss.backward()
    # reference: float64 autograd of sum s0 r0 l0 + s1 r1 l1 with r from brute-force agreements
    z2 = logits.clone().requires_grad_(True)
    q = z2.softmax(-1)
    p = t_logits[t_index].softmax(-1)
    y = torch.where(labels.reshape(-1) == D.IGNORE, 0, labels.reshape(-1))
    valid = (labels.reshape(-1) != D.IGNORE)
    supv = (sup.reshape(-1) & valid).double()
    l0 = -torch.log(q.gather(-1, y[:, None])[:, 0])
    l1 = -(p * torch.log(q)).sum(-1)
    with torch.no_grad():
        S = torch.cat([t_logits[t_index].topk(16, -1).indices, logits.topk(16, -1).indices], -1)
        a1 = _agreement_bruteforce(p, q.detach(), S)
        a0 = q.detach().gather(-1, y[:, None])[:, 0]
        r0 = _reach(a0.view(A, B), supv.view(A, B)).reshape(-1)
        r1 = _reach(a1.view(A, B), supv.view(A, B)).reshape(-1)
    ref = (s[0] * r0 * l0).sum() + (s[1] * r1 * l1).sum()
    ref.backward()
    close(out.a1, a1, 1e-12, "agreement")
    close(out.r0, r0, 1e-12, "reach 0")
    close(out.r1, r1, 1e-12, "reach 1")
    close(out.loss, ref, 1e-12, "loss")
    close(z.grad, z2.grad, 1e-12, "grad")
    # the truncation bound: sum min(p, q) - the part A's ids account for, >= the true remainder
    full = _agreement_bruteforce(p, q.detach(), torch.arange(V).expand(A * B, V))
    assert bool((full - out.a1 <= out.bound + 1e-12).all()) and bool((full >= out.a1 - 1e-12).all())


def test_backbone_float32_matches_float64():
    setup()
    logits, t_logits, t_index, labels = _case(seed=1)
    sup = D.supervised(labels).reshape(-1)
    outs = []
    for dt in (torch.float32, torch.float64):
        z = logits.to(dt).requires_grad_(True)
        o = D.backbone_rows(z, labels.reshape(-1), sup, B, D.make_teacher(t_logits.to(dt)), t_index, (0.4, 0.6))
        o.loss.backward()
        outs.append((o.loss.detach(), z.grad))
    close(outs[0][0], outs[1][0], 1e-5, "loss f32")
    close(outs[0][1], outs[1][1], 1e-5, "grad f32")


def test_accept_support_exact():
    setup()
    g = torch.Generator().manual_seed(2)
    p = torch.randn(6, V, generator=g, dtype=torch.float64).softmax(-1)
    cand = torch.stack([torch.randperm(V, generator=g)[:7] for _ in range(6)])
    qc = torch.randn(6, 7, generator=g, dtype=torch.float64).softmax(-1)
    qfull = torch.zeros(6, V, dtype=torch.float64).scatter(-1, cand, qc)
    want = _agreement_bruteforce(p, qfull, cand)
    close(D.accept_support(p.gather(-1, cand), qc, p.sum(-1)), want, 1e-12, "accept_support")


def test_refine_terms_match_autograd():
    setup()
    g = torch.Generator().manual_seed(3)
    K, n = 6, A * B
    scores = torch.randn(n, K, generator=g, dtype=torch.float32)
    cand = torch.stack([torch.randperm(V, generator=g)[:K] for _ in range(n)])
    labels = torch.randint(0, V, (A, B), generator=g)
    labels[0] = cand.view(A, B, K)[0, :, 2]               # covered
    labels[1, 2:] = D.IGNORE
    sup = D.supervised(labels).reshape(-1)
    t_logits = torch.randn(n, V, generator=g, dtype=torch.float64) * 2
    t_lse = torch.logsumexp(t_logits, -1)
    tcand = t_logits.gather(-1, cand)
    mass = (tcand - t_lse[:, None]).exp().sum(-1)
    mass[3] = 1e-6                                       # not eligible
    psum = torch.ones(n, dtype=torch.float64)
    sc = scores.clone().requires_grad_(True)
    rt = D.refine_terms(sc, cand, labels.reshape(-1), sup, tcand, t_lse, mass, psum, B, (0.9, 1.1), 1e-4)
    rt.loss.backward()
    s2 = scores.double().clone().requires_grad_(True)
    logq = s2.log_softmax(-1)
    lab = labels.reshape(-1)
    valid = lab != D.IGNORE
    hit = cand == torch.where(valid, lab, 0)[:, None]
    cov = hit.any(-1) & valid
    l0 = torch.where(cov, -(logq * hit).sum(-1), torch.zeros(n, dtype=torch.float64))
    l1 = -(tcand.softmax(-1) * logq).sum(-1)
    elig = (mass > 1e-4) & valid
    with torch.no_grad():
        q = logq.exp()
        a0 = torch.where(cov, (q * hit).sum(-1), torch.zeros(n, dtype=torch.float64))
        p = (t_logits - t_lse[:, None]).exp()
        qfull = torch.zeros(n, V, dtype=torch.float64).scatter(-1, cand, q)
        a1 = _agreement_bruteforce(p, qfull, cand)
        supv = (sup & valid).double().view(A, B)
        r0 = _reach(a0.view(A, B), supv).reshape(-1)
        r1 = _reach(a1.view(A, B), supv).reshape(-1)
    ref = (0.9 * r0 * cov * l0).sum() + (1.1 * r1 * elig * l1).sum()
    ref.backward()
    close(rt.a1, a1, 1e-12, "refined agreement")
    close(rt.loss, ref, 1e-12, "refined loss")
    close(sc.grad, s2.grad, 1e-6, "refined grad")


def test_normaliser_update_by_hand():
    st = D.initial_norm_state()
    assert D.norm_used(st) == (1.0, 1.0, 1.0, 1.0)
    sums = D.zero_sums()
    sums[D.SUM_INDEX["R0"]], sums[D.SUM_INDEX["R1"]] = 30.0, 20.0
    sums[D.SUM_INDEX["Rr0"]], sums[D.SUM_INDEX["Rr1"]] = 0.5, 0.0          # m = 0.005 < floor, 0
    st = D.norm_update(st, sums, 100.0)
    assert st["ema"] == [0.3, 0.2, None, None] and st["last"] == [0.3, 0.2, None, None]
    assert D.norm_used(st) == (0.3, 0.2, 1.0, 1.0)
    sums[D.SUM_INDEX["R0"]] = 100.0                                          # m = 1.0
    sums[D.SUM_INDEX["Rr0"]] = 2.0                                           # m = 0.02 >= floor: seeds
    st = D.norm_update(st, sums, 100.0)
    ema0 = 0.9 * 0.3 + 0.1 * 1.0
    assert abs(st["ema"][0] - ema0) < 1e-15 and st["last"][0] == 1.0
    assert abs(st["ema"][1] - 0.2) < 1e-15 and st["ema"][2] == 0.02
    rho = D.norm_used(st)
    assert abs(rho[0] - max(ema0, 1.0 / 2.0)) < 1e-15                      # clamp: m_last / rho <= 2
    assert rho[2] == 0.02 and rho[3] == 1.0
    import json

    assert json.loads(json.dumps(st)) == st


def test_check_recipe():
    D.check_recipe({})
    D.check_recipe(dict(D.RECIPE))
    for bad in ({"refine_head_mass_threshold": 0.5}, {"refine_head_topk": 8}, {"temperature_weights": [1.0, 0.0]}):
        try:
            D.check_recipe(bad)
        except ValueError:
            continue
        raise AssertionError(f"{bad} accepted")


def _head_and_rows(seed=5, dtype=torch.float64):
    g = torch.Generator().manual_seed(seed)
    W = torch.randn(V, H, generator=g, dtype=dtype)
    norm_w = torch.randn(H, generator=g, dtype=dtype) * 0.1
    head = HEAD.attach(W, 1234, refine_layer=7, rank=8, message=6, topk=6, dtype=dtype)
    with torch.no_grad():                     # move off the zero-write init so every parameter gets a gradient
        for p in head.parameters():
            p.add_(torch.randn(p.shape, generator=g, dtype=dtype) * 0.3)

    def final_norm(x):
        xf = x.to(torch.float64) if x.dtype == torch.float64 else x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6) * (1 + norm_w.to(xf.dtype))).to(x.dtype)

    pre = torch.randn(A, B, H, generator=g, dtype=dtype)
    return W, head, final_norm, pre


def test_chunk_loss_matches_float64_reference():
    setup()
    W, head, final_norm, pre0 = _head_and_rows()
    _, t_logits, t_index, labels = _case(seed=6)
    labels[0] = F.linear(final_norm(pre0), W)[0].argmax(-1)
    senders = torch.randint(0, V, (A, B), generator=torch.Generator().manual_seed(9))
    rho = (0.8, 1.2, 0.6, 1.5)
    teacher = D.make_teacher(t_logits)
    pre = pre0.clone().requires_grad_(True)
    logits = F.linear(final_norm(pre), W)
    loss, stats, sums = D.chunk_loss(logits, labels, teacher, t_index, rho, head=head, pre=pre, senders=senders,
                                     lm_head_weight=W, final_norm=final_norm)
    loss.backward()
    g_pre = pre.grad.clone()
    g_head = {n: p.grad.clone() for n, p in head.named_parameters()}
    for p in head.parameters():
        p.grad = None
    # reference: one float64 autograd graph of the whole objective with brute-force agreements
    pre2 = pre0.clone().requires_grad_(True)
    z = F.linear(final_norm(pre2), W).reshape(-1, V)
    q = z.softmax(-1)
    p = t_logits[t_index].softmax(-1)
    lab = labels.reshape(-1)
    valid = lab != D.IGNORE
    y = torch.where(valid, lab, 0)
    supv = (D.supervised(labels).reshape(-1) & valid).double()
    l0 = -q.gather(-1, y[:, None])[:, 0].log()
    l1 = -(p * q.log()).sum(-1)
    K = 6
    with torch.no_grad():
        S = torch.cat([t_logits[t_index].topk(16, -1).indices, z.topk(16, -1).indices], -1)
        a1 = _agreement_bruteforce(p, q, S)
        a0 = q.gather(-1, y[:, None])[:, 0]
        r0 = _reach(a0.view(A, B), supv.view(A, B)).reshape(-1)
        r1 = _reach(a1.view(A, B), supv.view(A, B)).reshape(-1)
        cand = z.topk(K, -1).indices
    bb = (0.5 / rho[0] * r0 * l0).sum() + (0.5 / rho[1] * r1 * l1).sum()
    refined = head.refine(pre2, senders, final_norm).reshape(-1, H)
    scores = (refined[:, None, :] * W[cand]).sum(-1).float().double()   # candidate_scores returns float32
    logq = scores.log_softmax(-1)
    hit = cand == y[:, None]
    cov = hit.any(-1) & valid
    rl0 = torch.where(cov, -(logq * hit).sum(-1), torch.zeros_like(l0))
    tc = t_logits[t_index].gather(-1, cand)
    rl1 = -(tc.softmax(-1) * logq).sum(-1)
    pfull = p
    mass = pfull.gather(-1, cand).sum(-1)
    elig = (mass > 1e-4) & valid
    with torch.no_grad():
        qq = logq.exp()
        ra0 = torch.where(cov, (qq * hit).sum(-1), torch.zeros_like(l0))
        ra1 = _agreement_bruteforce(pfull, torch.zeros(A * B, V, dtype=torch.float64).scatter(-1, cand, qq), cand)
        rr0 = _reach(ra0.view(A, B), supv.view(A, B)).reshape(-1)
        rr1 = _reach(ra1.view(A, B), supv.view(A, B)).reshape(-1)
    w = 2.262235
    ref = bb + (w * 0.5 / rho[2] * rr0 * cov * rl0).sum() + (w * 0.5 / rho[3] * rr1 * elig * rl1).sum()
    ref.backward()
    close(loss, ref, 1e-11, "chunk loss")
    close(g_pre, pre2.grad, 1e-10, "grad pre")
    for n, p_ in head.named_parameters():
        close(g_head[n], p_.grad, 1e-10, f"grad {n}")
    # stats and sums
    assert float(stats.n_valid) == float(valid.sum())
    assert float(sums[D.BASE_INDEX["sup_slots"]]) == float(supv.sum())
    assert float(sums[D.BASE_INDEX["anchors"]]) == A
    close(sums[D.SUM_INDEX["R1"]], r1.sum(), 1e-12, "R1")
    close(sums[D.SUM_INDEX["Rr0"]], (rr0 * cov * supv).sum(), 1e-12, "Rr0")
    close(sums[D.SUM_INDEX["G"]] + sums[D.SUM_INDEX["Gr"]], ref, 1e-11, "G + Gr")
    st = D.norm_update(D.initial_norm_state(), sums, float(stats.n_valid))
    rec = D.step_record(sums, rho, float(stats.n_valid), B, st)
    assert abs(rec["objective_grad"] - float(ref.detach()) / float(valid.sum())) < 1e-10
