"""The refinement head: transfer basis and codes, the init, refine, the chain, the checkpoint round trip."""

from __future__ import annotations

import numpy as np
import torch

from _util import close, setup
from jumpspec.model import refinement_head as HEAD

V, H, R, M = 60, 16, 8, 6


def _head(seed=0, dtype=torch.float64):
    return torch.randn(V, H, generator=torch.Generator().manual_seed(seed), dtype=dtype)


def test_basis_and_codes_against_numpy():
    W = _head()
    basis = HEAD.build_transfer_basis(W, R)
    w = W.numpy()
    n = w / np.linalg.norm(w, axis=1, keepdims=True)
    mu = n.mean(0)
    S = n.T @ n - V * np.outer(mu, mu)
    vals, vecs = np.linalg.eigh(S)
    order = np.argsort(vals)[::-1][:R]
    close(basis.values, vals[order], 1e-10, "eigenvalues")
    U = basis.directions.numpy()
    close(U.T @ U, np.eye(R), 1e-12, "orthonormal")
    close(S @ U, U * basis.values.numpy()[None, :], 1e-9, "eigenvectors")
    pick = np.abs(U).argmax(0)
    assert (U[pick, np.arange(R)] > 0).all(), "sign rule"
    codes = HEAD.transfer_codes(W, basis, rows=np.arange(V))
    ref = (n - mu) @ U / np.sqrt(basis.values.numpy())
    ref = ref / np.linalg.norm(ref, axis=1, keepdims=True)
    close(codes, ref, 1e-12, "codes")
    out = torch.empty(V, R, dtype=torch.float32)
    close(HEAD.transfer_codes(W, basis, out=out), ref, 1e-6, "codes into out")
    # whitening: the unnormalized projections have identity covariance
    proj = (n - mu) @ U / np.sqrt(basis.values.numpy())
    close(proj.T @ proj, np.eye(R), 1e-9, "whitened")


def test_init_values_and_refine_at_init():
    setup()
    W = _head(1)
    head = HEAD.attach(W, 20260923, refine_layer=63, rank=R, message=M, topk=5)
    U = head.basis.directions
    close(head.readouts["63"].weight, U.T, 0, "readout")
    assert float(head.writes["63"].weight.detach().abs().max()) == 0.0
    assert float(head.predecessor_gate.weight.detach().abs().max()) == 0.0 and float(head.bias.detach().abs().max()) == 0.0
    seed = HEAD.init_seed(HEAD.refine_head_seed(20260923))
    assert HEAD.refine_head_seed(20260923) == int(np.random.default_rng([0x2C1C, 20260923]).integers(0, 2 ** 62))
    g = torch.Generator().manual_seed(seed)
    b = 1.0 / np.sqrt(R)
    for lin in (head.message, head.receiver_gate):
        close(lin.weight, (torch.rand(lin.weight.shape, generator=g, dtype=torch.float64) * 2 - 1) * b, 0, "draw")
    assert all(p.requires_grad for p in head.parameters())
    h = torch.randn(3, 4, H, dtype=torch.float64)
    snd = torch.randint(0, V, (3, 4))

    def norm(x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)

    close(head.refine(h, snd, norm), norm(h), 0, "zero write")
    # global RNG untouched by attach
    torch.manual_seed(5)
    a = torch.rand(3)
    torch.manual_seed(5)
    HEAD.attach(W, 1, refine_layer=63, rank=R, message=M, topk=5)
    assert torch.equal(torch.rand(3), a)


def test_refine_formula():
    setup()
    W = _head(2)
    head = HEAD.attach(W, 7, refine_layer=3, rank=R, message=M, topk=5)
    g = torch.Generator().manual_seed(3)
    with torch.no_grad():
        for p in head.parameters():
            p.add_(torch.randn(p.shape, generator=g, dtype=torch.float64) * 0.5)
    h = torch.randn(2, 5, H, generator=g, dtype=torch.float64)
    snd = torch.randint(0, V, (2, 5), generator=g)
    # the feature is normalized in float32 and the rms scale taken in float32
    f = (np.sqrt(R) * torch.nn.functional.normalize((h @ head.readouts["3"].weight.T).float(), dim=-1)).double()
    pv = np.sqrt(R) * head.codes[snd]
    gate = torch.sigmoid(f @ head.receiver_gate.weight.T + pv @ head.predecessor_gate.weight.T + head.bias)
    delta = (gate * (pv @ head.message.weight.T)) @ head.writes["3"].weight.T
    want = h + (h.float().norm(dim=-1, keepdim=True) / np.sqrt(H)).double() * delta
    close(head.refine(h, snd, lambda x: x), want, 1e-12, "refine")


def test_select_chain_bruteforce():
    setup()
    g = torch.Generator().manual_seed(4)
    P, K = 5, 4
    scores = torch.randn(3, P, K, K, generator=g)
    cand = torch.randint(0, V, (3, P, K), generator=g)
    got = HEAD.select_chain(scores, cand)
    for a in range(3):
        lane, ids = 0, []
        for pos in range(P):
            j = int(scores[a, pos, lane].argmax())
            ids.append(int(cand[a, pos, j]))
            lane = j
        assert got[a].tolist() == ids
    lanes = HEAD.chain_lanes(torch.tensor([7, 8, 9]), cand)
    assert lanes.shape == cand.shape and (lanes[:, 0] == torch.tensor([7, 8, 9])[:, None]).all()
    assert torch.equal(lanes[:, 1:], cand[:, :-1])


def test_topk_candidates_argmax_first():
    z = torch.tensor([[1.0, 5.0, 5.0, 2.0, 5.0], [0.0, 1.0, 2.0, 3.0, 4.0]])
    c = HEAD.topk_candidates(z, 3)
    assert c[0, 0] == z[0].argmax() and sorted(c[0].tolist()) == [1, 2, 4]
    assert c[1].tolist() == [4, 3, 2]


def test_checkpoint_roundtrip():
    setup()
    W = _head(3, torch.float32)
    head = HEAD.attach(W, 11, refine_layer=63, rank=R, message=M, topk=5)
    with torch.no_grad():
        head.writes["63"].weight.normal_()
    state, meta = head.checkpoint_state(), head.meta()
    back = HEAD.attach_from_checkpoint(W, 11, state, meta, refine_layer=63)
    for (n, a), (_, b) in zip(head.state_dict().items(), back.state_dict().items()):
        assert torch.equal(a, b), n
    assert torch.equal(head.codes, back.codes)
    try:
        HEAD.attach_from_checkpoint(W + 0.01, 11, state, meta, refine_layer=63)
    except ValueError:
        pass
    else:
        raise AssertionError("another head accepted")
