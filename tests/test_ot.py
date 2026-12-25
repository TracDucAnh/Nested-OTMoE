import numpy as np
import torch

from otmoe.methods.nested_otmoe.macro import MacroConfig, build_mixture, normalized_dissimilarity, pairwise_wasserstein
from otmoe.methods.nested_otmoe.ot import diagonal_log_prior, entropic_ot, uniform_marginals
from otmoe.methods.nested_otmoe.probing import ProbeResult, cosine_cost


def test_sinkhorn_marginals_with_padding():
    torch.manual_seed(0)
    cost = torch.rand(3, 5, 6)
    mask_a = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1], [1, 0, 0, 0, 0]])
    mask_b = torch.tensor([[1, 1, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1], [1, 1, 1, 0, 0, 0]])
    a, b = uniform_marginals(mask_a), uniform_marginals(mask_b)
    plan, value = entropic_ot(cost, a, b, eps=0.05, n_iters=500)
    assert torch.isfinite(plan).all()
    assert torch.allclose(plan.sum(-1), a, atol=1e-4)
    assert torch.allclose(plan.sum(-2), b, atol=1e-4)
    assert (plan[mask_a == 0] == 0).all()
    assert torch.allclose(value, (plan * cost).sum((-2, -1)))


def test_ot_prefers_matching_tokens():
    # identity-like cost: the plan should be (close to) the permutation with zero cost
    cost = 1 - torch.eye(4)[[2, 0, 3, 1]]
    a = b = torch.full((4,), 0.25)
    plan, value = entropic_ot(cost, a, b, eps=0.01, n_iters=300)
    assert value < 1e-3
    prior = diagonal_log_prior(torch.ones(1, 4), torch.ones(1, 4))
    plan_p, _ = entropic_ot(torch.zeros(1, 4, 4), a[None], b[None], eps=1.0, n_iters=300, log_prior=prior, rho=5.0)
    assert plan_p[0].diagonal().sum() > 0.25 + 1e-3  # diagonal prior moves mass to the diagonal


def test_wasserstein_and_mixture():
    rng = np.random.default_rng(0)
    E, L = 6, 2
    base = rng.dirichlet(np.ones(E), size=L)
    near = 0.9 * base + 0.1 * rng.dirichlet(np.ones(E), size=L)
    far = rng.dirichlet(np.ones(E) * 0.2, size=L)
    sig = np.stack([base, near, far, base * 0 + 1.0 / E])
    cost = cosine_cost(torch.randn(L, E, 8))
    W = pairwise_wasserstein(sig, cost, eps=0.05, n_iters=300)
    assert np.allclose(W, W.transpose(0, 2, 1)) and (np.diagonal(W, axis1=1, axis2=2) == 0).all()
    D = normalized_dissimilarity(W)
    assert D[0, 1] < D[0, 2]  # the perturbed copy is closer than an unrelated distribution

    probe = ProbeResult(["a", "b", "c", "d"], [0, 1], sig, np.array([1.0, 1.1, 0.5, 2.0]), np.array([2.0, 2.5, 1.0, 3.0]),
                        np.ones(4))
    mix = build_mixture(probe, D, MacroConfig(eta_quantile=0.75, delta=0.1, max_anchors=2))
    assert mix.eligible == [True, True, True, False] and mix.flag("d")
    assert mix.weights["c"] == {}            # the most competent language has no teacher
    for t in ["a", "b", "d"]:
        w = mix.weights[t]
        assert t not in w and "d" not in w  # never self, never an ineligible anchor
        assert abs(sum(w.values()) - 1) < 1e-9
        assert 1 <= len(mix.significant[t]) <= 2
    assert mix.anchors_for("d", {"a", "b"})  # renormalized over the anchors present in a tuple
    assert abs(sum(mix.anchors_for("d", {"a", "b"}).values()) - 1) < 1e-9


def test_centered_routing_cost_is_zero_iff_the_routings_match():
    import torch.nn.functional as F

    from otmoe.methods.nested_otmoe.objective import routing_cost

    # 2 experts at distance 1, teacher routing (0.6, 0.4)
    C = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
    teacher, onehot = torch.tensor([[[0.6, 0.4]]]), torch.tensor([[[1.0, 0.0]]])
    raw = lambda q: (q @ C @ teacher.transpose(1, 2)).item()            # noqa: E731   plain expected cost
    cen = lambda q: routing_cost(q, C, teacher).item()                  # noqa: E731
    assert abs(raw(teacher) - 0.48) < 1e-6 and abs(raw(onehot) - 0.40) < 1e-6   # plain: one-hot beats copying
    assert cen(teacher) < 1e-7 < cen(onehot)                                       # centered: copying is optimal
    # in general: 1/2 ||mu(q) - mu(q')||^2 with mu(q) = sum_e q_e r_e / ||r_e||
    torch.manual_seed(0)
    r = torch.randn(5, 16)
    q, qa = F.softmax(torch.randn(2, 3, 5), -1), F.softmax(torch.randn(2, 4, 5), -1)
    mu, mua = q @ F.normalize(r, dim=-1), qa @ F.normalize(r, dim=-1)
    expect = 0.5 * ((mu[:, :, None] - mua[:, None]) ** 2).sum(-1)
    assert torch.allclose(routing_cost(q, cosine_cost(r), qa), expect, atol=1e-5)

