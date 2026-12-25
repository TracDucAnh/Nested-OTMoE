"""Entropic optimal transport (Cuturi, NeurIPS 2013), log-domain, batched, with masks.

    min_{pi in Pi(a, b)}  <C, pi> - eps * H(pi) + rho * KL(pi || pi0)

The KL prior folds into the Gibbs kernel: log K = (-C + rho * log pi0) / (eps + rho), and Sinkhorn runs with
the effective temperature eps + rho. Zero-mass entries of a / b (padding) are handled exactly (-inf duals).
"""

from typing import Optional, Tuple

import torch


def sinkhorn_log(log_kernel: torch.Tensor, a: torch.Tensor, b: torch.Tensor, n_iters: int = 50,
                 tol: float = 0.0) -> torch.Tensor:
    """log_kernel [..., n, m]; a [..., n], b [..., m] nonnegative with equal mass. Returns the plan [..., n, m]."""
    log_a = torch.where(a > 0, a.clamp_min(1e-38).log(), torch.full_like(a, float("-inf")))
    log_b = torch.where(b > 0, b.clamp_min(1e-38).log(), torch.full_like(b, float("-inf")))
    u = torch.zeros_like(log_a)
    v = torch.where(b > 0, torch.zeros_like(log_b), log_b)
    for _ in range(n_iters):
        u = log_a - torch.logsumexp(log_kernel + v.unsqueeze(-2), dim=-1)
        u = torch.nan_to_num(u, nan=float("-inf"))
        v_new = log_b - torch.logsumexp(log_kernel + u.unsqueeze(-1), dim=-2)
        v_new = torch.nan_to_num(v_new, nan=float("-inf"))
        if tol > 0:
            delta = (v_new - v).abs()
            done = torch.where(torch.isfinite(delta), delta, torch.zeros_like(delta)).max() < tol
            v = v_new
            if done:
                break
        else:
            v = v_new
    return torch.exp(u.unsqueeze(-1) + log_kernel + v.unsqueeze(-2))


def entropic_ot(cost: torch.Tensor, a: torch.Tensor, b: torch.Tensor, eps: float, n_iters: int = 50,
                log_prior: Optional[torch.Tensor] = None, rho: float = 0.0, tol: float = 0.0
                ) -> Tuple[torch.Tensor, torch.Tensor]:
    """-> (plan, transport cost <C, plan>) -- the "Sinkhorn distance" d_C^eps of Cuturi (2013)."""
    if log_prior is not None and rho > 0:
        log_kernel = (-cost + rho * log_prior) / (eps + rho)
    else:
        log_kernel = -cost / eps
    plan = sinkhorn_log(log_kernel, a, b, n_iters, tol)
    return plan, (plan * cost).sum(dim=(-2, -1))


def uniform_marginals(mask: torch.Tensor) -> torch.Tensor:
    """mask [..., n] (bool/0-1) -> uniform distribution over the valid entries."""
    m = mask.float()
    return m / m.sum(dim=-1, keepdim=True).clamp_min(1.0)


def diagonal_log_prior(mask_a: torch.Tensor, mask_b: torch.Tensor, tension: float = 4.0) -> torch.Tensor:
    """fast_align-style diagonal prior over token pairs (Dyer et al., 2013):
    pi0(i, j) ∝ exp(-tension * |i/n - j/m|), with n, m the valid lengths. Returns log pi0 [..., n, m]
    (unnormalized; normalization only shifts the duals)."""
    n = mask_a.float().sum(-1, keepdim=True).clamp_min(1.0)
    m = mask_b.float().sum(-1, keepdim=True).clamp_min(1.0)
    pos_a = (torch.arange(mask_a.shape[-1], device=mask_a.device).float() + 0.5) / n  # [..., Ta]
    pos_b = (torch.arange(mask_b.shape[-1], device=mask_b.device).float() + 0.5) / m  # [..., Tb]
    return -tension * (pos_a.unsqueeze(-1) - pos_b.unsqueeze(-2)).abs()


def routing_cost(q_t: torch.Tensor, cost: torch.Tensor, q_a: torch.Tensor, centered: bool = True) -> torch.Tensor:
    """q_t [N, T, E], cost C^l [E, E], q_a [N, T', E] -> token cost kappa [N, T, T'] of the micro OT.

    centered: q^T C q' - 1/2 q^T C q - 1/2 q'^T C q' = 1/2 ||mu(q) - mu(q')||^2 (C = 1 - cos of the router rows),
    0 iff the routings match. raw (v1): q^T C q', linear in q, so minimized by a one-hot routing."""
    kappa = q_t @ cost @ q_a.transpose(1, 2)
    if not centered:
        return kappa
    self_t = 0.5 * ((q_t @ cost) * q_t).sum(-1)    # [N, T]
    self_a = 0.5 * ((q_a @ cost) * q_a).sum(-1)    # [N, T']
    return (kappa - self_t.unsqueeze(2) - self_a.unsqueeze(1)).clamp_min(0.0)
