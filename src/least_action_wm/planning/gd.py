"""Gradient planner with bounds: Adam on the block torques, projection into [-u_max, u_max] after every step.

Model-agnostic: `objective(u_blocks)` maps (B, N) block torques to (B,) costs, and must be differentiable
(it rolls out the model or the oracle and applies `planning.cost`). Starts: the previous plan shifted by
`shift` blocks (zeros at the first decision), plus `n_starts - 1` uniform draws in the bounds; the best start wins.
"""
from __future__ import annotations

import torch


def warm_start(prev: torch.Tensor | None, n_blocks: int, shift: int = 2) -> torch.Tensor:
    """Previous plan (N,) or (E, N) moved forward by `shift` blocks (6 frames = 2 blocks of 3), new tail blocks at zero."""
    if prev is None:
        return torch.zeros(n_blocks)
    tail = prev[..., shift:shift + n_blocks]
    out = torch.zeros(*prev.shape[:-1], n_blocks, dtype=prev.dtype)
    out[..., :tail.shape[-1]] = tail
    return out


def plan_gd(objective, n_blocks, u_max, *, prev=None, n_starts=8, iters=100, lr=0.4, shift=2, generator=None,
            n_episodes=None, optimizer="adam"):
    """Returns (best plan (N,), its cost, cost history (iters, n_starts)).

    With `n_episodes=E`, plans E independent episodes in one batch: `prev` is (E, N) or None, the objective sees
    (E * n_starts, N) rows, episode-major, and the result is (plans (E, N), costs (E,), history).
    """
    E = n_episodes or 1
    w = warm_start(prev, n_blocks, shift).expand(E, n_blocks).reshape(E, 1, n_blocks).clamp(-u_max, u_max)
    rand = (torch.rand(E, n_starts - 1, n_blocks, generator=generator) * 2 - 1) * u_max
    u = torch.cat([w.to(rand.dtype), rand], 1).reshape(E * n_starts, n_blocks).requires_grad_(True)
    if optimizer == "lbfgs":
        # shortcut: one L-BFGS memory for all rows, so curvature mixes independent starts; per-row L-BFGS if it matters
        opt = torch.optim.LBFGS([u], lr=lr, max_iter=1, history_size=10)
    else:
        opt = torch.optim.Adam([u], lr=lr)
    hist = []

    def closure():
        opt.zero_grad()
        c = objective(u)
        c.sum().backward()  # rows are independent: the sum gives each its own gradient
        hist.append(c.detach())
        return c.sum()

    for _ in range(iters):
        opt.step(closure)
        with torch.no_grad():
            u.clamp_(-u_max, u_max)
    with torch.no_grad():
        final = objective(u).view(E, n_starts)
    best = final.argmin(1)
    plans = u.detach().view(E, n_starts, n_blocks)[torch.arange(E), best]
    costs = final[torch.arange(E), best]
    if n_episodes is None:
        return plans[0], float(costs[0]), torch.stack(hist) if hist else torch.empty(0)
    return plans, costs, torch.stack(hist) if hist else torch.empty(0)
