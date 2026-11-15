"""Gradient planner with bounds: Adam on the block torques, projection into [-u_max, u_max] after every step.

Model-agnostic: `objective(u_blocks)` maps (B, N) block torques to (B,) costs, and must be differentiable
(it rolls out the model or the oracle and applies `planning.cost`). Starts: the previous plan shifted by
`shift` blocks (zeros at the first decision), plus `n_starts - 1` uniform draws in the bounds; the best start wins.
"""
from __future__ import annotations

import torch


def warm_start(prev: torch.Tensor | None, n_blocks: int, shift: int = 2) -> torch.Tensor:
    """Previous plan moved forward by `shift` blocks (6 frames = 2 blocks of 3), new tail blocks at zero."""
    out = torch.zeros(n_blocks)
    if prev is not None:
        tail = prev[shift:shift + n_blocks]
        out[:len(tail)] = tail
    return out


def plan_gd(objective, n_blocks, u_max, *, prev=None, n_starts=8, iters=100, lr=0.4, shift=2, generator=None):
    """Returns (best plan (N,), its cost, cost history (iters, n_starts))."""
    rand = (torch.rand(n_starts - 1, n_blocks, generator=generator) * 2 - 1) * u_max
    u = torch.cat([warm_start(prev, n_blocks, shift)[None].clamp(-u_max, u_max), rand]).requires_grad_(True)
    opt = torch.optim.Adam([u], lr=lr)
    hist = []
    for _ in range(iters):
        opt.zero_grad()
        c = objective(u)
        c.sum().backward()  # starts are independent: the sum gives each its own gradient
        opt.step()
        with torch.no_grad():
            u.clamp_(-u_max, u_max)
        hist.append(c.detach())
    with torch.no_grad():
        final = objective(u)
    best = int(final.argmin())
    return u.detach()[best], float(final[best]), torch.stack(hist)
