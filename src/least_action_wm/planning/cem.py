"""CEM planner, after `stable_worldmodel.solver.CEMSolver.solve` (commit 21446f1), on our cost and our block torques.

Kept from the library: Gaussian candidates around the mean, the mean forced in as candidate 0, unweighted top-k elites,
mean and population std re-estimated from the elites, a fixed iteration count, the elite mean returned as the plan,
the std reset at every solve, the mean warm-started from the previous plan. Taken from LeHami's port
(`plan_pendulum_swingup.py`, `cem_plan`), since the library works in normalised actions: initial std u_max / 2,
candidates clipped to [-u_max, u_max]. Same interface as `planning.gd.plan_gd`.
"""
from __future__ import annotations

import torch

from least_action_wm.planning.gd import warm_start


def fair_iters(gd_iters: int, samples: int, n_starts: int = 8) -> int:
    """CEM iterations at the gradient's budget: n_starts x gd_iters x 3 rollouts (protocol: a backprop step counts 2)."""
    rollouts = 3 * n_starts * gd_iters
    if rollouts % samples:
        raise ValueError(f"{samples} candidates do not divide the gradient's budget of {rollouts} rollouts")
    return rollouts // samples


def plan_cem(objective, n_blocks, u_max, *, prev=None, samples=300, iters=30, elites=30, shift=2, generator=None,
             n_episodes=None):
    """Returns (plan (N,), elite mean cost, history of the elite mean cost (iters, E)).

    With `n_episodes=E`, each episode keeps its own distribution; the objective sees (E * samples, N) rows,
    episode-major, and the result is (plans (E, N), costs (E,), history).
    """
    E = n_episodes or 1
    dtype = torch.get_default_dtype()
    mean = warm_start(prev, n_blocks, shift).expand(E, n_blocks).to(dtype).clamp(-u_max, u_max)
    std = torch.full((E, n_blocks), u_max / 2.0, dtype=dtype)
    hist = []
    with torch.no_grad():
        for _ in range(iters):
            cand = torch.randn(E, samples, n_blocks, generator=generator, dtype=dtype) * std[:, None] + mean[:, None]
            cand[:, 0] = mean
            cand.clamp_(-u_max, u_max)
            c = objective(cand.reshape(E * samples, n_blocks)).view(E, samples)
            vals, idx = torch.topk(c, elites, dim=1, largest=False)
            elite = cand[torch.arange(E)[:, None], idx]
            mean, std = elite.mean(1), elite.std(1, correction=0)
            hist.append(vals.mean(1))
    costs = hist[-1] if hist else torch.full((E,), float("nan"))
    if n_episodes is None:
        return mean[0], float(costs[0]), torch.stack(hist) if hist else torch.empty(0)
    return mean, costs, torch.stack(hist) if hist else torch.empty(0)
