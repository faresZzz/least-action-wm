"""GRASP planner, after `GRASPSolver.solve` of le-wm-grasp (commit 94be3c4, MIT), on our cost and our block torques.

Kept from the official code: virtual states s_1 .. s_{N-1} between the observed state s_0 and the goal g, started on
the straight line; one Adam over the virtual states (lr_s) and the actions (lr_a); the relaxed loss

    sum_t d(f(sg(s_t), u_t), s_{t+1}) + w sum_t d(f(sg(s_t), u_t), g),   s_N = g,

where the state fed to every step is cut from the gradient (sg), so each step only backpropagates through itself;
Langevin noise on the virtual states after every step; every `interval` steps a sync: `sync_steps` Adam steps
(lr sync_lr) on the full rollout cost, then a fresh Adam for the relaxed phase. Added (protocol): d is our goal
distance (normalised by sigma), our effort term enters both losses (times N in the relaxed one, where the goal
distance is summed over the N steps), every action is projected into [-u_max, u_max]
after every step, and several starts (the shifted previous plan + uniform draws) run side by side, the best kept on
the full cost, as in `plan_gd`. Left out: the CEM sync and the decay schedule (both off by default upstream).
Same interface as `plan_gd`, plus `step` and the states.
"""
from __future__ import annotations

import torch

from least_action_wm.planning.cost import effort_cost, goal_cost
from least_action_wm.planning.gd import warm_start


def relaxed_loss(step, s0, sv, g, u, lam, sigma=1.0, sigma_min=0.0, goal_weight=1.0, u_past=None):
    """Per-row relaxed loss. s0, g: (R, D); sv: (R, N - 1, D) virtual states; u: (R, N) block torques -> (R,).

    step(s, u, u_prev, last) sees each block's state, torque, the torque of the block before (u_past (R,) for the
    first; part of the state, so cut from the gradient like it) and whether it is the plan's last block.
    """
    R, N = u.shape
    s = torch.cat([s0[:, None], sv, g[:, None]], 1)  # (R, N + 1, D)
    D = s.shape[-1]
    up = torch.zeros(R, 1, dtype=u.dtype) if u_past is None else u_past.reshape(R, 1).to(u.dtype)
    u_prev = torch.cat([up, u[:, :-1]], 1).detach()
    last = torch.zeros(R, N, dtype=torch.bool)
    last[:, -1] = True
    pred = step(s[:, :-1].detach().reshape(R * N, D), u.reshape(R * N), u_prev.reshape(R * N),
                last.reshape(R * N))  # all N steps in one batch
    dyn = goal_cost(pred, s[:, 1:].reshape(R * N, D), sigma, sigma_min).view(R, N).sum(1)
    to_goal = goal_cost(pred, g.repeat_interleave(N, 0), sigma, sigma_min).view(R, N).sum(1)
    # the goal distance is summed over the N steps, so the effort is too: same goal : effort weight as in J
    return dyn + goal_weight * to_goal + N * effort_cost(u, lam)


def plan_grasp(objective, step, s0, goal, n_blocks, u_max, *, lam, sigma=1.0, sigma_min=0.0, prev=None, n_starts=1,
               iters=10, interval=32, sync_steps=8, lr_s=0.1, lr_a=0.02, sync_lr=0.2, noise=0.005, goal_weight=1.0,
               shift=2, generator=None, n_episodes=None, u_past=None):
    """Returns (best plan (N,), its cost, history of the full cost after each sync (iters, rows)).

    objective(u): (rows, N) -> (rows,) full rollout cost J; step(s, u, u_prev, last): (rows, D), (rows,) x 3 -> (rows, D),
    one block of the model (`relaxed_loss`). s0: (D,) or (E, D) observed states, goal: (D,); u_past: (E,) torque of
    the block played just before now (None = zeros). `iters` counts cycles of `interval` relaxed steps then
    `sync_steps` full-rollout steps. With `n_episodes=E`, rows are episode-major (E * n_starts) as in `plan_gd`.
    """
    E, S = n_episodes or 1, n_starts
    w = warm_start(prev, n_blocks, shift).expand(E, n_blocks).reshape(E, 1, n_blocks).clamp(-u_max, u_max)
    rand = (torch.rand(E, S - 1, n_blocks, generator=generator) * 2 - 1) * u_max
    u = torch.cat([w.to(rand.dtype), rand], 1).reshape(E * S, n_blocks).requires_grad_(True)
    s0 = torch.as_tensor(s0, dtype=u.dtype).reshape(E, -1).repeat_interleave(S, 0)
    g = torch.as_tensor(goal, dtype=u.dtype).reshape(1, -1).expand_as(s0)
    t = torch.linspace(0, 1, n_blocks + 1, dtype=u.dtype)[1:-1, None]
    sv = (s0[:, None] + t * (g - s0)[:, None]).requires_grad_(True)  # (rows, N - 1, D)
    up = None if u_past is None else torch.as_tensor(u_past, dtype=u.dtype).reshape(E).repeat_interleave(S)
    hist = []
    for _ in range(iters):
        opt = torch.optim.Adam([{"params": [sv], "lr": lr_s}, {"params": [u], "lr": lr_a}])
        for _ in range(interval):
            opt.zero_grad()
            relaxed_loss(step, s0, sv, g, u, lam, sigma, sigma_min, goal_weight, up).sum().backward()
            opt.step()
            with torch.no_grad():
                u.clamp_(-u_max, u_max)
                if noise > 0 and n_blocks > 1:
                    sv.add_(noise * torch.randn(sv.shape, generator=generator, dtype=sv.dtype))
        sync = torch.optim.Adam([u], lr=sync_lr)
        for _ in range(sync_steps):
            sync.zero_grad()
            c = objective(u)
            c.sum().backward()
            sync.step()
            with torch.no_grad():
                u.clamp_(-u_max, u_max)
        hist.append(c.detach() if sync_steps else torch.full((E * S,), float("nan")))
    with torch.no_grad():
        final = objective(u).view(E, S)
    best = final.argmin(1)
    plans = u.detach().view(E, S, n_blocks)[torch.arange(E), best]
    costs = final[torch.arange(E), best]
    h = torch.stack(hist) if hist else torch.empty(0)
    if n_episodes is None:
        return plans[0], float(costs[0]), h
    return plans, costs, h
