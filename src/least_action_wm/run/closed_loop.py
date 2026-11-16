"""Closed loop on the oracle (task 6): replan every 6 frames, play 2 blocks on the NumPy simulator, repeat.

The 20 episodes of a condition are planned in one batch (each keeps its own starts and best start), so a
condition costs about one episode of wall time. Rules and settings: JOURNAL.md, 2026-11-16.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from least_action_wm.envs.pendulum import G, rollout_torch, simulate
from least_action_wm.planning.cost import effort_cost, expand_blocks, goal_cost
from least_action_wm.planning.cem import plan_cem
from least_action_wm.planning.gd import plan_gd
from least_action_wm.planning.grasp import plan_grasp

W0 = math.sqrt(G)
UPRIGHT = torch.tensor([0.0, -1.0, 0.0], dtype=torch.float64)
EPISODE = 150  # frames (15 s)
FREE = 5  # free frames before the first decision
REPLAN = 6  # frames played per plan (2 blocks)
HOLD = 3
U_MAX = 4.0
SHAPES = ("fixed", "deadline", "last")


def feats(s):
    """Oracle "latent" of states (..., 2): (sin theta, cos theta, omega / omega0)."""
    return torch.stack([torch.sin(s[..., 0]), torch.cos(s[..., 0]), s[..., 1] / W0], -1)


def start_states(n=20, seed=1234):
    """The protocol's fixed starts: the first at rest hanging down, the others theta0 in +-0.3, omega0 in +-0.5."""
    rng = np.random.default_rng(seed)
    st = np.zeros((n, 2))
    st[1:, 0] = rng.uniform(-0.3, 0.3, n - 1)
    st[1:, 1] = rng.uniform(-0.5, 0.5, n - 1)
    return st


def horizon_at(shape, H, t):
    """Planning horizon (frames) of the decision taken t frames after the first one."""
    if shape == "deadline":
        return max(HOLD * math.ceil((H - t) / HOLD), REPLAN)
    return H


def oracle_step(z, u, u_prev=None, last=None):
    """GRASP's one block on the oracle: features (B, 3) and a torque (B,) held 3 frames -> features after the block.
    The true state needs no past torque and has no lag: u_prev and last are not used."""
    traj = rollout_torch(torch.atan2(z[:, 0], z[:, 1]), z[:, 2] * W0, u[:, None].expand(-1, HOLD))
    return feats(traj[:, -1])


def objective(states, H, shape, lam, n_starts):
    """(E*S, N) block torques -> (E*S,) costs from the observed states (E, 2), episode-major rows."""
    s0 = torch.as_tensor(states, dtype=torch.float64).repeat_interleave(n_starts, 0)
    K = min(10, H) if shape == "last" else 1

    def obj(u):
        traj = rollout_torch(s0[:, 0], s0[:, 1], expand_blocks(u, H))
        return goal_cost(feats(traj[:, -K:]), UPRIGHT, 1.0) + effort_cost(u, lam)
    return obj


def run(H, *, shape="fixed", lam=0.1, lr=0.4, iters=(100, 30), optimizer="adam", noise=0.0, starts=None,
        n_starts=8, plan_seed=0, noise_seed=1, n_frames=EPISODE, planner="gd", samples=300, elites=30, budget=None,
        grasp=None):
    """Returns states (E, n_frames + 1, 2) from the first decision on, and torques (E, n_frames).

    planner "cem" uses `samples`, `elites` and `iters` (first decision, next ones); planner "grasp" uses `n_starts`,
    `iters` (cycles) and the dict `grasp` (keywords of `plan_grasp`: interval, sync_steps, lr_a, ...); `budget`
    (planning.budget.Budget) accumulates the predictor steps of all decisions and episodes.
    """
    starts = start_states() if starts is None else np.asarray(starts, float)
    E = len(starts)
    # 5 free frames (zero torque) form the first state, as the model needs a clip before deciding
    x = np.array([simulate(th, om, 1.0, 1.0, 0.1, FREE + 1, np.zeros(FREE + 1))[-1] for th, om in starts], float)
    gen, rng = torch.Generator().manual_seed(plan_seed), np.random.default_rng(noise_seed)
    S, U, prev = np.zeros((E, n_frames + 1, 2)), np.zeros((E, n_frames)), None
    S[:, 0] = x
    torch_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        for k, t in enumerate(range(0, n_frames, REPLAN)):
            h = horizon_at(shape, H, t)
            seen = S[:, t].copy()
            seen[:, 0] += noise * rng.standard_normal(E)
            obj = objective(seen, h, shape, lam, samples if planner == "cem" else n_starts)
            obj = budget.wrap(obj, h) if budget else obj
            if planner == "cem":
                prev, _, _ = plan_cem(obj, h // HOLD, U_MAX, prev=prev, samples=samples, iters=iters[k > 0],
                                      elites=elites, generator=gen, n_episodes=E)
            elif planner == "grasp":
                step = budget.wrap(oracle_step, HOLD) if budget else oracle_step
                prev, _, _ = plan_grasp(obj, step, feats(torch.as_tensor(seen)), UPRIGHT, h // HOLD, U_MAX, lam=lam,
                                        prev=prev, n_starts=n_starts, iters=iters[k > 0], generator=gen,
                                        n_episodes=E, **(grasp or {}))
            else:
                prev, _, _ = plan_gd(obj, h // HOLD, U_MAX, prev=prev, n_starts=n_starts, iters=iters[k > 0], lr=lr,
                                     generator=gen, n_episodes=E, optimizer=optimizer)
            n = min(REPLAN, n_frames - t)
            U[:, t:t + n] = expand_blocks(prev, n).numpy()
            for e in range(E):
                S[e, t:t + n + 1] = simulate(*S[e, t], 1.0, 1.0, 0.1, n + 1, np.append(U[e, t:t + n], 0.0))
    finally:
        torch.set_default_dtype(torch_dtype)
    return S, U
