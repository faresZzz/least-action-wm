"""CEM planner and compute counter (task 8). Each check runs on the real code (must pass) and on a deliberately
broken version (must fail), so a check that lets everything through cannot hide here (rule 31)."""
import math

import numpy as np
import pytest
import torch

from least_action_wm.envs.pendulum import G
from least_action_wm.metrics.episode import measure
from least_action_wm.planning.budget import Budget
from least_action_wm.planning.cem import fair_iters, plan_cem
from least_action_wm.planning.cost import cost
from least_action_wm.planning.gd import plan_gd
from least_action_wm.run import closed_loop as cl


def gen(seed=0):
    return torch.Generator().manual_seed(seed)


# ---------- CEM ----------
def test_cem_bounds_are_never_exceeded():
    target = torch.linspace(-5, 5, 6)
    obj = lambda u: ((u - target) ** 2).sum(1)  # unconstrained optimum is outside [-1, 1]
    u, _, _ = plan_cem(obj, 6, 1.0, iters=20, generator=gen())
    assert u.abs().max() <= 1.0
    free, _, _ = plan_cem(obj, 6, 100.0, iters=20, generator=gen())
    assert free.abs().max() > 1.0, "the bound must be binding in this check"


def test_cem_reaches_the_closed_form_of_a_linear_system():
    """z' = A z + B u with lambda > 0 and no binding bound: CEM must find the regularised least-squares plan."""
    torch.set_default_dtype(torch.float64)
    try:
        th, n_frames = 0.3, 12
        A = torch.tensor([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
        B, goal = torch.tensor([0.0, 0.1]), torch.tensor([1.0, -0.5])
        M = torch.stack([sum(torch.linalg.matrix_power(A, n_frames - 1 - t) @ B for t in range(3 * b, 3 * b + 3))
                         for b in range(4)], 1)

        def closed(lam):  # m = 1, L = 1/G so the effort scale m g L is 1; d = 2, N = 4
            return torch.linalg.solve(M.T @ M / 2 + lam / 4 * torch.eye(4), M.T @ goal / 2)

        u, _, _ = plan_cem(lambda u: cost(u @ M.T, goal, u, 1.0, 0.1, m=1.0, L=1.0 / G), 4, 20.0, generator=gen())
        assert torch.allclose(u, closed(0.1), atol=1e-4)
        assert not torch.allclose(u, closed(0.5), atol=1e-4), "another lambda must be told apart"
    finally:
        torch.set_default_dtype(torch.float32)


def two_targets(rows_are_episode_major=True):
    """Episode 0 wants +0.5 on every block, episode 1 wants -0.5; the objective reads rows in some layout."""
    def obj(u):
        S = len(u) // 2
        t = torch.tensor([0.5, -0.5]).repeat_interleave(S) if rows_are_episode_major else torch.tensor([0.5, -0.5]).repeat(S)
        return ((u - t[:, None]) ** 2).sum(1)
    return obj


def test_cem_keeps_episodes_apart():
    plans, _, _ = plan_cem(two_targets(), 3, 4.0, samples=60, iters=15, elites=6, generator=gen(), n_episodes=2)
    assert torch.allclose(plans, torch.tensor([[0.5] * 3, [-0.5] * 3]), atol=1e-2)
    # broken: an objective that lays rows out start-major (a, b, a, b) mixes the two episodes
    bad, _, _ = plan_cem(two_targets(False), 3, 4.0, samples=60, iters=15, elites=6, generator=gen(), n_episodes=2)
    assert not torch.allclose(bad, torch.tensor([[0.5] * 3, [-0.5] * 3]), atol=1e-2)


def test_cem_warm_starts_from_the_shifted_plan():
    """With one iteration and two candidates, the mean (candidate 0) is the previous plan moved by two blocks."""
    obj = lambda u: torch.zeros(len(u))  # every candidate ties: topk keeps candidate 0 first
    prev = torch.tensor([1.0, 2.0, 3.0, 1.5])
    u, _, _ = plan_cem(obj, 4, 4.0, prev=prev, samples=2, iters=1, elites=1, generator=gen())
    assert u.tolist() == [3.0, 1.5, 0.0, 0.0]
    assert plan_cem(obj, 4, 4.0, prev=prev, samples=2, iters=1, elites=1, shift=1, generator=gen())[0].tolist() != \
        [3.0, 1.5, 0.0, 0.0], "a shift of one block must be told apart"


# ---------- compute counter ----------
class NoBackprop(Budget):  # broken on purpose: forgets the backward pass
    def wrap(self, objective, n_frames):
        def f(u):
            self.add(len(u) * n_frames)
            return objective(u)
        return f


class AlwaysBackprop(Budget):  # broken on purpose: counts a backward pass for every call, even without one
    def wrap(self, objective, n_frames):
        def f(u):
            self.add(3 * len(u) * n_frames)
            return objective(u)
        return f


def quad(u):
    return ((u - 0.3) ** 2).sum(1)


def gd_steps(kind, H=12, starts=8, iters=5):
    b = kind()
    plan_gd(b.wrap(quad, H), H // 3, 4.0, n_starts=starts, iters=iters, generator=gen())
    return b.steps


def cem_steps(kind, H=12, samples=24, iters=5):
    b = kind()
    plan_cem(b.wrap(quad, H), H // 3, 4.0, samples=samples, iters=iters, elites=4, generator=gen())
    return b.steps


def test_counter_gives_backprop_twice_the_forward():
    # gradient: iters x (forward + 2 x backward) for each start, plus the final no-grad evaluation of every start
    assert gd_steps(Budget) == 8 * (5 * 3 * 12 + 12)
    assert gd_steps(NoBackprop) != 8 * (5 * 3 * 12 + 12)
    # CEM: forward only
    assert cem_steps(Budget) == 24 * 5 * 12
    assert cem_steps(AlwaysBackprop) != 24 * 5 * 12


def test_fair_cem_matches_the_gradient_budget():
    """The protocol's budget of the gradient (8 starts x iters x H x 3, final evaluation left out) equals the CEM's."""
    for gd_iters, samples in ((50, 24), (15, 24), (50, 120), (15, 120)):
        assert cem_steps(Budget, samples=samples, iters=fair_iters(gd_iters, samples)) == 8 * gd_iters * 12 * 3
    with pytest.raises(ValueError):
        fair_iters(15, 300)  # 360 rollouts are not a whole number of 300-candidate iterations


class FirstDecisionOnly(Budget):  # broken on purpose: counts the first decision of an episode, not the next ones
    def __init__(self):
        super().__init__()
        self.calls = 0

    def wrap(self, objective, n_frames):
        self.calls += 1
        return super().wrap(objective, n_frames) if self.calls == 1 else objective


def cem_episode_steps(budget):
    cl.run(9, planner="cem", samples=12, elites=2, iters=(3, 2), starts=np.zeros((1, 2)), n_frames=12, budget=budget)
    return budget.steps


def test_closed_loop_counts_every_decision():
    """One episode of 12 frames (2 decisions) at a fixed horizon of 9: the counter sees both decisions."""
    assert cem_episode_steps(Budget()) == 12 * (3 + 2) * 9
    assert cem_episode_steps(FirstDecisionOnly()) != 12 * (3 + 2) * 9, "the second decision must be counted"


# ---------- closed loop on the oracle ----------
def held_from_rest(**kw):
    S, U = cl.run(42, shape="deadline", planner="cem", samples=120, elites=12, iters=(10, 3),  # frozen (rule 4)
                  starts=np.zeros((1, 2)), **kw)
    return measure(S[0], U[0])["held"]


@pytest.mark.slow
def test_fair_cem_holds_from_rest_and_noise_breaks_it():
    assert held_from_rest()
    assert not held_from_rest(noise=1.0), "an oracle that sees the angle within 1 rad must not hold the top"
