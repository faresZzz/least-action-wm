"""GRASP planner (task 9). Each check runs on the real code (must pass) and on a deliberately broken version (must
fail), so a check that lets everything through cannot hide here (rule 31)."""
import numpy as np
import pytest
import torch

from least_action_wm.planning.budget import Budget
from least_action_wm.planning.cost import effort_cost, goal_cost
from least_action_wm.planning.grasp import plan_grasp, relaxed_loss
from least_action_wm.run import closed_loop as cl


def gen(seed=0):
    return torch.Generator().manual_seed(seed)


def integrator(s, u, *_):  # one block of s' = s + u, state of dimension 1
    return s + u[:, None]


def terminal(s0):  # full rollout cost of the integrator, goal 2, lambda = 0: (rows, N) -> (rows,)
    return lambda u: (s0 + u.sum(1) - 2.0) ** 2


# ---------- the stop-gradient on the state fed to each step ----------
def leaky_loss(step, s0, sv, g, u, lam, sigma=1.0, sigma_min=0.0, goal_weight=1.0):
    """Broken on purpose: the state fed to each step is NOT cut from the gradient."""
    R, N = u.shape
    s = torch.cat([s0[:, None], sv, g[:, None]], 1)
    D = s.shape[-1]
    pred = step(s[:, :-1].reshape(R * N, D), u.reshape(R * N), None, None)
    dyn = goal_cost(pred, s[:, 1:].reshape(R * N, D), sigma, sigma_min).view(R, N).sum(1)
    to_goal = goal_cost(pred, g.repeat_interleave(N, 0), sigma, sigma_min).view(R, N).sum(1)
    return dyn + goal_weight * to_goal + effort_cost(u, lam)


def cuts_state_gradient(loss_fn):
    """Linear step f(s, u) = A s + b u: a virtual state may only get the gradient of being a TARGET,
    d/ds_{t+1} mean((f(s_t, u_t) - s_{t+1})^2) = -2 (f(s_t, u_t) - s_{t+1}) / D."""
    torch.manual_seed(0)
    A, b = torch.tensor([[0.9, 0.2], [-0.1, 1.1]]), torch.tensor([0.0, 0.5])
    step = lambda s, u, *_: s @ A.T + u[:, None] * b
    s0, g, u = torch.randn(3, 2), torch.randn(3, 2), torch.randn(3, 4)
    sv = torch.randn(3, 3, 2, requires_grad=True)
    loss_fn(step, s0, sv, g, u, 0.1).sum().backward()
    prev = torch.cat([s0[:, None], sv.detach()[:, :-1]], 1)  # inputs of the steps whose target is sv
    pred = prev @ A.T + u[:, :3, None] * b
    return torch.allclose(sv.grad, -2 * (pred - sv.detach()) / 2, atol=1e-6)


def test_state_fed_to_each_step_is_cut_from_the_gradient():
    assert cuts_state_gradient(relaxed_loss)
    assert not cuts_state_gradient(leaky_loss)


# ---------- the effort weighs against the goal as in J (the goal distance is summed over N steps) ----------
def effort_share(loss_fn, N=5):
    torch.manual_seed(0)
    s0, g, u, sv = torch.randn(3, 2), torch.randn(3, 2), torch.randn(3, N), torch.randn(3, N - 1, 2)
    step = lambda s, u, *_: s + u[:, None]
    return loss_fn(step, s0, sv, g, u, 1.0) - loss_fn(step, s0, sv, g, u, 0.0), effort_cost(u, 1.0), N


def test_relaxed_effort_counts_n_times_like_the_goal():
    extra, once, N = effort_share(relaxed_loss)
    assert torch.allclose(extra, N * once, atol=1e-6)  # float32 loss of order 1
    extra, once, N = effort_share(leaky_loss)  # broken: effort counted once, ~N times too light (found before J1)
    assert not torch.allclose(extra, N * once, atol=1e-6)


# ---------- planning ----------
def test_grasp_bounds_are_never_exceeded():
    s0 = torch.zeros(1)  # goal 2 needs a total of 2 over 4 blocks; the bound 0.25 forbids it
    u, _, _ = plan_grasp(terminal(0.0), integrator, s0, torch.tensor([2.0]), 4, 0.25, lam=0.0, iters=5,
                         generator=gen())
    assert u.abs().max() <= 0.25
    free, _, _ = plan_grasp(terminal(0.0), integrator, s0, torch.tensor([2.0]), 4, 100.0, lam=0.0, iters=5,
                            generator=gen())
    assert free.abs().max() > 0.25, "the bound must be binding in this check"


def reached(**kw):
    kw = dict(dict(sync_lr=0.02), **kw)  # small sync step: fresh Adam makes sign-sized first steps
    _, c, _ = plan_grasp(terminal(0.0), integrator, torch.zeros(1), torch.tensor([2.0]), 4, 4.0, lam=0.0, iters=5,
                         generator=gen(), **kw)
    return c


def test_grasp_reaches_a_reachable_goal():
    assert reached() < 1e-3
    assert reached(lr_a=0.0, sync_lr=0.0) > 1.0, "a planner whose actions never move must not pass"


def test_grasp_keeps_episodes_apart():
    """Two episodes (starts 0 and 1, goal 2) planned in one batch give exactly the plans of two separate runs."""
    def obj(major=True):
        def f(u):
            s0 = torch.tensor([0.0, 1.0]).repeat_interleave(2) if major else torch.tensor([0.0, 1.0]).repeat(2)
            return (s0 + u.sum(1) - 2.0) ** 2
        return f
    kw = dict(lam=0.0, n_starts=2, iters=3, noise=0.0, sync_lr=0.02)
    g1 = gen()
    one = [plan_grasp(terminal(x), integrator, torch.tensor([x]), torch.tensor([2.0]), 4, 4.0, generator=g1, **kw)[0]
           for x in (0.0, 1.0)]  # the second run draws the uniform starts that follow the first one's
    batch = lambda o: plan_grasp(o, integrator, torch.tensor([[0.0], [1.0]]), torch.tensor([2.0]), 4, 4.0,
                                 generator=gen(), n_episodes=2, **kw)[0]
    assert torch.allclose(batch(obj()), torch.stack(one), atol=1e-6)
    # broken: an objective that lays rows out start-major (a, b, a, b) mixes the two episodes
    assert not torch.allclose(batch(obj(False)), torch.stack(one), atol=1e-6)


def test_grasp_warm_starts_from_the_shifted_plan():
    prev = torch.tensor([1.0, 2.0, 3.0, 1.5])
    plan = lambda shift: plan_grasp(terminal(0.0), integrator, torch.zeros(1), torch.tensor([2.0]), 4, 4.0, lam=0.0,
                                    prev=prev, iters=0, shift=shift, generator=gen())[0].tolist()
    assert plan(2) == [3.0, 1.5, 0.0, 0.0]
    assert plan(1) != [3.0, 1.5, 0.0, 0.0], "a shift of one block must be told apart"


def test_grasp_noise_follows_the_planner_seed():
    run = lambda seed: plan_grasp(terminal(0.0), integrator, torch.zeros(1), torch.tensor([2.0]), 4, 4.0, lam=0.0,
                                  iters=2, sync_steps=0, noise=0.5, generator=gen(seed))[0]
    assert torch.equal(run(0), run(0))
    assert not torch.equal(run(0), run(1)), "another seed must give other noise"


# ---------- compute counter ----------
def grasp_steps(step_frames, S=2, iters=3, interval=4, sync_steps=2, H=12):
    b = Budget()
    plan_grasp(b.wrap(terminal(0.0), H), b.wrap(integrator, step_frames), torch.zeros(1), torch.tensor([2.0]),
               H // 3, 4.0, lam=0.0, n_starts=S, iters=iters, interval=interval, sync_steps=sync_steps,
               generator=gen())
    return b.steps


def test_counter_sees_every_relaxed_and_sync_step():
    # per start: each relaxed step and each sync step is a rollout of H frames plus its backprop (x 3), then the final
    # no-grad evaluation (H): the same unit as one iteration of the gradient planner
    expected = 2 * (3 * (4 + 2) * 3 * 12 + 12)
    assert grasp_steps(3) == expected
    assert grasp_steps(1) != expected, "a block counted as one predictor step instead of 3 must be told apart"


class FirstDecisionOnly(Budget):  # broken on purpose: counts the first decision of an episode, not the next ones
    def __init__(self):
        super().__init__()
        self.calls = 0

    def wrap(self, objective, n_frames):
        self.calls += 1
        return super().wrap(objective, n_frames) if self.calls <= 2 else objective  # GRASP wraps objective + step


def grasp_episode_steps(budget):
    cl.run(9, planner="grasp", n_starts=1, iters=(1, 1), grasp=dict(interval=2, sync_steps=1),
           starts=np.zeros((1, 2)), n_frames=12, budget=budget)
    return budget.steps


def test_closed_loop_grasp_counts_every_decision():
    """One episode of 12 frames (2 decisions) at a fixed horizon of 9."""
    per_decision = (2 + 1) * 3 * 9 + 9
    assert grasp_episode_steps(Budget()) == 2 * per_decision
    assert grasp_episode_steps(FirstDecisionOnly()) != 2 * per_decision, "the second decision must be counted"


# ---------- closed loop on the oracle (slow) ----------
def grasp_held_from_rest(**kw):
    from least_action_wm.metrics.episode import measure
    S, U = cl.run(42, shape="deadline", planner="grasp", n_starts=1, iters=(10, 3),  # frozen (rule 7)
                  grasp=dict(interval=32, sync_steps=8, lr_a=0.02, sync_lr=0.2), starts=np.zeros((1, 2)), **kw)
    return measure(S[0], U[0])["held"]


@pytest.mark.slow
def test_frozen_grasp_holds_from_rest_and_noise_breaks_it():
    assert grasp_held_from_rest()
    assert not grasp_held_from_rest(noise=1.0), "an oracle that sees the angle within 1 rad must not hold the top"
