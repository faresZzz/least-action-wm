"""Each check runs twice: on the real code (must pass) and on a deliberately broken input (must fail),
so a check that lets everything through cannot hide here (rule 31)."""
import math

import numpy as np
import pytest
import torch

from least_action_wm.envs.pendulum import G, rollout_torch, simulate
from least_action_wm.metrics.success import first_in_box, in_goal_box
from least_action_wm.planning.cost import cost, expand_blocks
from least_action_wm.planning.gd import plan_gd, warm_start

W0 = math.sqrt(G)
UPRIGHT = torch.tensor([0.0, -1.0, 0.0], dtype=torch.float64)


def feats(s):
    """Oracle "latent": (sin theta, cos theta, omega / omega0) of the final state."""
    return torch.stack([torch.sin(s[..., 0]), torch.cos(s[..., 0]), s[..., 1] / W0], -1)


def oracle_objective(n_frames, lam=0.1, cut_first_block=False):
    def obj(u):
        if cut_first_block:  # broken on purpose: the first block no longer carries gradient
            u = torch.cat([u[:, :1].detach(), u[:, 1:]], 1)
        z0 = torch.zeros(len(u), dtype=u.dtype)
        z = rollout_torch(z0, z0, expand_blocks(u, n_frames))[:, -1]
        return cost(feats(z), UPRIGHT, u, 1.0, lam)
    return obj


# ---------- goal box ----------
def test_goal_box_wraps_the_angle():
    assert in_goal_box(np.pi - 0.05, 0.2) and in_goal_box(-np.pi + 0.05, -0.2)  # both sides of upright
    assert not in_goal_box(np.pi - 0.15, 0.0) and not in_goal_box(np.pi, 0.6) and not in_goal_box(0.0, 0.0)


# ---------- cost ----------
def test_cost_is_zero_at_the_goal_only():
    z = torch.randn(4, 5)
    u = torch.zeros(4, 7)
    assert torch.all(cost(z, z, u, 1.0, lam=0.0) == 0)
    assert torch.all(cost(z + 0.1, z, u, 1.0, lam=0.0) > 0), "an off-goal state must cost"
    assert torch.all(cost(z, z, u + 1.0, 1.0, lam=0.1) > 0), "torque must cost when lambda > 0"


def test_cost_ignores_the_scale_of_a_latent_dimension():
    z, zs, u = torch.randn(4, 5), torch.randn(4, 5), torch.randn(4, 7)
    sigma = torch.rand(5) + 0.5
    k = torch.ones(5); k[2] = 7.0  # dimension 2 measured in another unit: its sigma scales with it
    ref = cost(z, zs, u, sigma, 0.1, sigma_min=1e-3)
    assert torch.allclose(cost(k * z, k * zs, u, k * sigma, 0.1, sigma_min=1e-3), ref)
    assert not torch.allclose(cost(k * z, k * zs, u, sigma, 0.1, sigma_min=1e-3), ref), \
        "without the sigma normalisation the scale must leak in"


def test_blocks_hold_each_torque_three_frames():
    u = torch.tensor([[1.0, -2.0, 3.0]])
    assert expand_blocks(u, 8).tolist() == [[1.0, 1.0, 1.0, -2.0, -2.0, -2.0, 3.0, 3.0]]
    assert warm_start(torch.tensor([1.0, 2.0, 3.0, 4.0]), 4).tolist() == [3.0, 4.0, 0.0, 0.0]


# ---------- gradient planner ----------
def test_bounds_are_never_exceeded():
    target = torch.linspace(-5, 5, 6)
    obj = lambda u: ((u - target) ** 2).sum(1)  # unconstrained optimum is outside [-1, 1]
    u, _, _ = plan_gd(obj, 6, 1.0, iters=200, lr=0.1, generator=torch.Generator().manual_seed(0))
    assert u.abs().max() <= 1.0
    free, _, _ = plan_gd(obj, 6, 100.0, iters=200, lr=0.1, generator=torch.Generator().manual_seed(0))
    assert free.abs().max() > 1.0, "the bound must be binding in this check"


def fd_gap(obj, n_blocks):
    """Relative gap between autograd and central finite differences of one start's cost."""
    u = (torch.rand(1, n_blocks, generator=torch.Generator().manual_seed(1), dtype=torch.float64) * 2 - 1) * 4
    u.requires_grad_(True)
    obj(u).sum().backward()
    fd, h = torch.zeros(n_blocks, dtype=torch.float64), 1e-6
    with torch.no_grad():
        for b in range(n_blocks):
            e = torch.zeros_like(u); e[0, b] = h
            fd[b] = (obj(u + e) - obj(u - e)).item() / (2 * h)
    return float((u.grad[0] - fd).norm() / fd.norm())


def test_gradient_matches_finite_differences():
    assert fd_gap(oracle_objective(21), 7) < 0.01
    assert fd_gap(oracle_objective(21, cut_first_block=True), 7) > 0.01, "a cut gradient must be caught"


def test_linear_system_reaches_the_closed_form():
    """z' = A z + B u, lambda > 0, no binding bound: Adam must find the regularised least-squares plan."""
    torch.manual_seed(0)
    th = 0.3
    A = torch.tensor([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]], dtype=torch.float64)
    B = torch.tensor([0.0, 0.1], dtype=torch.float64)
    n_frames, n_blocks, goal = 12, 4, torch.tensor([1.0, -0.5], dtype=torch.float64)
    # z_H = sum_t A^(H-1-t) B u_t ; with blocks, column b sums its 3 frames
    cols = [sum(torch.linalg.matrix_power(A, n_frames - 1 - t) @ B for t in range(3 * b, 3 * b + 3)) for b in range(4)]
    M = torch.stack(cols, 1)
    mgL = 1.0 * G * (1.0 / G)  # m = 1, L = 1/G so the effort scale is 1

    def obj(u):
        return cost(u @ M.T, goal, u, 1.0, 0.1, m=1.0, L=1.0 / G)

    def closed(lam):
        d, N = 2, n_blocks
        return torch.linalg.solve(M.T @ M / d + lam / (N * mgL**2) * torch.eye(N, dtype=torch.float64),
                                  M.T @ goal / d)

    u, _, _ = plan_gd(lambda u: obj(u.double()), n_blocks, 1e3, n_starts=1, iters=4000, lr=0.01)
    assert torch.allclose(u.double(), closed(0.1), rtol=1e-3, atol=1e-3)
    assert not torch.allclose(u.double(), closed(0.5), rtol=1e-3, atol=1e-3), "another lambda must be told apart"


# ---------- the risk n. 1: the gradient lifts the true pendulum ----------
def lift(n_frames, iters=100):
    torch.set_default_dtype(torch.float64)
    try:
        u, _, _ = plan_gd(oracle_objective(n_frames), -(-n_frames // 3), 4.0, iters=iters,
                          generator=torch.Generator().manual_seed(0))
    finally:
        torch.set_default_dtype(torch.float32)
    uf = expand_blocks(u[None], n_frames)[0].numpy()
    assert np.abs(uf).max() <= 4.0
    return first_in_box(simulate(0.0, 0.0, 1.0, 1.0, 0.1, n_frames + 1, np.append(uf, 0.0)).astype(float))


@pytest.mark.slow
def test_oracle_gradient_lifts_the_pendulum_in_51_frames():
    assert lift(51) is not None
    assert lift(21) is None, "no plan exists under 30 frames: the success check must see the failure"
