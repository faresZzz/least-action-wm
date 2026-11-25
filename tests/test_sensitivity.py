"""Task 7 instruments. Each check runs on the real code (must pass) and on a broken version (must fail), rule 31."""
import math

import pytest
import torch

from least_action_wm.metrics.sensitivity import (W0, companion, fidelity, fit_probe, gramian, logdet_per_dim,
                                                 sensitivities)
from least_action_wm.planning.cost import expand_blocks

HOLD = 3
# a linear 2-state system with a real rotation per frame, so a block is far from the identity
A = torch.tensor([[math.cos(0.4), math.sin(0.4)], [-math.sin(0.4), math.cos(0.4)]], dtype=torch.float64) * 0.97
B = torch.tensor([[0.05], [0.3]], dtype=torch.float64)


def linear_final(N, hold=HOLD):
    """final(u_blocks) -> state after N blocks from rest; `hold=1` is the broken version (forgot the 3-frame hold)."""
    def final(u):
        x = torch.zeros(len(u), 2, dtype=torch.float64)
        for uf in expand_blocks(u, N * hold, hold).T:
            x = x @ A.T + uf[:, None] * B.T
        return x
    return final


def closed_form(N):
    Ab = torch.linalg.matrix_power(A, HOLD)
    Bb = sum(torch.linalg.matrix_power(A, j) for j in range(HOLD)) @ B
    W = torch.zeros(2, 2, dtype=torch.float64)
    for k in range(N):
        M = torch.linalg.matrix_power(Ab, N - 1 - k) @ Bb
        W += M @ M.T
    return W


def check_gramian_closed_form(final, N=9):
    W, _ = gramian(sensitivities(final, torch.zeros(N)))
    assert torch.allclose(W, closed_form(N), rtol=1e-10, atol=1e-12), "gramian differs from sum A^k B B^T A^kT"


def test_gramian_equals_the_closed_sum():
    check_gramian_closed_form(linear_final(9))
    with pytest.raises(AssertionError):
        check_gramian_closed_form(linear_final(9, hold=1))


# ---- the probe: a 2-state system seen through a nonlinear 64-dimensional embedding ----
E = torch.randn(64, 2, generator=torch.Generator().manual_seed(1), dtype=torch.float64) * 0.7


def embed(x):
    """A smooth, injective 64-d image of the state (theta, omega / omega0): what a latent is to the probe."""
    return torch.tanh(x @ E.T).float()


def probe_reading(omega_units=W0):
    """Model 'final' = linear rollout -> embedding -> probe. `omega_units=1` is the broken fit (velocity not in rad/s)."""
    x = (torch.rand(4000, 2, generator=torch.Generator().manual_seed(2), dtype=torch.float64) * 2 - 1) * 1.2
    probe, _ = fit_probe(embed(x), x[:, 0], x[:, 1] * omega_units, steps=3000)
    lin = linear_final(9)
    return lambda u: probe.read(embed(lin(u)))


def check_probe_gramian(final, N=9):
    u = torch.linspace(-1.0, 1.0, N)  # a plan that keeps the state inside the probe's training box
    W, _ = gramian(sensitivities(final, u))
    Wt, _ = gramian(sensitivities(linear_final(N), u))
    rel = float((W - Wt).norm() / Wt.norm())
    assert rel < 0.05, f"probe gramian off by {rel:.1%}"


def test_probe_gramian_recovers_the_true_gramian():
    check_probe_gramian(probe_reading())
    with pytest.raises(AssertionError):
        check_probe_gramian(probe_reading(omega_units=1.0))


# ---- fidelity ----
def check_fidelity_perfect(J_model, J_true):
    f = fidelity(J_model, J_true)
    assert min(f["cos"]) > 0.999 and all(abs(r - 1) < 1e-3 for r in f["ratio"]), f


def test_fidelity_reads_each_age():
    J = sensitivities(linear_final(9), torch.zeros(9))
    check_fidelity_perfect(J, J)
    assert fidelity(J, J)["age"][0] == 8 and fidelity(J, J)["age"][-1] == 0  # first block is the oldest action
    with pytest.raises(AssertionError):
        check_fidelity_perfect(J.flip(1), J)  # ages read in the wrong order


# ---- contraction ----
def check_companion_volume(make):
    """log|det| of the context map = log|det| of the oldest-slot block, spread over h d dimensions."""
    g = torch.Generator().manual_seed(3)
    h, d = 3, 4
    G = torch.randn(d, h * d, generator=g, dtype=torch.float64)
    expect = torch.linalg.slogdet(G[:, :d])[1].item() / (h * d)
    assert abs(logdet_per_dim(make(G, h, d)) - expect) < 1e-10


def broken_companion(G, h, d):
    J = companion(G, h, d)
    J[: (h - 1) * d, d:] = 0.0  # identity of the shift forgotten
    J[: (h - 1) * d, : (h - 1) * d] = torch.eye((h - 1) * d, dtype=G.dtype)  # ... and placed on the diagonal instead
    return J


def test_companion_volume():
    check_companion_volume(companion)
    with pytest.raises(AssertionError):
        check_companion_volume(broken_companion)


def test_logdet_of_known_maps():
    rot = A / 0.97  # pure rotation: volume preserved
    assert abs(logdet_per_dim(rot)) < 1e-12
    assert abs(logdet_per_dim(A) - math.log(0.97)) < 1e-12
    assert abs(logdet_per_dim(A.T @ A) - 2 * math.log(0.97)) < 1e-12


# ---- the probe redone (17/11): error measured on held-out episodes ----
def episodes_of(n_ep=40, per=60, seed=3):
    """States of a slowly varying 2-state system, one random energy per episode: instants of an episode are close."""
    g = torch.Generator().manual_seed(seed)
    amp = torch.rand(n_ep, generator=g, dtype=torch.float64) * 1.2 + 0.1
    ph = torch.rand(n_ep, per, generator=g, dtype=torch.float64).cumsum(1) * 0.05
    x = torch.stack([amp[:, None] * torch.sin(ph), amp[:, None] * torch.cos(ph)], -1)
    return x.reshape(-1, 2), torch.arange(n_ep).repeat_interleave(per)


def check_held_out_probe(omega_units=W0, steps=1500):
    from least_action_wm.metrics.sensitivity import fit_probe_held_out
    x, ep = episodes_of()
    tr, va = ep < 30, ep >= 30
    probe, rep = fit_probe_held_out(embed(x[tr]), x[tr, 0], x[tr, 1] * omega_units, embed(x[va]), x[va, 0],
                                    x[va, 1] * W0, steps=steps)
    assert rep["val"]["angle_rad"] < 0.1 and rep["val"]["omega_rad_s"] < 0.5, rep


def test_held_out_probe_reads_unseen_episodes():
    check_held_out_probe()
    with pytest.raises(AssertionError):  # broken: trained on omega in the wrong units, caught on the held-out episodes
        check_held_out_probe(omega_units=1.0)


def test_probe_architectures():
    from least_action_wm.metrics.sensitivity import Probe
    assert [m.out_features for m in Probe(64).net if hasattr(m, "out_features")] == [128, 128, 3]
    assert [m.out_features for m in Probe(64, (256, 256, 256)).net if hasattr(m, "out_features")] == [256, 256, 256, 3]


def _fd_check(central_diff):
    """Central differences of a smooth batched cost against its closed-form gradient, at 3 points."""
    import numpy as np
    rng = np.random.default_rng(0)
    w = rng.normal(size=5)
    f = lambda X: np.sin(X @ w) + (X ** 2).sum(1)  # noqa: E731
    U = rng.normal(size=(3, 5))
    g = np.cos(U @ w)[:, None] * w[None] + 2 * U
    return float(np.abs(central_diff(f, U, 1e-4) - g).max())


def test_central_diff_both_ways():
    import numpy as np
    from least_action_wm.metrics.sensitivity import central_diff
    assert _fd_check(central_diff) < 1e-6

    def half_step(f, U, eps):  # broken: divides by eps instead of 2 eps
        return central_diff(f, U, eps) * 2

    def rows_mixed(f, U, eps):  # broken: plus and minus rows unpacked in the wrong order
        P, N = U.shape
        E = np.eye(N) * eps
        rows = np.concatenate([U[:, None] + E[None], U[:, None] - E[None]], 1).reshape(-1, N)
        v = np.asarray(f(rows)).reshape(P, N, 2)
        return (v[..., 0] - v[..., 1]) / (2 * eps)
    assert _fd_check(half_step) > 0.1
    assert _fd_check(rows_mixed) > 0.1
