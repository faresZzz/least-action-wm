"""Stability of a learned latent map along its own rollouts (independent review of J1, 2026-11-19).

A volume-preserving map can still stretch: det J = 1 only says that the Lyapunov exponents sum to zero, so any
direction that shrinks is paid for by one that grows. These functions measure the growth itself, with no probe:

    lyapunov_spectrum   finite-time exponents of a product of step Jacobians (QR method), per step
    growth_rate         slope of log ||sensitivity|| against the age of the action, per frame
    secant_fidelity     cosine and norm ratio between a model's and the truth's finite response to a torque change
    leapfrog_modes      frozen-step linear stability of a separable leapfrog from the Hessians of K and V
    nearest             distance of states to a bank of on-manifold states, in the cost's own unit
    project             a state brought back onto the data surface (local PCA on its nearest bank states)
    gate                the free gate before any paid evaluation (rules: JOURNAL.md, 2026-11-23)

Every reading is tested both ways in tests/test_stability.py.
"""
from __future__ import annotations

import numpy as np
import torch


def lyapunov_spectrum(jacobians):
    """Finite-time Lyapunov exponents (per step, sorted high to low) of J_T ... J_1, by repeated QR.

    Without the re-orthonormalisation every column of the product aligns with the fastest direction and the
    spectrum collapses onto its first exponent: the QR at each step is what keeps the others readable.
    """
    n = jacobians[0].shape[0]
    Q = torch.eye(n, dtype=torch.float64)
    logs = torch.zeros(n, dtype=torch.float64)
    for J in jacobians:
        Q, R = torch.linalg.qr(J.double() @ Q)
        logs += torch.log(torch.abs(torch.diagonal(R)).clamp_min(1e-300))
    return (logs / len(jacobians)).sort(descending=True).values.numpy()


def growth_rate(norms, ages_frames):
    """Least-squares slope of log(norm) against the action's age in frames; norms <= 0 are left out."""
    n, a = np.asarray(norms, float), np.asarray(ages_frames, float)
    keep = n > 0
    if keep.sum() < 3:
        return float("nan")
    return float(np.polyfit(a[keep], np.log(n[keep]), 1)[0])


def secant_fidelity(d_model, d_true):
    """Rows = action blocks, columns = state coordinates. Per block: cosine and norm ratio (nan where truth is 0)."""
    m, t = np.asarray(d_model, float), np.asarray(d_true, float)
    nm, nt = np.linalg.norm(m, axis=1), np.linalg.norm(t, axis=1)
    ok = (nt > 0) & (nm > 0)
    cos = np.full(len(m), np.nan)
    cos[ok] = (m[ok] * t[ok]).sum(1) / (nm[ok] * nt[ok])
    ratio = np.full(len(m), np.nan)
    ratio[nt > 0] = nm[nt > 0] / nt[nt > 0]
    return cos, ratio


def leapfrog_modes(K_pp, V_qq, dt=1.0, tol=1e-6):
    """Frozen-step stability of q' = q + dt K'(p - dt/2 V'(q)), p' = ... : modes mu of dt^2 K_pp V_qq.

    A mode is neutral (a rotation) only if mu is real in (0, 4). mu < 0: a saddle, the step stretches by
    exp(asinh-type rate) per step. mu > 4: the step is too long for that curvature and flips with growth.
    Complex mu: K_pp V_qq is not symmetrisable there, growth as well. Returns the counts and the largest
    one-step growth factor over the modes.
    """
    mu = np.linalg.eigvals(dt * dt * np.asarray(K_pp, float) @ np.asarray(V_qq, float))
    cplx = np.abs(mu.imag) > tol * (1 + np.abs(mu))
    re = mu.real
    saddle, flip = ~cplx & (re < -tol), ~cplx & (re > 4 + tol)
    # one-step multipliers solve lam + 1/lam = 2 - mu
    half = (2 - mu) / 2
    lam = half + np.sqrt(half * half - 1 + 0j)
    growth = np.maximum(np.abs(lam), 1 / np.maximum(np.abs(lam), 1e-300))
    return dict(n=len(mu), neutral=int((~cplx & ~saddle & ~flip).sum()), saddle=int(saddle.sum()),
                flip=int(flip.sum()), complex=int(cplx.sum()), max_growth=float(growth.max()))


def nearest(X, bank, chunk=512):
    """Mean squared distance per coordinate from each row of X to its nearest row of `bank` (cost unit)."""
    X, bank = torch.as_tensor(X, dtype=torch.float32), torch.as_tensor(bank, dtype=torch.float32)
    out = [torch.cdist(X[i:i + chunk], bank, compute_mode="donot_use_mm_for_euclid_dist").min(1).values ** 2 / X.shape[1] for i in range(0, len(X), chunk)]
    return torch.cat(out).numpy()


def project(x, bank, k=12, dim=2):
    """Bring a normalised state back onto the data: its projection on the plane (local PCA, `dim` directions)
    through its k nearest bank states. A diagnostic tool, never a planner: it reads the training set."""
    P = bank[torch.cdist(x[None], bank, compute_mode="donot_use_mm_for_euclid_dist")[0].topk(k, largest=False).indices]
    mu = P.mean(0)
    V = torch.linalg.svd(P - mu, full_matrices=False)[2][:dim]
    return mu + (x - mu) @ V.T @ V


# ---- the free gate (JOURNAL.md, 2026-11-23, decision of Captain) ----
ONE_STEP_MAX = 0.30      # one-step error at 5 to 8 rad/s, as a share of "nothing moves"
STRETCH_MARGIN = 0.05    # largest exponent allowed above the true pendulum's, per frame
RESPONSE_BAND = (0.1, 10.0)  # response to the oldest torque, model / truth


def gate(one_step_ratio, lam_zero, lam_true_zero, lam_opt, lam_true_opt, oldest_ratio):
    """Three controls a model must pass before a paid closed-loop evaluation; all three are needed, none is enough.

    one_step  : at high speed, one step beats "nothing moves" by a wide margin (the state is a usable state)
    stretch   : the rollout does not stretch faster than the true pendulum, on the zero plan and on the optimal plan
    response  : the oldest torque still moves the final state, by about the true amount (neither lost nor blown up)
    A missing number (None or nan) fails its control: a model is never waved through on a measure that did not run.
    """
    def ok(x):
        return x is not None and x == x

    c1 = ok(one_step_ratio) and one_step_ratio < ONE_STEP_MAX
    c2 = (all(ok(x) for x in (lam_zero, lam_true_zero, lam_opt, lam_true_opt))
          and lam_zero <= lam_true_zero + STRETCH_MARGIN and lam_opt <= lam_true_opt + STRETCH_MARGIN)
    c3 = ok(oldest_ratio) and RESPONSE_BAND[0] <= oldest_ratio <= RESPONSE_BAND[1]
    return dict(one_step=bool(c1), stretch=bool(c2), response=bool(c3), passes=bool(c1 and c2 and c3))
