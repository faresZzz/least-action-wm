"""Task 7 instruments: nonlinear probe, physical gramian, fidelity of the sensitivities, contraction.

Definitions and rules: JOURNAL.md, 2026-11-16, task 7. All of them read a function `final(u_blocks) -> (theta_H,
omega_H / omega0)` of the block torques, so the oracle (true physics, no probe) and a model (rollout then probe) go
through the same code.
"""
from __future__ import annotations

import math

import torch
from torch import nn

from least_action_wm.envs.pendulum import G

W0 = math.sqrt(G)


def sensitivities(final, u_blocks):
    """J (2, N): column k = d(theta_H, omega_H / omega0) / d u_k, for one plan u_blocks (N,)."""
    u = torch.as_tensor(u_blocks, dtype=torch.float64).detach()
    with torch.enable_grad():
        return torch.autograd.functional.jacobian(lambda v: final(v.unsqueeze(0)).reshape(-1).double(), u)


def gramian(J):
    """Physical gramian W_H = sum_k J_k J_k^T (2 x 2) and its summary."""
    W = J @ J.T
    ev = torch.linalg.eigvalsh(W)
    return W, {"lam_min": float(ev[0]), "lam_max": float(ev[-1]), "trace": float(W.trace())}


def fidelity(J_model, J_true):
    """Per action age a = N - 1 - k: cosine between the model's and the true J_k, and the ratio of their norms."""
    cos = torch.nn.functional.cosine_similarity(J_model, J_true, dim=0)
    ratio = J_model.norm(dim=0) / J_true.norm(dim=0)
    return {"age": list(range(J_true.shape[1] - 1, -1, -1)), "cos": cos.tolist(), "ratio": ratio.tolist()}


def central_diff(f, U, eps):
    """Gradient of a batched scalar function f: (B, N) -> (B,) at each row of U (P, N), by central differences.

    For costs that are not differentiable (true frames go through the numpy renderer); one batched call of f.
    """
    import numpy as np
    U = np.asarray(U, dtype=np.float64)
    P, N = U.shape
    E = np.eye(N) * eps
    rows = np.concatenate([U[:, None] + E[None], U[:, None] - E[None]], 1).reshape(-1, N)  # (P * 2N, N)
    v = np.asarray(f(rows), dtype=np.float64).reshape(P, 2, N)
    return (v[:, 0] - v[:, 1]) / (2 * eps)


def logdet_per_dim(J):
    """(1/n) log|det J| in float64 (slogdet: a contracting map underflows det long before its log is meaningful)."""
    sign, la = torch.linalg.slogdet(J.double())
    return float("-inf") if sign == 0 else float(la) / J.shape[0]


def companion(G_ctx, h, d):
    """Full context map of an h-latent predictor, (z_{t-h+1} .. z_t) -> (z_{t-h+2} .. z_{t+1}), from G = dz_{t+1}/d ctx."""
    J = torch.zeros(h * d, h * d, dtype=G_ctx.dtype)
    J[: (h - 1) * d, d:] = torch.eye((h - 1) * d, dtype=G_ctx.dtype)
    J[(h - 1) * d:] = G_ctx
    return J


# ---- the nonlinear probe ----
class Probe(nn.Module):
    """Full state -> (sin theta, cos theta, omega / omega0); 2 hidden layers of 128, tanh."""

    def __init__(self, n_in, hidden=(128, 128)):
        super().__init__()
        self.norm = nn.BatchNorm1d(n_in, affine=False)  # frozen after fit (eval mode): a fixed standardisation
        layers, prev = [], n_in
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.Tanh()]
            prev = h
        self.net = nn.Sequential(*layers, nn.Linear(prev, 3))

    def forward(self, x):
        return self.net(self.norm(x))

    def read(self, x):
        """(theta, omega / omega0) per row, differentiable."""
        y = self(x)
        return torch.stack([torch.atan2(y[:, 0], y[:, 1]), y[:, 2]], -1)


def probe_targets(theta, omega):
    return torch.stack([torch.sin(theta), torch.cos(theta), omega / W0], -1).float()


def fit_probe(X, theta, omega, steps=3000, lr=3e-3, seed=0, test_frac=0.2):
    """Fit on (1 - test_frac) of the rows, report the held-out angle error (rad, wrapped) and omega error (rad/s)."""
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(X), generator=g)
    n_test = int(test_frac * len(X))
    te, tr = perm[:n_test], perm[n_test:]
    torch.manual_seed(seed)
    probe = Probe(X.shape[1])
    Y = probe_targets(torch.as_tensor(theta), torch.as_tensor(omega))
    opt = torch.optim.Adam(probe.parameters(), lr=lr)
    probe.train()
    for _ in range(steps):
        opt.zero_grad()
        nn.functional.mse_loss(probe(X[tr]), Y[tr]).backward()
        opt.step()
    probe.eval()
    for p in probe.parameters():
        p.requires_grad_(False)
    with torch.no_grad():
        r = probe.read(X[te])
        th, om = torch.as_tensor(theta)[te], torch.as_tensor(omega)[te]
        err_th = torch.remainder(r[:, 0] - th + math.pi, 2 * math.pi) - math.pi
        report = {"angle_rad": float(err_th.abs().mean()), "omega_rad_s": float((r[:, 1] * W0 - om).abs().mean())}
    return probe, report


def probe_errors(probe, X, theta, omega):
    """Mean absolute angle error (rad, wrapped) and omega error (rad/s) of a fitted probe on (X, theta, omega)."""
    with torch.no_grad():
        r = probe.read(X)
        th, om = torch.as_tensor(theta, dtype=r.dtype), torch.as_tensor(omega, dtype=r.dtype)
        err_th = torch.remainder(r[:, 0] - th + math.pi, 2 * math.pi) - math.pi
        return {"angle_rad": float(err_th.abs().mean()), "omega_rad_s": float((r[:, 1] * W0 - om).abs().mean())}


def fit_probe_held_out(X, theta, omega, X_val, theta_val, omega_val, hidden=(128, 128), steps=10000, lr=3e-3, seed=0):
    """Probe rule of 17/11 (redone): full-batch Adam, cosine decay of the step to 0, error on held-out EPISODES."""
    torch.manual_seed(seed)
    probe = Probe(X.shape[1], hidden)
    Y = probe_targets(torch.as_tensor(theta), torch.as_tensor(omega))
    opt = torch.optim.Adam(probe.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=0.0)
    probe.train()
    for _ in range(steps):
        opt.zero_grad()
        nn.functional.mse_loss(probe(X), Y).backward()
        opt.step()
        sched.step()
    probe.eval()
    for p in probe.parameters():
        p.requires_grad_(False)
    return probe, {"train": probe_errors(probe, X, theta, omega), "val": probe_errors(probe, X_val, theta_val, omega_val)}
