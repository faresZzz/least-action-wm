"""The planning cost of the protocol, identical for every planner and every model.

    J(u) = (1/d) sum_i ((z_H,i - z*_i) / max(sigma_i, sigma_min))^2  +  (lambda / N) sum_b (u_b / (m g L))^2

u holds one torque per block of `hold` frames (N blocks); z_H is the predicted state at the horizon, z* the goal
encoding, sigma the per-dimension std of the latent on the training set. Trailing dims of z are flattened, so a
goal clip (k frames x d) works the same way. The LeWM term on differences of neighbouring latents comes with the
model adapters (task 7).
"""
from __future__ import annotations

import torch

from least_action_wm.envs.pendulum import G


def expand_blocks(u_blocks: torch.Tensor, n_frames: int, hold: int = 3) -> torch.Tensor:
    """(B, N) block torques -> (B, n_frames) frame torques, each block held `hold` frames."""
    return u_blocks.repeat_interleave(hold, dim=-1)[..., :n_frames]


def goal_cost(z_h, z_star, sigma, sigma_min=0.0):
    """Mean normalised squared distance to the goal, per batch element: (B, ...) -> (B,)."""
    scale = torch.clamp(torch.as_tensor(sigma, dtype=z_h.dtype), min=sigma_min)
    return (((z_h - z_star) / scale) ** 2).flatten(1).mean(1)


def effort_cost(u_blocks, lam, m=1.0, L=1.0):
    """(lambda / N) sum_b (u_b / m g L)^2 per batch element: (B, N) -> (B,)."""
    return lam * ((u_blocks / (m * G * L)) ** 2).mean(-1)


def cost(z_h, z_star, u_blocks, sigma, lam, sigma_min=0.0, m=1.0, L=1.0):
    return goal_cost(z_h, z_star, sigma, sigma_min) + effort_cost(u_blocks, lam, m, L)
