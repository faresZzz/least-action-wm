"""Actuated pendulum with viscous friction: NumPy simulator, renderer, and a differentiable PyTorch oracle.

Physics, rendering and torque policy are LeHami's `lehami/data/pendulum_swingup.py` (commit f76f65f,
Apache-2.0, https://github.com/rominay/LeHami) with one addition, the friction term -gamma * dtheta:

    theta'' = -(g/L) sin(theta) + u / (m L^2) - gamma * theta'        (gamma in s^-1)

With gamma = 0 every operation is LeHami's, so the generated dataset is byte-identical to theirs.
Convention: theta = 0 hangs down, theta = pi is upright, positive clockwise.
"""
from __future__ import annotations

import numpy as np
import torch
from PIL import Image, ImageDraw

G = 9.81
BASE_DT = 0.05
SUBSTEP = 0.0125  # RK4 substep: 8 per frame at dt = 0.1 s
IMG_SIZE = 64
PIVOT = (IMG_SIZE // 2, IMG_SIZE // 2)
BOB_R_REF = 4.0
MAX_BOB_R = 6.0
MAX_ROD_PX = IMG_SIZE // 2 - MAX_BOB_R - 1


def bob_radius(m: float) -> float:
    """Radius of a constant-density bob, so mass is legible from one frame."""
    return float(min(MAX_BOB_R, BOB_R_REF * m ** (1.0 / 3.0)))


def _rk4_step(theta, dtheta, L, m, u, h, gamma=0.0):
    """One RK4 step, torque held constant across the step. Works on floats and on tensors."""
    sin = torch.sin if isinstance(theta, torch.Tensor) else np.sin

    def deriv(th, dth):
        acc = -(G / L) * sin(th) + u / (m * L * L)
        if gamma:  # skipped at gamma = 0 so the float operations are exactly LeHami's
            acc = acc - gamma * dth
        return dth, acc

    k1 = deriv(theta, dtheta)
    k2 = deriv(theta + h / 2 * k1[0], dtheta + h / 2 * k1[1])
    k3 = deriv(theta + h / 2 * k2[0], dtheta + h / 2 * k2[1])
    k4 = deriv(theta + h * k3[0], dtheta + h * k3[1])
    return (theta + h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]),
            dtheta + h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]))


def _substeps(dt: float) -> int:
    n = int(round(dt / SUBSTEP))
    assert abs(n * SUBSTEP - dt) < 1e-9, f"dt={dt} not a multiple of {SUBSTEP}"
    return n


def simulate(theta0, dtheta0, L, m, dt, n_frames, actions, gamma=0.0):
    """States (n_frames, 2) float32. `actions[t]` acts over [t, t+1); `actions[-1]` is a pad, never applied."""
    sub = _substeps(dt)
    out = np.empty((n_frames, 2), dtype=np.float32)
    th, om = theta0, dtheta0
    for t in range(n_frames):
        out[t] = (th, om)
        if t == n_frames - 1:
            break
        u = float(actions[t])
        for _ in range(sub):
            th, om = _rk4_step(th, om, L, m, u, SUBSTEP, gamma)
    return out


def rollout_torch(theta0, dtheta0, actions, L=1.0, m=1.0, dt=0.1, gamma=0.0):
    """Differentiable oracle. theta0, dtheta0: (B,); actions: (B, T), all applied.

    Returns states (B, T + 1, 2); gradients flow to the initial state and to every torque.
    """
    sub = _substeps(dt)
    th, om = theta0, dtheta0
    states = [torch.stack([th, om], -1)]
    for t in range(actions.shape[1]):
        u = actions[:, t]
        for _ in range(sub):
            th, om = _rk4_step(th, om, L, m, u, SUBSTEP, gamma)
        states.append(torch.stack([th, om], -1))
    return torch.stack(states, 1)


def energy(theta, dtheta, L=1.0, m=1.0):
    """Mechanical energy, zero at rest hanging down: 1/2 m L^2 w^2 + m g L (1 - cos theta)."""
    cos = torch.cos if isinstance(theta, torch.Tensor) else np.cos
    return 0.5 * m * L * L * dtheta**2 + m * G * L * (1 - cos(theta))


def torque_sequence(rng, n_frames, u_max, hold):
    """Piecewise-constant torque, uniform on [-u_max, u_max], held `hold` frames; last frame is a zero pad."""
    n_blocks = int(np.ceil(n_frames / hold))
    blocks = rng.uniform(-u_max, u_max, size=n_blocks)
    u = np.repeat(blocks, hold)[:n_frames]
    u[-1] = 0.0
    return u.astype(np.float32)


def render_frame(theta: float, rod_px: float, bob_px: float) -> np.ndarray:
    """64 x 64 RGB frame: grey rod, red bob, blue pivot on white."""
    img = Image.new("RGB", (IMG_SIZE, IMG_SIZE), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    bob_x = PIVOT[0] + rod_px * np.sin(theta)
    bob_y = PIVOT[1] + rod_px * np.cos(theta)
    draw.line([PIVOT, (bob_x, bob_y)], fill=(50, 50, 50), width=2)
    draw.ellipse([bob_x - bob_px, bob_y - bob_px, bob_x + bob_px, bob_y + bob_px], fill=(200, 50, 50))
    draw.ellipse([PIVOT[0] - 2, PIVOT[1] - 2, PIVOT[0] + 2, PIVOT[1] + 2], fill=(50, 50, 200))
    return np.array(img, dtype=np.uint8)
