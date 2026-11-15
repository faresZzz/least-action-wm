"""Goal box of the protocol (LeHami's thresholds): upright and nearly still, angle wrapped as in LeHami."""
from __future__ import annotations

import numpy as np

THETA_TOL = 0.1  # rad
OMEGA_TOL = 0.5  # rad/s


def in_goal_box(theta, omega, theta_tol=THETA_TOL, omega_tol=OMEGA_TOL):
    """|wrap(theta - pi)| < theta_tol and |omega| < omega_tol, elementwise (pi and -pi are both upright)."""
    err = np.angle(np.exp(1j * (np.asarray(theta, dtype=float) - np.pi)))
    return (np.abs(err) < theta_tol) & (np.abs(np.asarray(omega)) < omega_tol)


def first_in_box(states):
    """Index of the first frame of a (T, 2) trajectory inside the goal box ("lifted"), or None."""
    inside = in_goal_box(states[:, 0], states[:, 1])
    return int(np.argmax(inside)) if inside.any() else None
