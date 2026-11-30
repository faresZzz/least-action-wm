"""Per-episode measures of the protocol that need no model (task 6): success at two levels, effort, pumping, failure."""
from __future__ import annotations

import numpy as np

from least_action_wm.envs.pendulum import G, energy
from least_action_wm.metrics.success import first_in_box, in_goal_box

HOLD_FRAMES = 10  # "held": 10 frames in a row in the box, 0.1 s apart, so 0.9 s from first to last


def wrap(a):
    return np.angle(np.exp(1j * np.asarray(a, float)))


def first_held(states, n=HOLD_FRAMES):
    """First frame of a run of `n` consecutive frames inside the goal box, or None."""
    inside = in_goal_box(states[:, 0], states[:, 1]).astype(int)
    runs = np.convolve(inside, np.ones(n, int), "valid")
    hit = np.flatnonzero(runs == n)
    return int(hit[0]) if len(hit) else None


def measure(states, torques, dt=0.1, m=1.0, L=1.0):
    """states (T + 1, 2), torques (T,) of one episode -> dict of the protocol's measures."""
    lifted, held = first_in_box(states), first_held(states)
    end = lifted if lifted is not None else len(torques)
    u, om, th = torques[:end], states[:end, 1], states[:, 0]
    out = dict(lifted=lifted is not None, held=held is not None,
               t_lift=None if lifted is None else lifted * dt,
               energy_share=float(energy(th, states[:, 1], L, m).max() / (2 * m * G * L)),
               effort=float(np.sum(u**2) * dt),
               pump_share=float(np.mean(u * om > 0)) if end else 0.0,
               half_waves=int(np.sum(np.diff(np.sign(om[om != 0])) != 0)))
    if lifted is not None:
        out["mode"] = "success"
    elif np.all(np.abs(th - th[0]) < 0.5):
        out["mode"] = "still"
    elif np.any(np.abs(wrap(th - np.pi)) < 0.3):
        out["mode"] = "approached"
    else:
        out["mode"] = "other"
    return out
