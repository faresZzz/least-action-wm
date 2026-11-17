"""Closing J0: the weight of velocity in the cost, and the one-step error by speed and angle ("geometry" rival).

Rules written before any computation: JOURNAL.md, 2026-11-17, « fermer J0 ». The model-side calls (encoding, one
predictor step) live in `models/dynamics.py`; this file holds the pure parts, tested on synthetic data.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from least_action_wm.envs.pendulum import simulate

OMEGA_EDGES = (0.0, 1.0, 2.0, 3.0, 5.0, math.inf)  # |omega| bins, rad/s
N_SECTORS = 8                                       # angle sectors of pi/4, sector 0 centred on the bottom


# ---- the weight of velocity ----
def arriving_clip(omega, n, theta_end=math.pi, L=1.0, m=1.0, dt=0.1):
    """Angles (n,) of the free motion (no torque, no friction) whose last frame is theta_end with velocity omega.

    Simulated from (theta_end, -omega), then played backwards: frictionless motion is reversible.
    """
    s = simulate(theta_end, -omega, L, m, dt, n, np.zeros(n))
    return s[::-1, 0].astype(np.float64).copy()


def cost_split(feats, goal, sigma, sigma_min):
    """Goal term of J per row (as `planning.cost.goal_cost`) and the share of it carried by the velocity half."""
    r = ((feats - goal) / torch.clamp(sigma, min=sigma_min)) ** 2
    half = r.shape[1] // 2  # first half position (q / z), second half velocity (p / dz), as in `fit_sigma`
    return r.mean(1), r[:, half:].sum(1) / r.sum(1)


def velocity_weight(c_angle, c_vel, share_vel, d_ref=0.1, w_ref=0.5):
    """rho = C_velocity(w_ref) / C_angle(d_ref) at the edges of the success box, and the velocity share there.

    c_angle, c_vel, share_vel: dicts {error size: value}, already averaged over both signs.
    """
    return {"rho": c_vel[w_ref] / c_angle[d_ref], "share_vel": share_vel[w_ref]}


def velocity_rule(rho, floor=0.1):
    """JOURNAL 17/11: the weight comes back if rho < 0.1 for a model or rho(b0s) < 0.1 rho(a0q). rho: {arm: value}."""
    low = [a for a, r in rho.items() if r < floor]
    twin = rho["b0s"] < floor * rho["a0q"]
    return {"returns": bool(low or twin), "low": low, "twin_below": bool(twin),
            "w_dz": None if not twin else rho["a0q"] / rho["b0s"]}


# ---- the one-step error by speed and angle ----
def sector(theta, n=N_SECTORS):
    """Angle sector of width 2 pi / n, sector 0 centred on the bottom (theta = 0), n / 2 on the top."""
    wrapped = np.remainder(np.asarray(theta, dtype=np.float64) + math.pi, 2 * math.pi) - math.pi
    return np.remainder(np.round(wrapped / (2 * math.pi / n)), n).astype(int)


def speed_bin(omega, edges=OMEGA_EDGES):
    """|omega| bin index (0 = slowest)."""
    return np.digitize(np.abs(np.asarray(omega, dtype=np.float64)), edges[1:-1])


def speed_ratio(err, omega, edges=OMEGA_EDGES):
    """R_omega = median error in the fastest bin / median error in the slowest bin."""
    b = speed_bin(omega, edges)
    return float(np.median(err[b == len(edges) - 2]) / np.median(err[b == 0]))


def paired_bootstrap(err_a, err_b, omega, episode, n_boot=1000, seed=0, edges=OMEGA_EDGES):
    """R_omega of a and b on the same instants, and R_a / R_b, with 95 % intervals from resampling whole episodes.

    Episodes are the independent unit: instants of one episode share its energy, so resampling instants would
    make the interval far too narrow.
    """
    episode = np.asarray(episode)
    groups = [np.flatnonzero(episode == e) for e in np.unique(episode)]

    def stats(rows):
        ra, rb = speed_ratio(err_a[rows], omega[rows], edges), speed_ratio(err_b[rows], omega[rows], edges)
        return ra, rb, ra / rb
    point = stats(np.arange(len(episode)))
    rng = np.random.default_rng(seed)
    boot = np.array([stats(np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))]))
                     for _ in range(n_boot)])
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    names = ("a", "b", "a_over_b")
    return {k: {"point": point[i], "lo": float(lo[i]), "hi": float(hi[i])} for i, k in enumerate(names)}


def geometry_verdict(ci_a_over_b):
    """JOURNAL 17/11: supported if the whole interval of R(a0q) / R(b0s) is above 1, weakened otherwise."""
    return "soutenue" if ci_a_over_b["lo"] > 1.0 else "affaiblie"


def table_by(err, key, n_keys):
    """Median error and count per key value (speed bin or sector)."""
    return [{"key": k, "n": int((key == k).sum()),
             "median": float(np.median(err[key == k])) if (key == k).any() else float("nan")} for k in range(n_keys)]


# ---- the gramian: reading the attendu ----
def fidelity_by_age(fid, hold=3, cut_frames=8):
    """Median cosine for actions younger / older than `cut_frames` frames (age in blocks of `hold`)."""
    ages, cos = np.array(fid["age"]), np.array(fid["cos"])
    old = ages * hold >= cut_frames
    return {"young": float(np.median(cos[~old])) if (~old).any() else float("nan"),
            "old": float(np.median(cos[old])) if old.any() else float("nan")}


def readable(probe_report, gramians, max_angle=0.1, max_omega=0.5):
    """JOURNAL 17/11 readability rule: probe inside the success box, every model gramian finite with trace > 0."""
    probe_ok = probe_report["angle_rad"] < max_angle and probe_report["omega_rad_s"] < max_omega
    gram_ok = all(math.isfinite(g["model"]["trace"]) and g["model"]["trace"] > 0 for g in gramians)
    return {"probe": bool(probe_ok), "gramian": bool(gram_ok), "readable": bool(probe_ok and gram_ok)}


# ---- closing J0, check 4: can the images show a given speed near the top? ----
def identical_pair_share(omega, L=1.0, L_max=1.0, n_phase=200, half_width=0.1, dt=0.1):
    """Share of successive frame pairs that are pixel-identical, for free motions arriving near the top at speed omega.

    Arrival angles pi + phi, phi regular in [-half_width, half_width]; each pair is the last two frames of the clip.
    """
    from least_action_wm.models.dynamics import render
    same = 0
    for phi in np.linspace(-half_width, half_width, n_phase):
        th = arriving_clip(omega, 2, theta_end=math.pi + phi, L=L, dt=dt)
        f = render(th, L=L, L_max=L_max)
        same += int(np.array_equal(f[0], f[1]))
    return same / n_phase
