"""Generate a pendulum pixel dataset in LeHami's HDF5 format, with optional friction.

Defaults are the protocol's weak pendulum (J1): 1 kg, 1 m, 900 episodes of 80 frames at 0.1 s, torque
uniform in +-12 N.m held 3 frames, LeHami's speed rejection (|omega| <= 2.5 sqrt(g/L) = 7.83 rad/s), seed 0.
J2 adds --friction (s^-1). J1-bis adds --u-max-rel: each cell's torque bound becomes u_max_rel x m g L (the same
ratio to the weight for every pendulum; 12 / g reproduces J1's +-12 N.m on the 1 kg, 1 m pendulum). With LeHami's flags and friction 0, the file is byte-identical to the one written by
LeHami's own `pendulum_swingup.py` (same RNG call order, same arrays, same attributes).

    python -m least_action_wm.data.make_dataset --out data/weak_pendulum.h5
    python -m least_action_wm.data.make_dataset --friction 0.3 --out data/weak_pendulum_g0.3.h5
    python -m least_action_wm.data.make_dataset --lengths 0.7 1 1.4 --masses 0.5 1 2 --n-per-cell 100 \
        --u-max-rel 1.2232415902140672 --out data/weak_pendulum_varie.h5
"""
from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import hdf5plugin
import numpy as np

from least_action_wm.envs.pendulum import (
    BASE_DT, G, IMG_SIZE, MAX_ROD_PX, SUBSTEP, bob_radius, render_frame, simulate, torque_sequence,
)


def generate(out, lengths=(1.0,), masses=(1.0,), dt_mult=2, n_per_cell=900, window=8.0, u_max=12.0, hold=3,
             omega_scale=2.0 / np.sqrt(G / 1.0), omega_cap=2.5, max_retries=200, seed=0, friction=0.0, u_max_rel=None):
    """Write the dataset to `out`; returns (n_rejected, n_uncapped) draws, as LeHami reports them.

    `u_max_rel` (None = off): the torque bound of the cell (L, m) is u_max_rel * m * G * L instead of `u_max`.
    The RNG call order is unchanged, so the default file stays byte-identical."""
    rng = np.random.default_rng(seed)
    L_max = max(lengths)
    dt = BASE_DT * dt_mult
    n_frames = int(round(window / dt))
    ep_states, ep_pixels, ep_actions, ep_meta = [], [], [], []
    n_rejected = n_uncapped = 0
    bounds = []
    for L in lengths:
        for m in masses:
            u_cell = u_max if u_max_rel is None else u_max_rel * m * G * L
            bounds.append(u_cell)
            rod_px, bob_px = MAX_ROD_PX * L / L_max, bob_radius(m)
            om_bound, om_cap = omega_scale * np.sqrt(G / L), omega_cap * np.sqrt(G / L)
            for _ in range(n_per_cell):
                for _attempt in range(max_retries):
                    th0 = rng.uniform(-np.pi, np.pi)
                    om0 = rng.uniform(-om_bound, om_bound)
                    u = torque_sequence(rng, n_frames, u_cell, hold)
                    st = simulate(th0, om0, L, m, dt, n_frames, u, friction)
                    if np.abs(st[:, 1]).max() <= om_cap:
                        break
                    n_rejected += 1
                else:
                    n_uncapped += 1
                ep_states.append(st)
                ep_actions.append(u[:, None])
                ep_pixels.append(np.stack([render_frame(float(a), rod_px, bob_px) for a in st[:, 0]]))
                ep_meta.append((L, m))

    ep_len = np.array([len(s) for s in ep_states], dtype=np.int64)
    ep_offset = np.concatenate([[0], np.cumsum(ep_len[:-1])]).astype(np.int64)
    states = np.concatenate(ep_states).astype(np.float32)
    out = Path(out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out, "w") as f:
        f.create_dataset("ep_len", data=ep_len)
        f.create_dataset("ep_offset", data=ep_offset)
        f.create_dataset("pixels", data=np.concatenate(ep_pixels).astype(np.uint8),
                         chunks=(1, IMG_SIZE, IMG_SIZE, 3), **hdf5plugin.Zstd(clevel=3))
        f.create_dataset("state", data=states)
        f.create_dataset("action", data=np.concatenate(ep_actions).astype(np.float32))
        f.create_dataset("length", data=np.array([mm[0] for mm in ep_meta], dtype=np.float32))
        f.create_dataset("mass", data=np.array([mm[1] for mm in ep_meta], dtype=np.float32))
        f.create_dataset("dt", data=np.full(len(ep_len), dt, dtype=np.float32))
        f.create_dataset("dt_mult", data=np.full(len(ep_len), dt_mult, dtype=np.int64))
        f.create_dataset("dt_frame", data=np.full((len(states), 1), dt, dtype=np.float32))
        f.attrs.update(base_dt=BASE_DT, substep=SUBSTEP, window=window,
                       lengths=np.array(lengths, dtype=np.float32), masses=np.array(masses, dtype=np.float32),
                       dt_mult=dt_mult, u_max=max(bounds), hold=hold, omega_scale=omega_scale, seed=seed,
                       actuated=True, rod_to_scale=True, bob_scales_with_mass=True)
        if friction:  # absent at 0 to keep LeHami's file byte-identical; readers default to 0
            f.attrs["friction"] = friction
        if u_max_rel is not None:  # same rule: absent when off; u_max above is then the largest cell bound
            f.attrs["u_max_rel"] = u_max_rel
    return n_rejected, n_uncapped


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lengths", type=float, nargs="+", default=[1.0])
    ap.add_argument("--masses", type=float, nargs="+", default=[1.0])
    ap.add_argument("--n-per-cell", type=int, default=900)
    ap.add_argument("--u-max", type=float, default=12.0)
    ap.add_argument("--u-max-rel", type=float, default=None, help="torque bound per cell, in units of m g L")
    ap.add_argument("--friction", type=float, default=0.0, help="gamma, s^-1")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rej, unc = generate(a.out, a.lengths, a.masses, n_per_cell=a.n_per_cell, u_max=a.u_max,
                        seed=a.seed, friction=a.friction, u_max_rel=a.u_max_rel)
    print(f"{a.out}: rejected {rej} draws for the speed cap, {unc} episodes kept over the cap")


if __name__ == "__main__":
    main()
