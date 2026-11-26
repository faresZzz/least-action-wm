"""Data loop (step 9): J1's dataset plus the closed-loop trajectories the planners of arm K played.

`weak_pendulum_boucle.h5` = the 900 episodes of `weak_pendulum.h5` copied unchanged, then 2 episodes of 80 frames
for each of the 120 closed-loop trajectories `runs/boucle_donnees/traj_K{k}_H{H}.npz` (k = 0, 1, 2; H = 42, 81):
keys `states` (E, 156, 2) true (theta, omega) from the first frame, `u` (E, 155), torque applied between state i and
i + 1 (zeros on the 5 free frames). Each 156-state trajectory is cut into the states [0, 80) and [75, 155).

Action convention, read from `make_dataset.generate` and `envs.pendulum.simulate`: `action[t]` is the torque held
over [t, t + 1), i.e. between `state[t]` and `state[t + 1]`, so it has the same index as the state it acts on; the
last action of an episode is a pad, always 0, never applied. Our `u[i]` is exactly that torque, so an episode on
states [a, a + 80) takes `action[t] = u[a + t]` for t < 79 and `action[79] = 0` (u[a + 79] would act after the last
state of the episode). The 3-frame hold of J1's torques only matters when J1 draws them; here every frame has its
own torque, and the file stores nothing about the hold beyond the copied `hold` attribute. Pixels are rendered like
J1: float32 theta, rod = MAX_ROD_PX (L = 1), bob = bob_radius(1.0). The new episodes append to the arrays
(indices 900..1139), dt = 0.1 s, dt_mult = 2, length = mass = 1, as J1's.

    python -m least_action_wm.data.boucle            # builds data/weak_pendulum_boucle.h5 and its split manifest
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path

import h5py
import hdf5plugin
import numpy as np

from least_action_wm.envs.pendulum import IMG_SIZE, MAX_ROD_PX, bob_radius, render_frame

ROOT = Path(__file__).resolve().parents[3]
N_FRAMES = 80
SOURCES = [(k, H) for k in range(3) for H in (42, 81)]
SRC_H5 = ROOT / "data" / "weak_pendulum.h5"
OUT_H5 = ROOT / "data" / "weak_pendulum_boucle.h5"
SRC_MANIFEST = ROOT / "configs" / "split_weak_pendulum_episode_srnn_K80_val.15_seed42.json"
OUT_MANIFEST = ROOT / "configs" / "split_weak_pendulum_boucle_episode_srnn_K80_val.15_seed42.json"
PENDING = "PENDING_BUILD"  # dataset_sha256 until `main` has built the file


def make_episode(states, u, dt=0.1):
    """(pixels (80, 64, 64, 3) uint8, state (80, 2) float32, action (80, 1) float32) of one episode.
    `states` (80, 2) and `u` (79,): u[t] acts between states[t] and states[t + 1]; the pad action[79] is 0."""
    states = np.asarray(states, dtype=np.float32)
    assert states.shape == (N_FRAMES, 2) and np.shape(u) == (N_FRAMES - 1,), (states.shape, np.shape(u))
    rod_px, bob_px = MAX_ROD_PX, bob_radius(1.0)
    pixels = np.stack([render_frame(float(a), rod_px, bob_px) for a in states[:, 0]]).astype(np.uint8)
    action = np.concatenate([np.asarray(u, dtype=np.float32), [0.0]]).astype(np.float32)[:, None]
    return pixels, states, action


def cut(states, u):
    """The two episodes of one 156-state trajectory: states [0, 80) and [75, 155), as (states, u) pairs."""
    assert states.shape == (156, 2) and u.shape == (155,)
    return [(states[a:a + N_FRAMES], u[a:a + N_FRAMES - 1]) for a in (0, 75)]


def load_trajectories(folder):
    """All (states, u) trajectories of the folder, in the fixed order of SOURCES then episode number."""
    out = []
    for k, H in SOURCES:
        z = np.load(Path(folder) / f"traj_K{k}_H{H}.npz")
        out += [(s, u) for s, u in zip(z["states"], z["u"])]
    return out


def build(trajs, src=SRC_H5, out=OUT_H5):
    """Write `out` = every array of `src` followed by the episodes cut from `trajs`; returns the number added."""
    new = [make_episode(s, u) for tr in trajs for s, u in cut(*tr)]
    n = len(new)
    with h5py.File(src, "r") as f:
        data = {k: f[k][:] for k in f}
        attrs = dict(f.attrs)
    dt = float(data["dt"][0])
    add = {"pixels": np.concatenate([p for p, _, _ in new]), "state": np.concatenate([s for _, s, _ in new]),
           "action": np.concatenate([a for _, _, a in new]), "ep_len": np.full(n, N_FRAMES, np.int64),
           "length": np.ones(n, np.float32), "mass": np.ones(n, np.float32),
           "dt": np.full(n, dt, np.float32), "dt_mult": np.full(n, int(data["dt_mult"][0]), np.int64),
           "dt_frame": np.full((n * N_FRAMES, 1), dt, np.float32)}
    data = {k: np.concatenate([v, add[k].astype(v.dtype)]) if k in add else v for k, v in data.items()}
    data["ep_offset"] = np.concatenate([[0], np.cumsum(data["ep_len"][:-1])]).astype(np.int64)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out, "w") as f:
        for k in ("ep_len", "ep_offset"):
            f.create_dataset(k, data=data[k])
        f.create_dataset("pixels", data=data["pixels"], chunks=(1, IMG_SIZE, IMG_SIZE, 3), **hdf5plugin.Zstd(clevel=3))
        for k in ("state", "action", "length", "mass", "dt", "dt_mult", "dt_frame"):
            f.create_dataset(k, data=data[k])
        f.attrs.update(attrs)
    return n


def file_sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def make_manifest(src_manifest, n_new, sha=PENDING, name="weak_pendulum_boucle"):
    """J1's manifest with `n_new` episodes appended to train (indices n_old .. n_old + n_new - 1); val and test as is.
    LeHami's train.py reads only split_method, train_frames, num_steps and the three index lists (it checks neither
    the sha256 nor dataset_stats); both are kept consistent anyway, stats as `data_prep._inspect_hdf5` writes them."""
    m = copy.deepcopy(json.loads(Path(src_manifest).read_text()))
    n_old, st = m["n_total_episodes"], m["dataset_stats"]
    assert st["ep_len_min"] == st["ep_len_max"] == N_FRAMES and len(st["ep_lengths"]) == n_old
    m["dataset_path"] = f"${{STABLEWM_HOME}}/datasets/{name}.h5"
    m["dataset_sha256"] = sha
    m["train_episode_indices"] += list(range(n_old, n_old + n_new))
    n = n_old + n_new
    m.update(n_total_episodes=n, n_train_episodes=len(m["train_episode_indices"]),
             n_train_frames=len(m["train_episode_indices"]) * N_FRAMES)
    st.update(n_episodes=n, n_frames=n * N_FRAMES, ep_len_mean=float(N_FRAMES),
              ep_offsets=list(range(0, n * N_FRAMES, N_FRAMES)), ep_lengths=[N_FRAMES] * n,
              ep_cells=st["ep_cells"] + [st["ep_cells"][0]] * n_new, ep_dt_mult=st["ep_dt_mult"] + [st["ep_dt_mult"][0]] * n_new)
    return m


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--traj-dir", default=str(ROOT / "runs" / "boucle_donnees"))
    a = ap.parse_args()
    missing = [f"traj_K{k}_H{H}.npz" for k, H in SOURCES if not (Path(a.traj_dir) / f"traj_K{k}_H{H}.npz").exists()]
    if missing:
        raise SystemExit(f"generation not finished, missing in {a.traj_dir}: {missing}")
    n = build(load_trajectories(a.traj_dir))
    OUT_MANIFEST.write_text(json.dumps(make_manifest(SRC_MANIFEST, n, file_sha256(OUT_H5)), indent=2) + "\n")
    print(f"{OUT_H5}: {n} episodes added; manifest {OUT_MANIFEST}")


if __name__ == "__main__":
    main()
