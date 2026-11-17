"""Closing J0, last two checks (rules: JOURNAL.md, 2026-11-17, « réponses de Captain (14 h 10) »).

    uv run python scripts/j0_finish.py     # -> runs/j0_close/finish.json, probes saved in runs/j0_close/probe_<arm>.pt

4. Share of pixel-identical successive frames near the top, J0 and J1 renderings.
5. Angle predicted by each model along the optimal plan (H = 42) against the true one, read by the redone probe.
"""
from __future__ import annotations

import json
import math

import numpy as np
import torch

from j0_close import CKPT, L_MAX, OUT, SPLIT, dataset
from j0_probe import ARCHS, N_TRAIN_EP, all_instants
from least_action_wm.envs.pendulum import rollout_torch
from least_action_wm.metrics.j0_close import identical_pair_share
from least_action_wm.metrics.sensitivity import fit_probe_held_out
from least_action_wm.models.dynamics import LatentModel
from least_action_wm.optimum.casadi_pendulum import optimum
from least_action_wm.planning.cost import expand_blocks
from task7_smoke import HOLD, start

H = 42


def predicted_angles(m, probe, thetas, u_frames):
    """Angle read by the probe at every frame of the model's rollout (instants 1 .. H)."""
    ctx = m.context(thetas)
    past = None if m.n_past == 0 else [0.0] * m.n_past
    with torch.no_grad():
        traj = m.rollout(ctx, u_frames[None].float(), past)
        if m.kind == "lehami":
            X = torch.cat([torch.cat(s, -1) for s in traj])
        else:
            seq = torch.cat([ctx, torch.stack(traj, 1)], 1)
            X = torch.cat([seq[:, t - m.h + 1:t + 1].flatten(1) for t in range(m.h, seq.shape[1])])
        return probe.read(X)[:, 0].numpy()[-len(u_frames):]


def main():
    out = {"pixels": {}}
    for name, L_max in (("J0", 1.4), ("J1", 1.0)):
        out["pixels"][name] = {w: identical_pair_share(w, L=1.0, L_max=L_max) for w in (0.25, 0.5, 1.0)}
    print("pixels", json.dumps(out["pixels"]), flush=True)

    D, train, _ = dataset()
    val = np.array(json.loads(SPLIT.read_text())["val_episode_indices"])
    tr_eps = np.random.default_rng(0).choice(train, N_TRAIN_EP, replace=False)
    thetas, x_now = start()
    u = torch.as_tensor(optimum(H).torques.copy())
    true = rollout_torch(torch.tensor([float(x_now[0])], dtype=torch.float64), torch.tensor([float(x_now[1])], dtype=torch.float64),
                         u[None].double())[0, 1:, 0].numpy()
    out["true_theta"] = true.tolist()
    for arm in ("a0q", "b0s"):
        m = LatentModel.from_checkpoint(CKPT[arm], "cpu", L_max=L_MAX)
        (X, TH, OM), (Xv, THv, OMv) = all_instants(m, D, tr_eps), all_instants(m, D, val)
        probe, rep = fit_probe_held_out(X, TH, OM, Xv, THv, OMv, hidden=ARCHS["A"])
        torch.save(probe.state_dict(), OUT / f"probe_{arm}.pt")
        pred = predicted_angles(m, probe, thetas, u)
        gap = np.abs(np.remainder(pred - true[-len(pred):] + math.pi, 2 * math.pi) - math.pi)
        out[arm] = {"probe_val": rep["val"], "pred_theta": pred.tolist(), "gap": gap.tolist(),
                    "max_gap": float(gap.max()), "first_over_half_pi": int(np.argmax(gap > math.pi / 2)) + 1
                    if (gap > math.pi / 2).any() else None}
        print(arm, json.dumps({k: out[arm][k] for k in ("probe_val", "max_gap", "first_over_half_pi")}), flush=True)
    a, b = out["a0q"]["max_gap"], out["b0s"]["max_gap"]
    out["hypothesis"] = "soutenue" if a > math.pi / 2 and b < math.pi / 4 else "non soutenue"
    (OUT / "finish.json").write_text(json.dumps(out, indent=1))
    print("hypothesis", out["hypothesis"])


if __name__ == "__main__":
    main()
