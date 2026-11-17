"""The nonlinear probe redone (17/11), then measure 3 and the physical one-step error recomputed with it.

    uv run python scripts/j0_probe.py      # both J0 checkpoints -> runs/j0_close/probe.json

Rule written and committed before this ran: JOURNAL.md, 2026-11-17, « sonde non linéaire refaite » (commit f6a07e6).
"""
from __future__ import annotations

import json
import time

import numpy as np
import torch

from j0_close import CKPT, L_MAX, OUT, SPLIT, dataset, episode, gramian_measure, one_step_errors, train_instants
from least_action_wm.metrics.j0_close import (N_SECTORS, OMEGA_EDGES, readable, sector, speed_bin,
                                              table_by)
from least_action_wm.metrics.sensitivity import fit_probe_held_out
from least_action_wm.models.dynamics import LatentModel

ARCHS = {"A": (128, 128), "B": (256, 256, 256)}  # tried in this order, the first readable for both models is kept
N_TRAIN_EP = 250


def all_instants(m, D, eps):
    """Every usable instant of the episodes: full state, true (theta, omega) at the latent's instant."""
    X, TH, OM = [], [], []
    for e in eps:
        s, _, L, mass = episode(D, e)
        lat = m.encode(s[:, 0], L, mass)
        j = np.arange(m.n_frames - m.window, len(lat))
        ctx = m.states_at(lat, j)
        X.append(torch.cat(ctx, -1) if m.kind == "lehami" else ctx.flatten(1))
        t = j + m.window - 1 - m.lag
        TH.append(s[t, 0])
        OM.append(s[t, 1])
    return torch.cat(X), np.concatenate(TH), np.concatenate(OM)


def main():
    torch.manual_seed(0)
    D, train, test = dataset()
    val = np.array(json.loads(SPLIT.read_text())["val_episode_indices"])
    tr_eps = np.random.default_rng(0).choice(train, N_TRAIN_EP, replace=False)
    models, data = {}, {}
    for arm in ("a0q", "b0s"):
        m = LatentModel.from_checkpoint(CKPT[arm], "cpu", L_max=L_MAX)
        m.fit_sigma(train_instants(m, D, train)[1])  # sigma as in the measures (task 7 rule), for the latent error
        models[arm] = m
        data[arm] = (all_instants(m, D, tr_eps), all_instants(m, D, val))
        print(arm, "instants", len(data[arm][0][0]), "/", len(data[arm][1][0]), flush=True)
    rep = {"tries": {}}
    chosen = None
    for name, hidden in ARCHS.items():
        probes, ok = {}, True
        for arm in models:
            t0 = time.time()
            (X, TH, OM), (Xv, THv, OMv) = data[arm]
            probes[arm], r = fit_probe_held_out(X, TH, OM, Xv, THv, OMv, hidden=hidden)
            r["seconds"] = round(time.time() - t0, 1)
            r["readable_probe"] = r["val"]["angle_rad"] < 0.1 and r["val"]["omega_rad_s"] < 0.5
            rep["tries"].setdefault(name, {})[arm] = r
            ok &= r["readable_probe"]
            print(name, arm, json.dumps(r), flush=True)
        if ok:
            chosen = (name, probes)
            break
    rep["chosen"] = None if chosen is None else chosen[0]
    if chosen is not None:
        name, probes = chosen
        errs = {}
        for arm, m in models.items():
            g, f = gramian_measure(m, probes[arm])
            rep[arm] = {"gramian": g, "fidelity": f,
                        "readable": readable(rep["tries"][name][arm]["val"], g)}
            errs[arm] = one_step_errors(m, probes[arm], D, test)
            sb, sc = speed_bin(errs[arm]["omega"]), sector(errs[arm]["theta"])
            rep[arm]["one_step"] = {k: {"by_speed": table_by(errs[arm][k], sb, len(OMEGA_EDGES) - 1),
                                        "by_sector": table_by(errs[arm][k], sc, N_SECTORS),
                                        "median": float(np.median(errs[arm][k]))} for k in ("angle", "omega_err")}
            print(arm, "measure 3 redone", json.dumps(rep[arm]["readable"]), flush=True)
    (OUT / "probe.json").write_text(json.dumps(rep, indent=1, default=float))
    print("chosen", rep["chosen"])


if __name__ == "__main__":
    main()
