"""Task 7 on the smoke models: sigma and its floor, probe, physical gramian, fidelity of the sensitivities, contraction.

    uv run python scripts/task7_smoke.py      # needs the checkpoints of scripts/task7_train_smoke.py

Smoke models are 200 training steps: this checks that every instrument runs end to end on a real checkpoint.
None of these numbers is a result (protocol, "Ce qui ne compte pas"). Rules: JOURNAL.md, 2026-11-16, task 7.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import h5py
import numpy as np
import torch

from least_action_wm.envs.pendulum import rollout_torch, simulate
from least_action_wm.metrics.sensitivity import (W0, companion, fidelity, fit_probe, gramian, logdet_per_dim,
                                                 sensitivities)
from least_action_wm.models.dynamics import LatentModel
from least_action_wm.optimum.casadi_pendulum import optimum
from least_action_wm.planning.cost import expand_blocks
from task7_train_smoke import ARMS, ckpt_path

ROOT = Path(__file__).resolve().parents[1]
HORIZONS = (9, 21, 42, 81)
FREE, U_MAX, HOLD = 5, 4.0, 3
torch.set_num_threads(4)  # the Mac also runs the CTE confirmation tonight


def instants(m, n_ep=100, per_ep=20, seed=0):
    """2 000 instants of the dataset: full states, cost features, true (theta, omega) at the latent's instant."""
    rng = np.random.default_rng(seed)
    with h5py.File(ROOT / "data" / "weak_pendulum.h5") as f:
        off, ln, st = f["ep_offset"][:], f["ep_len"][:], f["state"][:]
    X, F, TH, OM = [], [], [], []
    for e in rng.choice(len(ln), n_ep, replace=False):
        s = st[off[e]:off[e] + ln[e]].astype(np.float64)
        lat = m.encode(s[:, 0])
        j = rng.choice(np.arange(m.n_frames - m.window, len(lat)), per_ep, replace=False)
        ctx = m.states_at(lat, j)
        X.append(torch.cat(ctx, -1) if m.kind == "lehami" else ctx.flatten(1))
        F.append(m.features(ctx))
        t = j + m.window - 1 - m.lag  # the instant latent j stands for
        TH.append(s[t, 0])
        OM.append(s[t, 1])
    return torch.cat(X), torch.cat(F), np.concatenate(TH), np.concatenate(OM)


def start():
    """Bottom at rest, then the 5 free frames: observed angles and the true state now."""
    s = simulate(0.0, 0.0, 1.0, 1.0, 0.1, FREE + 1, np.zeros(FREE + 1))
    return s[:, 0], s[-1]


def finals(m, probe, thetas, x_now, H):
    ctx = m.context(thetas)
    past = None if m.n_past == 0 else [0.0] * m.n_past

    def model_final(u):
        traj = m.rollout(ctx, expand_blocks(u, H, HOLD), past)
        return probe.read(m.final_state(ctx, traj))

    def true_final(u):
        x = torch.as_tensor(x_now, dtype=torch.float64)
        tr = rollout_torch(x[0].expand(len(u)), x[1].expand(len(u)), expand_blocks(u, H, HOLD))[:, -1]
        return torch.stack([tr[:, 0], tr[:, 1] / W0], -1)
    return ctx, past, model_final, true_final


def contraction(m, ctx, past, u_frames):
    """Mean (1/n) log|det| of one latent step along the rollout, at the torques actually played."""
    traj = m.rollout(ctx, u_frames.unsqueeze(0), past)
    if m.kind == "lehami":
        states = [ctx] + traj[:-1]
        return {"full": float(np.mean([logdet_per_dim(m.step_jacobian(s, u_frames[t:t + 1]))
                                       for t, s in enumerate(states)]))}
    seq = torch.cat([ctx, torch.stack(traj, 1)], 1)
    u_all = torch.cat([torch.zeros(m.n_past) if past is None else torch.tensor(past, dtype=torch.float32),
                       u_frames.float()])
    full, newest = [], []
    for t in range(len(traj)):
        G = m.step_jacobian(seq[:, t:t + m.h], u_all[t:t + m.h])
        full.append(logdet_per_dim(companion(G, m.h, m.d)))
        newest.append(logdet_per_dim(G[:, (m.h - 1) * m.d:]))
    return {"full": float(np.mean(full)), "newest": float(np.mean(newest))}


def plans(H):
    N = H // HOLD
    out = {"zero": torch.zeros(N),
           "random": (torch.rand(N, generator=torch.Generator().manual_seed(0)) * 2 - 1) * U_MAX}
    if H == 42:
        out["optimum"] = torch.as_tensor(optimum(42).torques[::HOLD].copy())
    return out


def measure(arm):
    t0 = time.time()
    m = LatentModel.from_checkpoint(ckpt_path(arm))
    X, F, TH, OM = instants(m)
    rep = {"arm": arm, "frames": m.n_frames, "past": m.n_past, "lag": m.lag, "sigma": m.fit_sigma(F)}
    probe, rep["probe"] = fit_probe(X, TH, OM)
    thetas, x_now = start()
    rep["gramian"], rep["fidelity"], rep["contraction"] = [], [], []
    for H in HORIZONS:
        ctx, past, model_final, true_final = finals(m, probe, thetas, x_now, H)
        for name, u in plans(H).items():
            Jm, Jt = sensitivities(model_final, u), sensitivities(true_final, u)
            gm, gt = gramian(Jm)[1], gramian(Jt)[1]
            rep["gramian"].append({"H": H, "plan": name, "model": gm, "oracle": gt,
                                   "ratio_trace": gm["trace"] / gt["trace"]})
            f = fidelity(Jm, Jt)
            rep["fidelity"].append({"H": H, "plan": name, "cos_youngest": f["cos"][-1], "cos_oldest": f["cos"][0],
                                    "median_cos": float(np.median(f["cos"])),
                                    "median_ratio": float(np.median(f["ratio"]))})
            if H == 42 and name != "optimum":
                rep["contraction"].append({"plan": name, **contraction(m, ctx, past, expand_blocks(u, H, HOLD))})
    rep["seconds"] = round(time.time() - t0, 1)
    return rep


def table(reps):
    L = ["# Tâche 7 : instruments sur les modèles de fumée", "",
         "**Fumée, pas un résultat.** 200 pas d'entraînement, graine 0, jeu « pendule faible ». Ces chiffres vérifient "
         "que chaque instrument tourne de bout en bout sur un vrai point de sauvegarde ; aucun n'est rapporté ni ne fige "
         "une valeur (protocole, « Ce qui ne compte pas »). Règles : JOURNAL.md, 16/11, tâche 7.", "",
         "| Bras | images / couples passés / retard | σ_min | plafonnées (position / vitesse) | sonde : angle (rad) / ω (rad/s) | durée (s) |",
         "| --- | --- | --- | --- | --- | --- |"]
    for r in reps:
        s, p = r["sigma"], r["probe"]
        L.append(f"| {r['arm']} | {r['frames']} / {r['past']} / {r['lag']} | {s['sigma_min']:.3g} | "
                 f"{s['clamped_pos']:.0%} / {s['clamped_vel']:.0%} | {p['angle_rad']:.3f} / {p['omega_rad_s']:.3f} | "
                 f"{r['seconds']} |")
    L += ["", "## Gramien physique : rapport de la trace au modèle sur l'oracle", "",
          "| Bras | plan | " + " | ".join(f"H = {H}" for H in HORIZONS) + " |", "| --- | --- |" + " --- |" * 4]
    for r in reps:
        for plan in ("zero", "random", "optimum"):
            row = {g["H"]: g["ratio_trace"] for g in r["gramian"] if g["plan"] == plan}
            L.append(f"| {r['arm']} | {plan} | " + " | ".join(f"{row[H]:.3g}" if H in row else "" for H in HORIZONS) + " |")
    L += ["", "## Fidélité des sensibilités (plan nul)", "",
          "| Bras | H | cos, action la plus récente | cos, la plus ancienne | cos médian | rapport des normes médian |",
          "| --- | --- | --- | --- | --- | --- |"]
    for r in reps:
        for f in r["fidelity"]:
            if f["plan"] == "zero":
                L.append(f"| {r['arm']} | {f['H']} | {f['cos_youngest']:.2f} | {f['cos_oldest']:.2f} | "
                         f"{f['median_cos']:.2f} | {f['median_ratio']:.3g} |")
    L += ["", "## Contraction, H = 42 : (1/n) log |det| d'un pas latent, moyenne le long du déroulé", "",
          "| Bras | plan | full | newest |", "| --- | --- | --- | --- |"]
    for r in reps:
        for c in r["contraction"]:
            new = f"{c['newest']:.3g}" if "newest" in c else "—"  # LeHami's step is already square: no 'newest'
            L.append(f"| {r['arm']} | {c['plan']} | {c['full']:.3g} | {new} |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    reps = [measure(a) for a in ARMS]
    out = ROOT / "runs" / "smoke" / "task7_smoke.json"
    out.write_text(json.dumps(reps, indent=1))
    (ROOT / "reports" / "task7_smoke.md").write_text(table(reps))
    print(table(reps))
