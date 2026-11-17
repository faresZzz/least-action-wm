"""J0 gate: LeHami's own evaluation (tables 1 and 2 of arXiv 2610.15267) run on OUR J0 checkpoints.

The commands are LeHami's runners (`actuated_pendulum.sh`, `actuated_planning.sh`) written out, with our venv's python
and explicit paths, because the runners call `uv run` in LeHami's repo and glob checkpoint dirs by LeHami's suffixes:
- table 1: run_eval.py -> dump_probe_fit_scatter.py (probe_features.npz) -> fit_capacity_probes.py
  (results/capacity_probes.csv; rows split == test, k == 0; MAE theta x 100 = 1e-2 rad) -- the paper's notebook reads
  only that file;
- table 2: plan_pendulum_swingup.py at the paper's rungs (R = 15, 9, 6), CEM 300 x 30 x 30, 50 test episodes x 3
  planner seeds; clause success at the goal step from swingup_episodes.csv (err_theta_at_target < 0.1,
  err_omega_at_target < 0.5, both).
Targets: JOURNAL.md, 2026-11-16, written before any J0 training. One model seed here, against mean +- 2 s.d. of the
paper's three.
"""
from __future__ import annotations

import csv
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
LEHAMI = ROOT / "third_party" / "LeHami"
SRC = LEHAMI / "lehami" / "experiments" / "src"
RESULTS = LEHAMI / "lehami" / "experiments" / "results"
MANIFEST = LEHAMI / "lehami" / "data" / "split_pendulum_swingup_episode_srnn_K80_val.15_seed42.json"
EXP = {"a0q": "j0_a0q_s0", "b0s": "j0_b0s_s0"}
RUNGS = {15: "cell2_goal_H30_R15", 9: "cell3_goal_H30_R9", 6: "cell6_goal_H30_R6"}

# Paper, mean and s.d. over 3 model seeds. Table 1: (MAE theta 1e-2 rad, MAE omega rad/s, R2 omega) per probe.
TABLE1 = {
    "a0q": {"ridge": ((23.0, 2.0), (1.168, 0.001), (0.491, 0.005)),
            "knn25": ((6.8, 1.8), (0.419, 0.045), (0.889, 0.024)),
            "mlp": ((2.9, 0.4), (0.184, 0.019), (0.987, 0.004))},
    "b0s": {"ridge": ((1.4, 0.1), (2.422, 0.001), (-0.014, 0.001)),
            "knn25": ((1.1, 0.0), (2.508, 0.002), (-0.103, 0.001)),
            "mlp": ((1.9, 0.1), (2.419, 0.001), (-0.011, 0.001))},
}
METRICS = ("mae_theta_crad", "mae_omega", "r2_omega")
# Table 2: clause -> (success mean, s.d., replanning interval R chosen by the paper for that model).
TABLE2 = {
    "a0q": {"position": (0.480, 0.084, 9), "velocity": (0.527, 0.019, 6), "both": (0.304, 0.088, 6)},
    "b0s": {"position": (0.800, 0.019, 9), "velocity": (0.184, 0.027, 15), "both": (0.142, 0.033, 9)},
}


def eval_commands(arm, ckpt, device="cuda"):
    """Table 1 commands for one arm (LeHami's actuated_pendulum.sh, --eval-only)."""
    py, ckpt = sys.executable, str(ckpt)
    return [
        [py, str(SRC / "run_eval.py"), "--checkpoint", ckpt, "--manifest", str(MANIFEST), "--exp-name", EXP[arm],
         "--horizon", "76", "--rollout-seed", "0", "--device", device],
        [py, str(SRC / "dump_probe_fit_scatter.py"), "--checkpoint", ckpt, "--manifest", str(MANIFEST),
         "--exp-name", EXP[arm], "--dump-rollout", "--horizon", "76", "--device", device],
    ]


def probes_command(out="j0_capacity_probes.csv"):
    return [sys.executable, str(SRC / "fit_capacity_probes.py"), "--exps", ",".join(EXP.values()), "--out", out]


def plan_command(arm, ckpt, R, home, out, device="cuda", n_eval=50, planner_seeds=3):
    """Table 2 command for one arm and rung (LeHami's actuated_planning.sh)."""
    cmd = [sys.executable, str(SRC / "plan_pendulum_swingup.py"), "--checkpoints", f"{arm}_s0={ckpt}",
           "--goal-mode", "dataset", "--split", "test", "--goal-offset", "30", "--horizon", "30",
           "--receding", str(R), "--budget", "30", "--action-block", "3", "--n-eval", str(n_eval),
           "--planner-seeds", str(planner_seeds), "--ic-seed", "1234", "--u-max", "4.0",
           "--dataset", str(Path(home) / "pendulum_swingup.h5"), "--manifest", str(MANIFEST),
           "--cost", "terminal", "--success-at", "target", "--cem-samples", "300", "--cem-iters", "30",
           "--cem-elites", "30", "--theta-tol", "0.1", "--omega-tol", "0.5", "--device", device, "--out", str(out)]
    return cmd + (["--replan"] if R < 30 else [])


def prepare_home(home, dataset):
    """$STABLEWM_HOME for the evaluation: the J0 set where every LeHami script looks for it."""
    home = Path(home)
    (home / "datasets").mkdir(parents=True, exist_ok=True)
    for p in (home / "pendulum_swingup.h5", home / "datasets" / "pendulum_swingup.h5"):
        if not p.exists():
            p.symlink_to(Path(dataset).resolve())
    return home


def fresh_results(results=None):
    """Remove LeHami's results/<exp> of our J0 exps before evaluating. run_eval.py reuses a cached probe.pkl whose only
    check is the input size (run_eval.py, _load_cached_probe), so a probe fitted on other checkpoints of the same
    model (the smoke ones, 16/11) would be read silently. Fails loudly if anything is left."""
    results = Path(results or RESULTS)
    for e in EXP.values():
        shutil.rmtree(results / e, ignore_errors=True)
        if (results / e).exists():
            raise RuntimeError(f"could not clear {results / e}: a stale probe could be reused")


def keep_results(work, arm, results=None):
    """Copy LeHami's outputs for one model (probe and rollout metrics at every step k, latents, probes) next to the gate
    report, replacing any older copy. They are written under LeHami's results/, which never leaves the Modal container:
    in J0 (16/11) only the capacity CSV came back, and the rollout measures of the real checkpoints were lost."""
    src, dst = Path(results or RESULTS) / EXP[arm], Path(work) / "results" / EXP[arm]
    if not src.exists():
        return False
    shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(src, dst)
    return True


def run(cmd, home, log):
    env = dict(os.environ, STABLEWM_HOME=str(home))
    with open(log, "a") as f:
        f.write("\n$ " + " ".join(cmd) + "\n")
        f.flush()
        subprocess.run(cmd, env=env, cwd=LEHAMI, stdout=f, stderr=subprocess.STDOUT, check=True)


# ---------- reading the results ----------
def table1(csv_path):
    """{arm: {probe: (mae_theta_crad, mae_omega, r2_omega)}} from capacity_probes.csv, split test, k = 0."""
    out = {}
    for row in csv.DictReader(open(csv_path)):
        arm = next((a for a, e in EXP.items() if row["exp"] == e), None)
        if arm and row["split"] == "test" and int(row["k"]) == 0:
            out.setdefault(arm, {})[row["probe"]] = (100 * float(row["mae_theta_rad"]), float(row["mae_omega"]),
                                                     float(row["r2_omega"]))
    return out


def clauses(episodes_csv, tol_theta=0.1, tol_omega=0.5):
    """Success rate per clause over all rows (50 episodes x planner seeds), at the goal step."""
    rows = list(csv.DictReader(open(episodes_csv)))
    pos = [float(r["err_theta_at_target"]) < tol_theta for r in rows]
    vel = [float(r["err_omega_at_target"]) < tol_omega for r in rows]
    n = len(rows)
    return {"position": sum(pos) / n, "velocity": sum(vel) / n, "both": sum(p and v for p, v in zip(pos, vel)) / n}


def inside(value, mean, sd, k=2.0):
    return abs(value - mean) <= k * sd


def gate(t1, t2, cells=("table2", "r2_omega")):
    """Rows (table, arm, row, metric, ours, paper mean, s.d., inside, counts for the gate) and the verdict.

    `cells`: which cells decide the gate; the rest is reported. Default: the 6 successes of table 2 and the 6 R2 of
    omega of table 1 (recommendation to Captain, JOURNAL 2026-11-16; his answer sets it).
    """
    rows = []
    for arm, probes in TABLE1.items():
        for probe, targets in probes.items():
            for m, (mean, sd), ours in zip(METRICS, targets, t1[arm][probe]):
                rows.append(("1", arm, probe, m, ours, mean, sd, inside(ours, mean, sd), m in cells))
    for arm, cl in TABLE2.items():
        for clause, (mean, sd, R) in cl.items():
            ours = t2[arm][R][clause]
            rows.append(("2", arm, f"R = {R}", clause, ours, mean, sd, inside(ours, mean, sd), "table2" in cells))
    decisive = [r for r in rows if r[-1]]
    return rows, all(r[7] for r in decisive)


def report(rows, ok, cells):
    lines = ["# J0 : tables 1 et 2 de LeHami sur nos points (graine 0)", "",
             "Cibles écrites au JOURNAL avant l'entraînement (16/11). Une graine, contre moyenne ± 2 écarts types du "
             "papier (3 graines). Cellules qui décident de la porte : " + ", ".join(cells) + ".", "",
             "| Table | Modèle | Ligne | Mesure | Nous | Papier | Écart type | Dans ± 2 é.t. | Compte |",
             "| --- " * 9 + "|"]
    for t, arm, row, m, ours, mean, sd, ins, dec in rows:
        lines.append(f"| {t} | {arm} | {row} | {m} | {ours:.3f} | {mean:.3f} | {sd:.3f} | {'oui' if ins else 'NON'} | "
                     f"{'oui' if dec else ''} |")
    return "\n".join(lines + ["", f"**Porte de J0 : {'franchie' if ok else 'NON franchie'}.**", ""])


def evaluate(ckpts, dataset, work, device="cuda", n_eval=50, planner_seeds=3, cells=("table2", "r2_omega")):
    """Run tables 1 and 2 on the J0 checkpoints {arm: best.ckpt}, write work/j0_gate.md; returns (rows, ok)."""
    work = Path(work)
    home = prepare_home(work / "home", dataset)
    log = work / "eval.log"
    fresh_results()
    for arm, ckpt in ckpts.items():
        try:  # keep each model's outputs as soon as they exist, even if a later step fails
            for cmd in eval_commands(arm, ckpt, device):
                run(cmd, home, log)
        finally:
            keep_results(work, arm)
    run(probes_command(), home, log)
    shutil.copy2(RESULTS / "j0_capacity_probes.csv", work / "capacity_probes.csv")
    t2 = {}
    for arm, ckpt in ckpts.items():
        for R in sorted({R for _, _, R in TABLE2[arm].values()}):
            out = work / "planning" / RUNGS[R] / f"{arm}_s0"
            run(plan_command(arm, ckpt, R, home, out, device, n_eval, planner_seeds), home, log)
            t2.setdefault(arm, {})[R] = clauses(out / "swingup_episodes.csv")
    rows, ok = gate(table1(work / "capacity_probes.csv"), t2, cells)
    (work / "j0_gate.md").write_text(report(rows, ok, cells))
    return rows, ok


def rollout(ckpts, dataset, work, device="cuda"):
    """Only LeHami's run_eval.py on {arm: best.ckpt}: probes, then the open-loop rollout to 76 steps (the episodes have
    80 frames), with the probe metrics and the latent R2 at every step k (protocol, J0: rival "long accuracy", horizon
    informative when the latent position R2 exceeds 0.5). Redone on 17/11 because the J0 gate lost these outputs. No
    table 2, no capacity CSV: the gate itself is not rerun. Returns the arms whose outputs came back."""
    work = Path(work)
    home = prepare_home(work / "home", dataset)
    log = work / "eval.log"
    fresh_results()
    kept = []
    for arm, ckpt in ckpts.items():
        try:
            run(eval_commands(arm, ckpt, device)[0], home, log)
        finally:
            if keep_results(work, arm):
                kept.append(arm)
    return kept
