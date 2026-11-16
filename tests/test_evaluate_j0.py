"""J0 gate (run/evaluate_j0.py). The strongest check available without training: read LeHami's OWN raw outputs shipped
with the paper (paper_figures/data/actuated_pendulum, 3 model seeds) with our readers, and recover the paper's tables
1 and 2 = our pre-registered targets. A reader with a realistic defect must miss them (rule 31)."""
import csv
from pathlib import Path

import numpy as np
import pytest

from least_action_wm.run import evaluate_j0 as ev

SHIP = ev.LEHAMI / "paper_figures" / "data" / "actuated_pendulum"
PAPER_EXP = {"a0q": "exp079_a0q_lehami", "b0s": "exp072_b0s_lewm"}
pytestmark = pytest.mark.skipif(not SHIP.exists(), reason="LeHami's shipped paper data not cloned")


def seed_csv(tmp_path, seed):
    """The shipped capacity_probes.csv, seed `seed`, under our exp names."""
    rows = list(csv.DictReader(open(SHIP / "capacity_probes.csv")))
    out = tmp_path / f"probes_s{seed}.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        for r in rows:
            for arm, e in PAPER_EXP.items():
                if r["exp"] == f"{e}_s{seed}":
                    w.writerow(dict(r, exp=ev.EXP[arm]))
    return out


def recovers_table1(tmp_path, reader):
    per_seed = [reader(seed_csv(tmp_path, s)) for s in range(3)]
    digits = (1, 3, 3)  # the paper prints MAE theta .1f, MAE omega .3f, R2 .3f
    for arm, probes in ev.TABLE1.items():
        for probe, targets in probes.items():
            vals = np.array([t[arm][probe] for t in per_seed])
            for j, (mean, sd) in enumerate(targets):
                unit = 10.0 ** -digits[j]  # within 0.6 printed unit: the paper prints 2.9 where the data give 2.951
                if abs(vals[:, j].mean() - mean) > 0.6 * unit or abs(vals[:, j].std(ddof=1) - sd) > 0.6 * unit:
                    return False
    return True


def train_split_reader(path):  # broken on purpose: scores the probe on the training episodes
    out = {}
    for row in csv.DictReader(open(path)):
        arm = next((a for a, e in ev.EXP.items() if row["exp"] == e), None)
        if arm and row["split"] == "train" and int(row["k"]) == 0:
            out.setdefault(arm, {})[row["probe"]] = (100 * float(row["mae_theta_rad"]), float(row["mae_omega"]),
                                                     float(row["r2_omega"]))
    return out


def test_table1_reader_recovers_the_paper(tmp_path):
    assert recovers_table1(tmp_path, ev.table1)
    assert not recovers_table1(tmp_path, train_split_reader)


def recovers_table2(reader):
    for arm, cl in ev.TABLE2.items():
        for clause, (mean, sd, R) in cl.items():
            v = np.array([reader(SHIP / "planning" / ev.RUNGS[R] / f"{arm}_s{s}" / "swingup_episodes.csv")[clause]
                          for s in range(3)])
            if round(v.mean(), 3) != mean or round(v.std(ddof=0), 3) != sd:  # the notebook's population s.d.
                return False
    return True


def test_table2_reader_recovers_the_paper():
    assert recovers_table2(ev.clauses)
    assert not recovers_table2(lambda p: ev.clauses(p, tol_theta=0.5, tol_omega=0.1)), "swapped tolerances"


def test_gate_counts_only_the_decisive_cells():
    t1 = {a: {p: tuple(m for m, _ in tg) for p, tg in pr.items()} for a, pr in ev.TABLE1.items()}
    t2 = {a: {R: {c: m} for c, (m, _, R) in cl.items()} for a, cl in ev.TABLE2.items()}
    t2 = {a: {R: {c: m for c, (m, _, RR) in ev.TABLE2[a].items() if RR == R} for R in v} for a, v in t2.items()}
    rows, ok = ev.gate(t1, t2)
    assert ok and len(rows) == 18 + 6
    t1["b0s"]["ridge"] = (1.4, 2.5, -0.014)  # a reported (non-decisive) cell far out: the gate still passes
    assert ev.gate(t1, t2)[1]
    t1["a0q"]["knn25"] = (6.8, 0.419, 0.5)  # a decisive R2(omega) far out: the gate fails
    assert not ev.gate(t1, t2)[1]


def test_plan_command_matches_lehamis_runner():
    cmd = ev.plan_command("a0q", "/c/best.ckpt", 9, "/h", "/o")
    joined = " ".join(cmd)
    for part in ("--receding 9", "--cem-samples 300 --cem-iters 30 --cem-elites 30", "--n-eval 50",
                 "--planner-seeds 3", "--success-at target", "--dataset /h/pendulum_swingup.h5", "--goal-offset 30"):
        assert part in joined, part
    assert "--replan" in cmd and "--replan" not in ev.plan_command("a0q", "/c", 30, "/h", "/o")
