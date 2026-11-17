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


# ---------- J0 analysis (17/11): the rollout outputs of the real checkpoints never left Modal ----------

def fake_results(root, text="smoke", files=("probe.pkl", "rollout_metrics.csv", "probe_metrics.csv", "summary.json")):
    for e in ev.EXP.values():
        (root / e).mkdir(parents=True, exist_ok=True)
        for f in files:
            (root / e / f).write_text(text)
    return root


def no_stale_probe(clean, tmp_path):
    res = fake_results(tmp_path / "results")
    clean(res)
    return not any((res / e / "probe.pkl").exists() for e in ev.EXP.values())


def test_fresh_results_leaves_no_cached_probe(tmp_path):
    assert no_stale_probe(ev.fresh_results, tmp_path / "ok")

    def summary_only(results):  # broken on purpose: clears the report but keeps the cached probes run_eval reuses
        for e in ev.EXP.values():
            (results / e / "summary.json").unlink()
    assert not no_stale_probe(summary_only, tmp_path / "broken")


def outputs_survive_a_crash(evaluate, tmp_path, monkeypatch):
    """The whole gate, LeHami's scripts faked: run_eval writes 'real' outputs over a stale smoke copy, then the
    planning step crashes. The real rollout outputs of both models must be next to the report, and nothing stale."""
    res, work = fake_results(tmp_path / "results"), tmp_path / "work"
    (work / "results" / "j0_a0q_s0").mkdir(parents=True)
    (work / "results" / "j0_a0q_s0" / "old_only.csv").write_text("smoke")  # an older copy must not be mixed in
    monkeypatch.setattr(ev, "RESULTS", res)

    def fake_run(cmd, home, log):
        if "run_eval.py" in cmd[1]:
            exp = cmd[cmd.index("--exp-name") + 1]
            assert not (res / exp / "probe.pkl").exists(), "a stale probe was left for run_eval to reuse"
            fake_results(res, text="real", files=("rollout_metrics.csv",))
        elif "fit_capacity_probes.py" in cmd[1]:
            (res / "j0_capacity_probes.csv").write_text("")
        elif "plan_pendulum_swingup.py" in cmd[1]:
            raise RuntimeError("container lost")
    monkeypatch.setattr(ev, "run", fake_run)
    with pytest.raises(RuntimeError):
        evaluate({"a0q": "a.ckpt", "b0s": "b.ckpt"}, tmp_path / "d.h5", work, "cpu")
    kept = [work / "results" / e for e in ev.EXP.values()]
    return all((k / "rollout_metrics.csv").exists() and (k / "rollout_metrics.csv").read_text() == "real"
               and not (k / "old_only.csv").exists() for k in kept)


def test_gate_brings_back_the_rollout_measures(tmp_path, monkeypatch):
    assert outputs_survive_a_crash(ev.evaluate, tmp_path / "ok", monkeypatch)
    # broken on purpose: the J0 behaviour, nothing but the capacity CSV is kept
    monkeypatch.setattr(ev, "keep_results", lambda work, arm, results=None: None)
    assert not outputs_survive_a_crash(ev.evaluate, tmp_path / "broken", monkeypatch)


def rollout_only(rollout, tmp_path, monkeypatch):
    """The rollout rerun of 17/11: it must call run_eval.py for both arms and nothing else, and bring the outputs back."""
    res, work, seen = fake_results(tmp_path / "results"), tmp_path / "work", []
    monkeypatch.setattr(ev, "RESULTS", res)

    def fake_run(cmd, home, log):
        seen.append(Path(cmd[1]).name)
        if "run_eval.py" in cmd[1]:
            fake_results(res, text="real", files=("rollout_metrics.csv",))
    monkeypatch.setattr(ev, "run", fake_run)
    kept = rollout({"a0q": "a.ckpt", "b0s": "b.ckpt"}, tmp_path / "d.h5", work, "cpu")
    back = all((work / "results" / e / "rollout_metrics.csv").read_text() == "real" for e in ev.EXP.values())
    return kept == ["a0q", "b0s"] and back and seen == ["run_eval.py", "run_eval.py"]


def test_rollout_reruns_only_run_eval(tmp_path, monkeypatch):
    assert rollout_only(ev.rollout, tmp_path / "ok", monkeypatch)

    def whole_eval(ckpts, dataset, work, device="cuda"):  # broken on purpose: reruns table 1 too (time and money)
        home, kept = ev.prepare_home(Path(work) / "home", dataset), []
        ev.fresh_results()
        for arm, ckpt in ckpts.items():
            for cmd in ev.eval_commands(arm, ckpt, device):
                ev.run(cmd, home, None)
            kept.append(arm) if ev.keep_results(work, arm) else None
        return kept
    assert not rollout_only(whole_eval, tmp_path / "broken", monkeypatch)
