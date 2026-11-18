"""Planner timings with k processes per card (18/11). Each check runs on the real function and on a realistic
mutant, which it must reject (rule: every test proven both ways)."""
import json
import tarfile

import pytest

from least_action_wm.run import devis_k as d
from least_action_wm.run.pod_job import Job, pack


def grid(scale=1.0, drop=None):
    g = {"times": {"b3f": {"grad": {"(40, 6)": 1.0 * scale, "(800, 81)": 9.0 * scale},
                           "nograd": {"(9600, 81)": 20.0 * scale}, "block": {"40": 0.5 * scale}, "oom": []}}}
    if drop:
        del g["times"]["b3f"]["grad"][drop]
    return g


def mutant_no_k(alone, among):  # forgets that k processes work at once: reports a slowdown as a loss
    k = len(among)
    common = set(d.cells(alone)).intersection(*(set(d.cells(g)) for g in among))
    return sum(d.cells(alone)[c] for c in common) / (sum(sum(d.cells(g)[c] for c in common) for g in among) / k)


def mutant_all_cells(alone, among):  # compares the full grids, even a cell one process lost (out of memory)
    k = len(among)
    return k * sum(d.cells(alone).values()) / (sum(sum(d.cells(g).values()) for g in among) / k)


def test_factor_counts_the_k_processes_and_only_common_cells():
    def ok(fn):
        same = abs(fn(grid(), [grid()]) - 1.0) < 1e-9
        twice_slower_by_4 = abs(fn(grid(), [grid(2.0)] * 4) - 2.0) < 1e-9  # 4 at once, each 2x slower: 2x the work
        lost_cell = grid(2.0, drop="(800, 81)")
        common_only = abs(fn(grid(), [grid(2.0), lost_cell]) - 1.0) < 1e-9
        return same and twice_slower_by_4 and common_only
    assert ok(d.factor)
    assert not ok(mutant_no_k)
    assert not ok(mutant_all_cells)
    assert d.factor({"times": {}}, [grid()]) is None


def test_bundle_files_name_the_three_points_or_refuse(tmp_path):
    for arm, sub in d.LOCAL.items():
        (tmp_path / sub).mkdir(parents=True)
        (tmp_path / sub / "best.ckpt").write_bytes(b"x")
        (tmp_path / sub / "config.yaml").write_text("a: 1")
    got = d.bundle_files(tmp_path)
    assert sorted(got) == sorted(f"devis_ckpts/{a}/{n}" for a in d.ARMS for n in ("best.ckpt", "config.yaml"))
    (tmp_path / d.LOCAL["b3f"] / "config.yaml").unlink()
    with pytest.raises(FileNotFoundError):  # a missing point stops the launcher before any rental
        d.bundle_files(tmp_path)


def test_job_carries_devis_and_pack_brings_its_results_back(tmp_path):
    job = Job(**{"stage": "J1", "runs": [], "k": 1, "hours": 0.5, "extra": [], "devis": {"ks": [1, 4], "reps": 2}})
    assert job.devis == {"ks": [1, 4], "reps": 2} and job.to_runs() == []
    (tmp_path / "devis").mkdir()
    (tmp_path / "devis" / "devis_k1_0.json").write_text(json.dumps(grid()))
    (tmp_path / "devis_k.json").write_text("[]")
    results = {}
    arc = pack(tmp_path, tmp_path / "r.tar.gz", {}, results)
    names = tarfile.open(arc).getnames()
    assert "devis_k.json" in names and "devis/devis_k1_0.json" in names and results["devis_k.json"] == "included"


def fp(cost, grad=None):
    import numpy as np
    return {"cost": cost, "grad_norm": grad or [1.0] * len(cost), "order": [int(i) for i in np.argsort(cost)]}


def test_compare_flags_a_changed_choice_and_measures_relative_gaps():
    base = fp([5e6, 1e6, 3e6, 2e6, 4e6])
    noisy = fp([5e6 + 1, 1e6 + 1, 3e6, 2e6, 4e6])           # tiny relative noise, same choices
    swapped_elite = fp([5e6, 1e6, 3e6, 4.5e6, 4e6])          # same best, but the 2nd elite changed

    def mutant_abs(a, b, top=2):  # absolute gaps: noise of 1 on costs of 1e6 would look like a real gap
        r = d.compare(a, b, top)
        r["cost_rel"] = max(abs(p - q) for p, q in zip(a["cost"], b["cost"]))
        return r

    def mutant_best_only(a, b, top=2):  # elites judged by the best alone
        r = d.compare(a, b, top)
        r["same_elites"] = r["same_best"]
        return r

    def ok(fn):
        n, s = fn(base, noisy, 2), fn(base, swapped_elite, 2)
        return (n["cost_rel"] < 1e-5 and n["same_best"] and n["same_elites"]
                and s["same_best"] and not s["same_elites"])
    assert ok(d.compare)
    assert not ok(mutant_abs)
    assert not ok(mutant_best_only)
