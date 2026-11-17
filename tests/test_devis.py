"""The quote's accounting, both ways (rule 31): with unit-cost primitives it must give back the frozen rollout counts."""
import math

import pytest

from least_action_wm.planning.frozen import CEM, CEM_LEHAMI, GD, GRASP, rollouts
from least_action_wm.run.devis import E, Interp, decision_seconds, episode_horizons

SETTINGS = [*GD.values(), *CEM.values(), *GRASP.values(), CEM_LEHAMI]


def unit_roll(rows, h, grad):
    return rows * h * (3 if grad else 1)  # a backprop step counts two (planning/budget.py)


def unit_block(rows):
    return rows * 3 * 3  # 3 frames, forward and backward


def check_counts(decision_fn):
    for s in SETTINGS:
        for h in (6, 9, 42, 81):
            for k, first in enumerate((True, False)):
                got = decision_fn(s, h, first, unit_roll, unit_block) / (E * h)
                assert got == pytest.approx(rollouts(s)[k]), (s, h, first)


def test_decision_seconds_match_the_frozen_budget():
    check_counts(decision_seconds)

    def broken(s, h, first, roll, block):  # forgot that a GRASP block step runs all N blocks in one batch
        if s["planner"] != "grasp":
            return decision_seconds(s, h, first, roll, block)
        g, it = s["grasp"], s["iters"][0 if first else 1]
        return it * (g["interval"] * block(E * s["n_starts"]) + g["sync_steps"] * roll(E * s["n_starts"], h, True))
    with pytest.raises(AssertionError):
        check_counts(broken)


def test_episode_horizons_shrink_to_the_deadline():
    hs = episode_horizons(42)
    assert len(hs) == 25 and hs[:3] == [42, 36, 30] and hs[-1] == 6
    assert episode_horizons(81)[0] == 81 and min(episode_horizons(9)) == 6


def power_table(p=0.6):
    return {(r, h): 1e-4 * h * r ** p for r in (40, 160, 800, 2400, 9600) for h in (6, 42, 81)}


def test_interp_is_log_log_in_rows():
    f = Interp(power_table())
    assert f(500, 30) == pytest.approx(1e-4 * 30 * 500 ** 0.6, rel=1e-6)
    assert f(20, 30) == pytest.approx(f(40, 30))  # latency floor below the grid

    def broken(rows, h):  # linear in rows between grid points
        lo, hi = 160, 800
        a, b = f(lo, h), f(hi, h)
        return a + (b - a) * (rows - lo) / (hi - lo)
    with pytest.raises(AssertionError):
        assert broken(500, 30) == pytest.approx(1e-4 * 30 * 500 ** 0.6, rel=0.01)
    assert math.isfinite(f(20000, 81))


# ---- a cell that does not fit in GPU memory must not lose the rest of the grid (17/11) ----
class FakeModel:
    device, n_frames = "cpu", 1

    def context(self, thetas):
        return None

    def features(self, ctx):
        import torch
        return torch.zeros(1, 4)


def oom_grid(monkeypatch, guard=True):
    import torch

    from least_action_wm.run import devis

    def roll(m, ctx, goal, rows, h, grad, reps):
        if (rows, h, grad) == (800, 81, True):
            raise torch.OutOfMemoryError("CUDA out of memory")
        return 1.0
    monkeypatch.setattr(devis, "time_roll", roll)
    monkeypatch.setattr(devis, "time_block", lambda m, ctx, rows, reps: 1.0)
    if not guard:  # broken: the first version, without the guard
        monkeypatch.setattr(devis, "time_model", lambda m, reps=3: {h: roll(m, None, None, 800, h, True, reps)
                                                                  for h in (6, 81)})
    return devis.time_model(FakeModel())


def test_time_model_survives_an_out_of_memory_cell(monkeypatch):
    t = oom_grid(monkeypatch)
    assert t["oom"] == ["(800, 81)"] and (800, 42) in t["grad"] and (9600, 81) in t["nograd"] and t["block"]
    import torch
    with pytest.raises(torch.OutOfMemoryError):
        oom_grid(monkeypatch, guard=False)
