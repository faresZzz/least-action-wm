"""Frozen planner settings (JOURNAL rules 1 to 8): every planner costs exactly its budget level (rule 31: the check
also runs on a broken setting, which must fail)."""
from least_action_wm.planning import frozen as fz


def fair(table):
    return all(fz.rollouts(table[k]) == (1200 * f, 360 * f) for k, f in fz.LEVELS.items())


def test_every_frozen_planner_costs_its_budget():
    assert fair(fz.GD) and fair(fz.CEM) and fair(fz.GRASP)
    assert not fair(dict(fz.GD, **{"1": fz._gd(8, (100, 30))})), "the provisional (100, 30) costs twice the budget"


def test_frozen_values_are_the_journal_ones():
    assert fz.SHAPE == "deadline" and fz.GD["1"]["lr"] == 0.2 and fz.CEM["1"]["elites"] == 12
    assert fz.GRASP["1"]["grasp"] == dict(interval=4, sync_steps=1, lr_a=0.02, sync_lr=0.2)  # after the effort fix
    assert fz.GRASP["1"]["n_starts"] == 2 and fz.GRASP["1"]["iters"] == (40, 12)
