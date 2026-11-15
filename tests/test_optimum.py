"""Each check runs twice: on the real code (must pass) and on a deliberately broken input (must fail),
so a check that lets everything through cannot hide here (rule 31)."""
import numpy as np
import pytest

from least_action_wm.envs.pendulum import simulate
from least_action_wm.optimum import casadi_pendulum as cp

REF_42 = 23.885  # frozen in JOURNAL.md (task 4): 1 kg, 1 m, 4 N.m, no friction, blocks of 3, arrival box


def frame_gap(F, gamma=0.0):
    """Max gap between the CasADi frame map and the NumPy simulator over 40 frames of random torques."""
    u = np.random.default_rng(0).uniform(-4, 4, 40)
    ref = simulate(0.3, -0.5, 1.0, 1.0, 0.1, 41, np.append(u, 0.0), gamma)
    x, gap = np.array([0.3, -0.5]), 0.0
    for t in range(40):
        x = np.asarray(F(x, u[t])).ravel()
        gap = max(gap, np.abs(x - ref[t + 1]).max())
    return gap


def certified(opt, n, u_max=4.0, hold=3, dt=0.1):
    """The plan is admissible and really arrives: bounds, blocks, effort, replay on the simulator lands in the box."""
    u = opt.torques
    if len(u) != n or np.abs(u).max() > u_max + 1e-6:
        return False
    if any(np.ptp(u[i:i + hold]) > 1e-9 for i in range(0, n, hold)):
        return False
    if abs(opt.effort - np.sum(u**2) * dt) > 1e-6:
        return False
    th, om = cp.replay(opt)
    return abs(th - np.pi) < cp.BOX_THETA + 1e-4 and abs(om) < cp.BOX_OMEGA + 1e-4  # optimum sits on the box edge


@pytest.mark.parametrize("gamma", [0.0, 0.3])
def test_frame_map_is_the_simulator(gamma):
    assert frame_gap(cp.frame_map(1.0, 1.0, gamma, 0.1), gamma) < 1e-5
    assert frame_gap(cp.frame_map(1.0, 1.0, gamma + 0.1, 0.1), gamma) > 1e-3, "a wrong friction must be caught"


def test_no_swing_up_below_30_frames():
    assert cp.optimum(29) is None
    assert cp.optimum(29, u_max=6.0) is not None, "the same call must see a solution when one exists"


def test_reference_optimum_at_42_frames():
    opt = cp.optimum(42)
    assert opt is not None and certified(opt, 42)
    assert opt.effort == pytest.approx(REF_42, abs=1e-2)
    # negatives: each broken plan must be rejected by the same check
    bad = [cp.Optimum(opt.effort, 0.97 * opt.torques, opt.states, 1),             # misses the box
           cp.Optimum(opt.effort, np.clip(opt.torques * 1.2, -5, 5), opt.states, 1),  # breaks the bound
           cp.Optimum(opt.effort, opt.torques + 1e-6 * (np.arange(42) % 3), opt.states, 1)]  # not in blocks, still lands
    assert not any(certified(b, 42) for b in bad)


def test_best_of_starts_beats_a_poor_local_optimum():
    lone = cp.optimum(42, starts=((4, 1.0),))  # a start that converges to a worse local optimum
    assert lone is not None and certified(lone, 42)
    assert lone.effort > REF_42 + 1.0, "the reference check must catch a local optimum"
