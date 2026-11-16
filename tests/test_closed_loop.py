"""Task 6 (closed loop and episode measures). Each check runs on the real code (must pass) and on a deliberately
broken version (must fail), so a check that lets everything through cannot hide here (rule 31)."""
import numpy as np
import pytest
import torch

from least_action_wm.metrics.episode import first_held, measure
from least_action_wm.planning.gd import plan_gd
from least_action_wm.run import closed_loop as cl


# ---------- start states ----------
def starts_ok(st):
    return st.shape == (20, 2) and np.all(st[0] == 0) and np.all(np.abs(st[1:, 0]) <= 0.3) \
        and np.all(np.abs(st[1:, 1]) <= 0.5) and np.all(st[1:] != 0) and np.array_equal(st, cl.start_states())


def test_start_states():
    assert starts_ok(cl.start_states())
    shifted = cl.start_states()
    shifted[0] = (0.1, 0.0)  # broken: the first start no longer at rest hanging down
    assert not starts_ok(shifted)
    assert not starts_ok(cl.start_states(seed=1))  # broken: another draw


# ---------- deadline horizon ----------
def deadline_ok(fn):
    hs = [fn("deadline", 42, t) for t in range(0, 150, 6)]
    return hs[0] == 42 and all(h % 3 == 0 and h >= 6 for h in hs) and hs[-1] == 6 \
        and all(a >= b for a, b in zip(hs, hs[1:])) and fn("fixed", 42, 120) == 42


def test_deadline_horizon_shrinks_to_six_frames():
    assert deadline_ok(cl.horizon_at)
    assert not deadline_ok(lambda s, H, t: max(H - t, 0) if s == "deadline" else H)  # broken: no floor, not x3


# ---------- batched episodes = episodes one by one ----------
def batch_matches_single(make_objective):
    """Same rows, two episodes at different states: batch costs must equal each episode's own costs."""
    torch.set_default_dtype(torch.float64)
    try:
        x = np.array([[0.0, 0.0], [0.2, -0.3]])
        u = torch.linspace(-3, 3, 2 * 2 * 4).reshape(4, 4)  # E = 2 episodes x S = 2 starts, N = 4 blocks
        batch = make_objective(x, 12, "fixed", 0.1, 2)(u)
        single = torch.cat([cl.objective(x[e:e + 1], 12, "fixed", 0.1, 2)(u[2 * e:2 * e + 2]) for e in range(2)])
        return torch.allclose(batch, single)
    finally:
        torch.set_default_dtype(torch.float32)


def test_batched_objective_keeps_episodes_apart():
    assert batch_matches_single(cl.objective)

    def start_major(states, H, shape, lam, n_starts):  # broken: rows laid out start-major (a, b, a, b)
        return cl.objective(np.tile(states, (n_starts, 1)), H, shape, lam, 1)
    assert not batch_matches_single(start_major)


def test_batched_planner_equals_one_by_one():
    """n_starts = 1 removes the random draws: batch planning must give each episode its own plan."""
    torch.set_default_dtype(torch.float64)
    try:
        x = np.array([[0.0, 0.0], [0.2, -0.3]])
        kw = dict(n_starts=1, iters=20)
        both, _, _ = plan_gd(cl.objective(x, 12, "fixed", 0.1, 1), 4, 4.0, n_episodes=2, **kw)
        each = [plan_gd(cl.objective(x[e:e + 1], 12, "fixed", 0.1, 1), 4, 4.0, n_episodes=1, **kw)[0][0]
                for e in range(2)]
        assert torch.allclose(both[0], each[0]) and torch.allclose(both[1], each[1])
        assert not torch.allclose(both[0], each[1]), "different states must give different plans"
    finally:
        torch.set_default_dtype(torch.float32)


# ---------- episode measures ----------
def box_run(n_inside, total=40):
    """Hangs down, then n_inside frames upright and still, then falls back."""
    st = np.zeros((total, 2))
    st[10:10 + n_inside, 0] = np.pi
    return st


def test_held_needs_ten_frames_in_a_row():
    assert first_held(box_run(10)) == 10 and first_held(box_run(9)) is None
    assert first_held(box_run(9), n=9) == 10  # broken threshold (9 frames) lets the short visit through


def modes(m):
    still = m(np.zeros((30, 2)), np.zeros(29))["mode"]
    near = np.zeros((30, 2))
    near[:, 0] = np.linspace(0, -(np.pi - 0.2), 30)  # approaches upright from the -pi side: needs the wrap
    approached = m(near, np.ones(29))["mode"]
    swing = np.zeros((30, 2))
    swing[:, 0] = np.linspace(0, 2.0, 30)
    return still, approached, m(swing, np.ones(29))["mode"], m(box_run(12, 30), np.ones(29))["mode"]


def test_failure_modes(monkeypatch):
    expected = ("still", "approached", "other", "success")
    assert modes(measure) == expected
    monkeypatch.setattr("least_action_wm.metrics.episode.wrap", lambda a: a)  # broken: angle not wrapped
    assert modes(measure) != expected


def effort_ok(m):
    st, u = box_run(12, 30), np.full(29, 2.0)
    out = m(st, u)
    return out["lifted"] and np.isclose(out["effort"], 10 * 4.0 * 0.1)  # only the 10 frames before the box


def test_effort_stops_at_the_lift():
    assert effort_ok(measure)
    assert not effort_ok(lambda s, u: {**measure(s, u), "effort": float(np.sum(u**2) * 0.1)})  # broken: whole episode


# ---------- end to end: the closed loop lifts and holds the true pendulum ----------
def held_from_rest(**kw):
    S, U = cl.run(42, shape="deadline", starts=np.zeros((1, 2)), **kw)
    return measure(S[0], U[0])["held"]


@pytest.mark.slow
def test_closed_loop_holds_from_rest_and_noise_breaks_it():
    assert held_from_rest()
    assert not held_from_rest(noise=1.0), "an oracle that sees the angle within 1 rad must not hold the top"
