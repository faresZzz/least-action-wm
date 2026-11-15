"""Minimum-effort swing-up of the weak pendulum on the exact simulator (CasADi + IPOPT).

Reference for the "gap to the optimum" measure of the protocol: same start, same bounds, torques held in
blocks of 3 frames, same friction, same arrival time and the same arrival box as success
(|theta - pi| < 0.1 rad, |omega| < 0.5 rad/s, LeHami's thresholds).

Discrete problem, one frame = dt seconds = `_substeps(dt)` RK4 substeps of `envs.pendulum` (identical physics):
    minimise  sum_t u_t^2 dt   over the N frames before arrival
    s.t.      u_t = U[t // hold],  |U_b| <= u_max,  x_0 given,  x_N in the arrival box.
Multiple shooting. IPOPT only returns a local optimum, so we keep the best of several starts.
Origin: PhD_World_Models_JEPA/sld/lot_x/optimum_pendule.py (exact arrival, one torque per frame) and
sld/theorie/relecture_optimum.py (box, several starts).
"""
from __future__ import annotations

from dataclasses import dataclass

import casadi as ca
import numpy as np

from least_action_wm.envs.pendulum import G, SUBSTEP, _substeps, simulate

BOX_THETA = 0.1  # rad around pi
BOX_OMEGA = 0.5  # rad/s
# IPOPT starts: (half-waves of the initial torque square wave, sign). Chosen in JOURNAL.md (task 4).
STARTS = ((1, 1.0), (2, 1.0), (3, 1.0), (4, -1.0), (6, 1.0))


@dataclass
class Optimum:
    effort: float          # sum over the N frames of u_t^2 dt, in N^2 m^2 s
    torques: np.ndarray    # (N,) torque applied on each frame
    states: np.ndarray     # (N + 1, 2) theta, omega from the solver
    n_converged: int       # how many of the starts converged


def frame_map(L: float, m: float, gamma: float, dt: float) -> ca.Function:
    """One frame of `envs.pendulum.simulate` as a CasADi function (x, u) -> x'."""
    x, u = ca.MX.sym("x", 2), ca.MX.sym("u")

    def f(s):
        return ca.vertcat(s[1], -(G / L) * ca.sin(s[0]) + u / (m * L * L) - gamma * s[1])

    s, h = x, SUBSTEP
    for _ in range(_substeps(dt)):
        k1 = f(s); k2 = f(s + h / 2 * k1); k3 = f(s + h / 2 * k2); k4 = f(s + h * k3)
        s = s + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return ca.Function("F", [x, u], [s])


def solve(n_frames, half_waves=4, sign=1.0, *, theta0=0.0, omega0=0.0, u_max=4.0, gamma=0.0,
          L=1.0, m=1.0, dt=0.1, hold=3):
    """One IPOPT run from one start. Returns an Optimum (n_converged = 1) or None if IPOPT fails."""
    F, opti = frame_map(L, m, gamma, dt), ca.Opti()
    n_blocks = -(-n_frames // hold)
    X, U = opti.variable(2, n_frames + 1), opti.variable(n_blocks)
    u_frame = [U[t // hold] for t in range(n_frames)]
    opti.minimize(ca.sumsqr(ca.vertcat(*u_frame)) * dt)
    opti.subject_to(X[:, 0] == [theta0, omega0])
    for t in range(n_frames):
        opti.subject_to(X[:, t + 1] == F(X[:, t], u_frame[t]))
    opti.subject_to(opti.bounded(-u_max, U, u_max))
    opti.subject_to(opti.bounded(np.pi - BOX_THETA, X[0, n_frames], np.pi + BOX_THETA))
    opti.subject_to(opti.bounded(-BOX_OMEGA, X[1, n_frames], BOX_OMEGA))
    # Initial guess: a square wave of torques AND the states it really produces. A straight line from theta0
    # to pi (the earlier scripts) breaks the dynamics and leaves IPOPT in poor local optima (JOURNAL.md, task 4).
    u0 = sign * u_max * np.sign(np.sin(np.linspace(0, half_waves * np.pi, n_blocks) + 1e-9))
    x0 = simulate(theta0, omega0, L, m, dt, n_frames + 1, np.append(np.repeat(u0, hold)[:n_frames], 0.0), gamma)
    opti.set_initial(U, u0)
    opti.set_initial(X, x0.T.astype(float))
    opti.solver("ipopt", {"print_time": False}, {"print_level": 0, "max_iter": 3000, "sb": "yes"})
    try:
        sol = opti.solve()
    except RuntimeError:
        return None
    u = np.repeat(np.atleast_1d(sol.value(U)), hold)[:n_frames]
    return Optimum(float(np.sum(u**2) * dt), u, np.asarray(sol.value(X)), 1)


def optimum(n_frames, starts=STARTS, **kw):
    """Best of the IPOPT starts, or None if none converged (treated as infeasible)."""
    found = [r for hw, sg in starts if (r := solve(n_frames, hw, sg, **kw)) is not None]
    if not found:
        return None
    best = min(found, key=lambda r: r.effort)
    best.n_converged = len(found)
    return best


def replay(opt: Optimum, *, theta0=0.0, omega0=0.0, gamma=0.0, L=1.0, m=1.0, dt=0.1):
    """Final state when the optimal torques are played on the NumPy simulator (float64 internally)."""
    n = len(opt.torques)
    st = simulate(theta0, omega0, L, m, dt, n + 1, np.append(opt.torques, 0.0), gamma)
    return st[-1]


if __name__ == "__main__":
    print("N frames | effort | converged starts | max |u| | replayed final (theta, omega)")
    for n in (29, 30, 33, 42, 51, 81):
        r = optimum(n)
        if r is None:
            print(f"{n} | no solution")
            continue
        th, om = replay(r)
        print(f"{n} | {r.effort:.3f} | {r.n_converged} | {np.abs(r.torques).max():.2f} | {th:.4f}, {om:.4f}")
