"""Planner settings frozen on the oracle before any learned model (JOURNAL.md: tasks 6, 8 and 9, rules 1 to 8).

J1 and later take them from here, never from function defaults: the defaults of `run.closed_loop.run` and
`planning.gd.plan_gd` are the provisional values of task 5 (shape "fixed", step 0.4), which fail on the swing-up.
Budget levels: per decision, 1 200 then 360 rollouts of H frames at level 1 (a backprop step counts two), x 1/4, x 4.
"""
SHAPE = "deadline"  # rule 2
LAMBDAS = (0.0, 0.1)  # effort weights of J1; every setting below was tuned at 0.1
LEVELS = {"¼": 0.25, "1": 1.0, "4": 4.0}


def _gd(starts, iters):
    return dict(planner="gd", n_starts=starts, iters=iters, lr=0.2, optimizer="adam")


def _cem(samples):
    return dict(planner="cem", samples=samples, elites=samples // 10, iters=(10, 3))


def _grasp(starts, interval, sync, iters=(10, 3)):
    return dict(planner="grasp", n_starts=starts, iters=iters,
                grasp=dict(interval=interval, sync_steps=sync, lr_a=0.02, sync_lr=0.2))


GD = {"¼": _gd(5, (20, 6)), "1": _gd(8, (50, 15)), "4": _gd(40, (40, 12))}  # rules 1, 5, 6
CEM = {"¼": _cem(30), "1": _cem(120), "4": _cem(480)}  # rules 4, 5
# rules 7, 8, redone on 16/11 once the effort counts N times in the relaxed loss (budget 1 changed, ¼ and 4 did not)
GRASP = {"¼": _grasp(1, 8, 2), "1": _grasp(2, 4, 1, (40, 12)), "4": _grasp(4, 32, 8)}
CEM_LEHAMI = dict(planner="cem", samples=300, elites=30, iters=(30, 30))  # reference, J1 only


def rollouts(setting):
    """Rollouts of H frames per decision (first, next) that a setting costs, final evaluation left out."""
    it = setting["iters"]
    if setting["planner"] == "gd":
        return tuple(3 * setting["n_starts"] * i for i in it)
    if setting["planner"] == "cem":
        return tuple(setting["samples"] * i for i in it)
    g = setting["grasp"]
    return tuple(3 * setting["n_starts"] * i * (g["interval"] + g["sync_steps"]) for i in it)
