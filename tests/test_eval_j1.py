"""J1's evaluation loop (run/eval_j1.py). Each check passes on the real code and fails on a realistic mutant kept here
(rule: every test proven both ways). Model checks use the local J0 points and skip when they are absent."""
from pathlib import Path

import numpy as np
import pytest
import torch

from least_action_wm.planning import frozen
from least_action_wm.run import closed_loop as cl
from least_action_wm.run import eval_j1 as ev

ROOT = Path(__file__).resolve().parents[1]
CKPT = {
    "a0q": ROOT / "runs/modal/checkpoints/lehami_sg_sep_sreg_q_ms_conv_pendulum_swingup_J0_a0q_s0/best.ckpt",
    "b0s": ROOT / "runs/modal/checkpoints/lewm_ms_conv_pendulum_swingup_J0_b0s_s0/best.ckpt",
    "b3f": ROOT / "runs/j0_devis/checkpoints/lewm_ms_conv_weak_pendulum_J1_b3f_s0/best.ckpt",
}


def model(arm):
    if not CKPT[arm].exists():
        pytest.skip(f"local point of {arm} absent")
    from least_action_wm.models.dynamics import LatentModel
    torch.manual_seed(0)
    return LatentModel.from_checkpoint(CKPT[arm], "cpu")


@pytest.mark.parametrize("planner", ["gd", "cem", "grasp"])
def test_oracle_world_reproduces_closed_loop_exactly(planner, monkeypatch):
    setting = dict(ev.PLANNERS[planner]["¼"])
    starts, H, n = cl.start_states()[:3], 21, 12

    def ref():
        kw = {k: v for k, v in setting.items() if k != "planner"}
        return cl.run(H, shape=frozen.SHAPE, lam=0.1, starts=starts, n_frames=n, planner=planner, **kw)

    def ok(fn):
        S, U = ref()
        S2, U2, log = fn()
        return np.array_equal(S, S2) and np.array_equal(U, U2) and len(log["plans"]) == 2

    assert ok(lambda: ev.run(ev.OracleWorld(), H, 0.1, setting, starts=starts, n_frames=n))

    def mutant():  # the horizon kept fixed instead of shrinking to the deadline
        monkeypatch.setattr(ev.frozen, "SHAPE", "fixed")
        try:
            return ev.run(ev.OracleWorld(), H, 0.1, setting, starts=starts, n_frames=n)
        finally:
            monkeypatch.setattr(ev.frozen, "SHAPE", "deadline")
    assert not ok(mutant)


@pytest.mark.parametrize("arm", ["b0s", "b3f"])
def test_per_row_past_rollout_matches_the_model_rollout(arm):
    m = model(arm)
    w = ev.ModelWorld(m)
    rng = np.random.default_rng(0)
    th = [list(np.pi - 0.3 + 0.05 * rng.standard_normal(m.n_frames)) for _ in range(2)]
    ctx = w.contexts(th)
    u = torch.as_tensor(rng.uniform(-4, 4, (2, 9)), dtype=torch.float32)
    past = rng.uniform(-4, 4, (2, m.n_past))

    def ref(i):  # LeHami's own rollout, one episode at a time with its own past
        return torch.stack(m.rollout(ctx[i:i + 1], u[i:i + 1], list(past[i])), 1)

    def ok(roll):
        with torch.no_grad():
            got = torch.stack(roll(ctx, u, past), 1)
            return got.shape[1] == 9 + m.lag and all(torch.allclose(got[i:i + 1], ref(i), atol=1e-5) for i in range(2))

    def shifted(c, uf, p):  # mutant: the action window starts one slot late (the old LeHami bug)
        ua = torch.cat([torch.as_tensor(p, dtype=torch.float32), uf, torch.zeros(len(uf), 1)], 1).unsqueeze(-1)
        traj, z = [], c
        for t in range(uf.shape[1] + m.lag):
            nxt = m.model.predict(z, m.model.action_encoder(ua[:, t + 1:t + 1 + m.h]))[:, -1]
            z = torch.cat([z[:, 1:], nxt[:, None]], 1)
            traj.append(nxt)
        return traj
    assert ok(w.rollout)
    assert not ok(shifted)


def test_conditions_are_the_protocols_480_plus_120():
    models = [(a, s) for a in ("a0q", "b0s", "b3f") for s in range(5)]

    def ok(fn):
        cs = [c for a, s in models for c in fn(a, s)]
        main = [c for c in cs if c.level == "1"]
        names = {(c.arm, c.seed, c.name) for c in cs}
        return (len(main) == 480 and len(cs) - len(main) == 120 and len(names) == len(cs)
                and {c.lam for c in main} == {0.0, 0.1} and {c.planner for c in main} == {"gd", "cem", "cem_lehami", "grasp"})
    assert ok(ev.conditions)
    assert not ok(lambda a, s: [c for c in ev.conditions(a, s) if c.lam != 0.0 or c.level != "1"])  # λ = 0 forgotten


def test_split_models_balances_cards_and_covers_every_model():
    hours = {"a0q": 0.2, "b0s": 0.9, "b3f": 1.0}
    models = [f"{a}:{s}" for a in ("a0q", "b0s", "b3f") for s in range(5)]

    def ok(fn):
        cards = fn(models, 4, hours)
        flat = sorted(m for c in cards for m in c)
        loads = [sum(hours[m.split(":")[0]] for m in c) for c in cards]
        return flat == sorted(models) and max(loads) <= 1.15 * sum(loads) / 4
    assert ok(ev.split_models)
    assert not ok(lambda ms, n, h: [ms[i::n] for i in range(n)])  # round robin in list order


def test_model_world_closed_loop_runs_and_saves(tmp_path):
    m = model("b0s")
    m.sigma, m.sigma_min = torch.ones(2 * m.d), 0.1
    w = ev.ModelWorld(m)
    c = ev.Condition("b0s", 0, "gd", "¼", 9, 0.1)
    S, U, log = ev.run(w, c.H, c.lam, c.setting(), starts=cl.start_states()[:2], n_frames=12)
    assert S.shape == (2, 13, 2) and U.shape == (2, 12) and np.abs(U).max() <= cl.U_MAX + 1e-6
    assert len(log["plans"]) == 2 and all(s > 0 for s in log["steps"])
    rec = ev.save(tmp_path, c, S, U, [log], 2, 1.0)
    assert ev.done(tmp_path, c) and rec["episodes"] == 2
    assert not ev.done(tmp_path, ev.Condition("b0s", 0, "gd", "¼", 21, 0.1))
    z = np.load(tmp_path / "b0s_s0" / f"{c.name}.npz")
    assert z["plans"].shape == (2, 2, 3) and np.array_equal(z["U"], U)


def test_run_eval_stops_on_stop_all_and_keeps_the_log(tmp_path, monkeypatch):
    import sys
    import time

    from least_action_wm.run import vast_job as vj
    from least_action_wm.run.pod_job import Job
    (tmp_path / "logs").mkdir()
    job = Job(runs=[], hours=1.0, eval={"models": "a0q:0"})
    monkeypatch.setattr(vj, "eval_command", lambda j, h: [sys.executable, "-c",
                        "import time; print('[eval_j1] started', flush=True); time.sleep(30)"])

    def ok(fn):
        (tmp_path / "STOP_ALL").write_text("budget")
        t0, verdicts = time.time(), {}
        res = fn(job, tmp_path, time.time(), verdicts, poll=0.2)
        (tmp_path / "STOP_ALL").unlink()
        return time.time() - t0 < 10 and verdicts.get("_eval") == "STOP_ALL" and res.startswith("returncode")

    def deaf(j, home, started, verdicts, poll=0.2):  # mutant: never looks at STOP_ALL
        (home / "STOP_ALL").rename(home / "ignored")
        try:
            return vj.run_eval(j, home, started, verdicts, poll)
        finally:
            (home / "ignored").rename(home / "STOP_ALL")
    assert ok(vj.run_eval)
    monkeypatch.setattr(vj, "eval_command", lambda j, h: [sys.executable, "-c", "print('[eval_j1] done')"])
    assert vj.run_eval(job, tmp_path, time.time(), {}, poll=0.2) == "returncode 0"
    assert "[eval_j1] done" in (tmp_path / "logs" / "eval.log").read_text()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(vj, "eval_command", lambda j, h: [sys.executable, "-c", "import time; time.sleep(12)"])
        assert not ok(deaf)


def test_eval_command_reads_the_dataset_where_the_boot_script_puts_it(tmp_path):
    from least_action_wm.run import vast_job as vj
    from least_action_wm.run.pod_job import Job
    boot = (Path(vj.__file__).resolve().parents[3] / "scripts" / "vast_boot.sh").read_text()
    job = Job(runs=[], eval={"models": "a0q:0", "only": "gd_b1_H9_lam0"})

    def ok(cmd):
        data = Path(cmd(job, tmp_path)[cmd(job, tmp_path).index("--data") + 1])
        return data == tmp_path / "datasets" / "weak_pendulum.h5" and "/workspace/home/datasets/" in boot

    def at_root(j, home):  # mutant: the bundle's root, where the boot script no longer leaves the file (18/11 trial)
        c = vj.eval_command(j, home)
        c[c.index("--data") + 1] = str(vj.ROOT / "weak_pendulum.h5")
        return c
    assert ok(vj.eval_command)
    assert not ok(at_root)


def test_out_of_memory_covers_cublas_and_chunks_are_fixed_per_condition():
    def ok(oom, chunk):
        cub = RuntimeError("CUDA error: CUBLAS_STATUS_ALLOC_FAILED when calling `cublasCreate(handle)`")
        same = {chunk(ev.Condition(a, 0, "gd", "4", 81, 0.1)) for a in ("a0q", "b0s", "b3f")}
        return (oom(cub) and not oom(RuntimeError("shape mismatch")) and same == {5}
                and chunk(ev.Condition("b3f", 0, "cem_lehami", "1", 81, 0.1)) == 20)
    assert ok(ev.out_of_memory, ev.chunk_for)
    assert not ok(lambda e: isinstance(e, torch.OutOfMemoryError), ev.chunk_for)  # mutant: the 18/11 crash again


# ---- J1-bis: sigma features drawn at each training episode's own length and mass ----
class CellModel:
    """Encodes a frame sequence as (angle, L * m): the features show which pendulum was drawn."""
    n_frames, window = 2, 1

    def encode(self, thetas, L=1.0, m=1.0):
        th = torch.as_tensor(np.asarray(thetas), dtype=torch.float64)
        return torch.stack([th, torch.full_like(th, L * m)], 1)

    def states_at(self, lat, j):
        return lat[torch.as_tensor(j)]

    def features(self, x):
        return x


def drawn_cells(train_features_fn, data, split):
    return set(np.round(train_features_fn(data, split, n_ep=6, per_ep=2)(CellModel())[:, 1].numpy(), 4))


def test_sigma_features_use_each_episodes_pendulum(tmp_path):
    import inspect
    import json as js

    from least_action_wm.data.make_dataset import generate
    from least_action_wm.run import eval_j1 as ev

    data, split = tmp_path / "v.h5", tmp_path / "split.json"
    generate(data, lengths=(0.7, 1.4), masses=(0.5, 2.0), n_per_cell=2, u_max_rel=12 / 9.81)
    split.write_text(js.dumps({"train_episode_indices": list(range(8))}))
    every = {round(L * m, 4) for L in (0.7, 1.4) for m in (0.5, 2.0)}
    assert drawn_cells(ev.train_features, data, split) <= every and len(drawn_cells(ev.train_features, data, split)) > 1
    # negative: the J1 version, which draws every episode at L = m = 1, must be caught
    src = inspect.getsource(ev.train_features).replace("m.encode(s[:, 0], float(L[e]), float(mass[e]))", "m.encode(s[:, 0])")
    ns = dict(vars(ev))
    exec(src, ns)
    assert drawn_cells(ns["train_features"], data, split) == {1.0}


def test_j1bis_eval_reads_its_own_set_split_and_scale(tmp_path):
    """V/VK and their twin: sigma from the varied set and its split, drawn at L_max = 1.4, on the card and on the way
    there (fleet -> launcher -> job). A launcher that drops any of the three would evaluate them as J1 models."""
    import argparse
    import importlib.util

    from least_action_wm.run import vast_job as vj
    from least_action_wm.run.pod_job import Job
    root = Path(vj.__file__).resolve().parents[3]
    boot = (root / "scripts" / "vast_boot.sh").read_text()
    split = "split_weak_pendulum_varie_episode_srnn_K80_val.15_seed42.json"
    job = Job(runs=[], eval={"models": "a0q:0", "data": "weak_pendulum_varie.h5", "split": split, "l_max": 1.4})
    spec = importlib.util.spec_from_file_location("vast_fleet", root / "scripts" / "vast_fleet.py")
    fl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fl)
    a = argparse.Namespace(gpu="RTX 5090", ckpts=str(tmp_path), levels_lam="0.1", hours=2.0, budget=1.0, cards=1,
                           max_cost_card=None, only="", data="weak_pendulum_varie.h5", split=split, l_max=1.4)

    def ok(job_cmd, fleet_cmd):
        c, f = job_cmd(job, tmp_path), fleet_cmd(a, "x", ["a0q:0"])
        arg = lambda cmd, k: cmd[cmd.index(k) + 1]  # noqa: E731
        return (arg(c, "--data") == str(tmp_path / "datasets" / "weak_pendulum_varie.h5")
                and arg(c, "--split") == str(root / "configs" / split) and float(arg(c, "--l-max")) == 1.4
                and (root / "configs" / split).is_file() and "weak_pendulum*.h5" in boot
                and arg(f, "--eval-data") == "weak_pendulum_varie.h5" and arg(f, "--eval-split") == split
                and float(arg(f, "--eval-l-max")) == 1.4)

    def j1_job(j, home):  # mutant: the J1 command, blind to the job's data, split and scale
        c = vj.eval_command(Job(runs=[], eval={"models": "a0q:0"}), home)
        return c

    def drops_scale(a, fleet_id, models, skip=()):  # mutant: the fleet forgets --eval-l-max
        c = fl.eval_command(a, fleet_id, models, skip)
        i = c.index("--eval-l-max")
        return c[:i] + c[i + 2:] + ["--eval-l-max", "1.0"]
    assert ok(vj.eval_command, fl.eval_command)
    assert not ok(j1_job, fl.eval_command)
    assert not ok(vj.eval_command, drops_scale)
