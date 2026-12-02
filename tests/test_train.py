"""Training launcher of J0/J1 (task 10). Each check runs on the real code (must pass) and on a deliberately broken
version (must fail), so a check that lets everything through cannot hide here (rule 31)."""
import importlib.util
import json
import os
from pathlib import Path

import pytest
import torch

from least_action_wm.run import train as tr
from least_action_wm.run.train import DATA, RUNS, Run

ROOT = Path(__file__).resolve().parents[1]


# ---------- the runs of the protocol ----------
def plan_ok(runs):
    """J0: a0q and b0s, seed 0; J1: a0q, b0s, b3f x seeds 0-4; every run writes its own checkpoint dir."""
    keys = {s: sorted((r.arm, r.seed) for r in rs) for s, rs in runs.items()}
    dirs = [r.ckpt_dir_name for rs in runs.values() for r in rs]
    return (keys["J0"] == [("a0q", 0), ("b0s", 0)]
            and keys["J1"] == sorted((a, s) for a in ("a0q", "b0s", "b3f") for s in range(5))
            and len(set(dirs)) == len(dirs))


def test_runs_follow_the_protocol():
    assert plan_ok(RUNS)
    broken = dict(RUNS, J1=RUNS["J1"][:-1] + [Run("J1", "b3f", 3)])  # seed 4 of b3f replaced by a second seed 3
    assert not plan_ok(broken)


def manifest_fits(stage, data_and_manifest):
    data, manifest = data_and_manifest[stage]
    m = json.loads(Path(manifest).read_text())
    return (Path(manifest).exists() and Path(m["dataset_path"]).name == f"{data}.h5" and m["n_total_episodes"] == 900
            and (m["n_train_episodes"], m["n_val_episodes"], m["n_test_episodes"]) == (630, 135, 135)
            and m["split_method"] == "episode_srnn")


def test_each_stage_trains_on_its_own_split():
    assert manifest_fits("J0", DATA) and manifest_fits("J1", DATA)
    swapped = dict(DATA, J1=(DATA["J1"][0], DATA["J0"][1]))  # weak pendulum with LeHami's split file
    assert not manifest_fits("J1", swapped)
    # J1-bis: the varied data has its own split; J1's split under the varied data must be told apart, both ways
    assert manifest_fits("J1b", DATA)
    assert not manifest_fits("J1b", dict(DATA, J1b=(DATA["J1b"][0], DATA["J1"][1])))
    assert not manifest_fits("J1", dict(DATA, J1=(DATA["J1"][0], DATA["J1b"][1])))


# ---------- J1-bis (JOURNAL 23/11): arms V, K, VK x seeds 0-2 ----------
def j1bis_ok(lot):
    """V = a0q on the varied data; K = a0q with quadratic K on J1's data; VK = both; B = LeWM b0s on the varied data
    (twin of V and VK). 3 seeds each, 12 own dirs."""
    quad = "+model.ham_flow.even_kinetic=quadratic"
    want = {"V": ("weak_pendulum_varie", False), "K": ("weak_pendulum", True), "VK": ("weak_pendulum_varie", True),
            "B": ("weak_pendulum_varie", False)}
    model = {"V": "a0q", "K": "a0q", "VK": "a0q", "B": "b0s"}
    runs = [r for rs in lot.values() for r in rs]
    for arm, rs in lot.items():
        data, kinetic = want[arm]
        for r in rs:
            cmd = tr.command(r)
            if f"data.name={data}" not in cmd or (quad in cmd) != kinetic or "+experiment=" + tr.ARMS[model[arm]][0] not in cmd:
                return False
    return (set(lot) == set(want) and all(sorted(r.seed for r in rs) == [0, 1, 2] for rs in lot.values())
            and len({r.ckpt_dir_name for r in runs}) == 12)


def test_j1bis_arms():
    assert j1bis_ok(tr.J1BIS)
    assert not j1bis_ok(dict(tr.J1BIS, K=[Run("J1b", "a0qK", s) for s in range(3)])), "K on the varied data"
    assert not j1bis_ok(dict(tr.J1BIS, VK=[Run("J1b", "a0q", s) for s in range(3)])), "VK without the quadratic K"
    assert not j1bis_ok(dict(tr.J1BIS, V=[Run("J1b", "a0q", s) for s in (0, 1, 1)])), "a seed twice"
    assert not j1bis_ok(dict(tr.J1BIS, B=[Run("J1", "b0s", s) for s in range(3)])), "twin on J1's data"


def resumes_right(fresh, again):
    return (not any(a.startswith("resume_from=") for a in fresh)  # "resume_from=null" would crash train.py's Path
            and [a for a in again if a.startswith("resume_from=")] == ["resume_from=/x/last.ckpt"])


def test_command_resumes_only_when_asked():
    r = Run("J1", "b0s", 2)
    fresh, again = tr.command(r), tr.command(r, resume=Path("/x/last.ckpt"))
    assert "seed=2" in fresh and "data.name=weak_pendulum" in fresh and "run_suffix=_J1_b0s_s2" in fresh
    assert resumes_right(fresh, again)
    assert not resumes_right(fresh + ["resume_from=None"], again), "always passing resume_from must be told apart"


def epochs_ok(f):
    return {f(Run("J0", a, 0), ()) for a in tr.ARMS} == {35} and f(Run("J0", "a0q", 0), ["trainer.max_epochs=2"]) == 2


def test_target_epochs_from_config_or_override():
    assert epochs_ok(tr.target_epochs)  # LeHami's actuated configs: 35 epochs
    assert not epochs_ok(lambda run, extra: tr.target_epochs(run, ())), "ignoring the override must be told apart"


# ---------- finding the newest checkpoint and the best one ----------
def make_last(spt, stamp, name, mtime):
    p = spt / "runs" / "20261116" / stamp / name / "checkpoints" / "last.ckpt"
    p.parent.mkdir(parents=True)
    p.write_bytes(b"x")
    os.utime(p, (mtime, mtime))
    return p


def test_latest_last_is_the_newest_launch(tmp_path):
    old = make_last(tmp_path, "120000", "zzzz", 1000)  # sorts last by name, but older
    new = make_last(tmp_path, "110000", "aaaa", 2000)
    assert tr.latest_last(tmp_path) == new
    by_name = max(tmp_path.glob("runs/*/*/*/checkpoints/last.ckpt"))  # broken on purpose: newest by path
    assert by_name == old != new
    assert tr.latest_last(tmp_path / "nothing") is None


KEY = "ModelCheckpoint{'monitor': 'validate/pred_loss', 'mode': 'min'}"


def launch(spt, stamp, epoch, score, mtime, recorded_root=None):
    """One launch's dir in the Manager's cache: its best.ckpt and a last.ckpt whose callback knows that best."""
    d = spt / "runs" / "20261116" / stamp / f"id{stamp}" / "checkpoints"
    d.mkdir(parents=True)
    (d / "best.ckpt").write_bytes(stamp.encode())
    rec = d / "best.ckpt" if recorded_root is None else Path(recorded_root) / d.relative_to(spt) / "best.ckpt"
    periodic = ("ModelCheckpoint{'monitor': None, 'every_n_epochs': 10}",
                dict(monitor=None, best_model_score=None, best_model_path=str(d / "epoch000.ckpt")))
    state = dict(epoch=epoch, global_step=10 * epoch,
                 callbacks=dict([periodic, (KEY, dict(monitor="validate/pred_loss", best_model_score=torch.tensor(score),
                                                      best_model_path=str(rec)))]))
    torch.save(state, d / "last.ckpt")
    os.utime(d / "last.ckpt", (mtime, mtime))


def test_best_is_searched_over_all_launches(tmp_path):
    """Launch 1 reached 0.45; the resumed launch 2 only knows its own best, 0.56 (Lightning forgets the score when the
    dir changes, seen on the Mac: runs/task10_resume). The run's best is launch 1's."""
    spt = tmp_path / "spt"
    launch(spt, "112320", 0, 0.4498, 1000)
    launch(spt, "112617", 2, 0.5558, 2000)
    assert tr.best_over_launches(spt).read_bytes() == b"112320"
    newest_only = tr.monitored(tr.load(tr.latest_last(spt)))[1]  # broken on purpose: the newest launch's best
    assert newest_only.read_bytes() != b"112320"


def test_publish_refuses_an_unfinished_run(tmp_path):
    run, spt = Run("J1", "a0q", 0), tmp_path / "spt"
    out = tmp_path / "home" / "checkpoints" / run.ckpt_dir_name
    out.mkdir(parents=True)
    launch(spt, "100000", 33, 0.5, 1000)
    with pytest.raises(RuntimeError):
        tr.publish(run, tmp_path / "home", spt, 35)
    launch(spt, "110000", 34, 0.4, 2000)
    tr.publish(run, tmp_path / "home", spt, 35)
    assert (out / "best.ckpt").read_bytes() == b"110000"
    assert json.loads((out / "done.json").read_text())["epochs"] == 35


def test_best_recorded_in_another_container_is_found_in_the_cache(tmp_path):
    """Modal records the best path under the volume's internal mount; a later container must find it in its cache."""
    spt = tmp_path / "spt"
    launch(spt, "104210", 34, 0.4, 1000, recorded_root="/__modal/volumes/vo-x/smoke/spt/J1_a0q_s0")
    assert tr.best_over_launches(spt).read_bytes() == b"104210"
    with pytest.raises(FileNotFoundError):  # broken: the recorded path taken as it is
        tr.monitored(tr.load(tr.latest_last(spt)))[1].read_bytes()


def test_epochs_of_last_launch():
    log = "=== launch, resume_from=None\n[Epoch 0/2] done in 5s\n=== launch, resume_from=/a\n[Epoch 1/2] done in 5s\n"
    assert tr.epochs_of_last_launch(log) == [1]
    assert tr.epochs_of_last_launch(log.replace("/a\n", "/a\n[Epoch 0/2] done in 5s\n")) != [1]


# ---------- the Modal script refuses a card without bf16 ----------
def load_modal_script(gpu, monkeypatch):
    monkeypatch.setenv("LAWM_GPU", gpu)
    spec = importlib.util.spec_from_file_location("modal_train", ROOT / "scripts" / "modal_train.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # builds the image and app objects lazily: nothing is sent to Modal
    return mod


def test_modal_script_refuses_a_card_without_bf16(monkeypatch):
    pytest.importorskip("modal")
    mod = load_modal_script("L40S", monkeypatch)
    assert mod.GPU == "L40S" and mod.VOL == "/vol"
    with pytest.raises(SystemExit):
        load_modal_script("T4", monkeypatch)


# ---------- a real interrupted training resumes (slow: ~3 min on the Mac CPU) ----------
TINY = ["+trainer.limit_train_batches=3", "+trainer.limit_val_batches=1", "+trainer.enable_progress_bar=false"]


def interrupted_then_relaunched(tmp_path):
    home = tmp_path / "home"
    (home / "datasets").mkdir(parents=True)
    (home / "datasets" / "weak_pendulum.h5").symlink_to(ROOT / "data" / "weak_pendulum.h5")
    run = Run("J1", "a0q", 0)
    tr.train(run, home, device="cpu", extra=TINY + ["trainer.max_epochs=1"])  # "interrupted" after epoch 0
    out = tr.train(run, home, device="cpu", extra=TINY + ["trainer.max_epochs=2"])
    return tr.epochs_of_last_launch((home / "logs" / f"{run.key}.log").read_text()), out


@pytest.mark.slow
def test_relaunch_resumes_at_the_next_epoch(tmp_path, monkeypatch):
    if not (ROOT / "data" / "weak_pendulum.h5").exists():
        pytest.skip("data/weak_pendulum.h5 not generated")
    ran, out = interrupted_then_relaunched(tmp_path / "ok")
    assert ran == [1] and (out / "best.ckpt").exists() and (out / "last.ckpt").exists()
    # broken: a launcher that forgets to pass resume_from retrains from epoch 0
    real = tr.command
    monkeypatch.setattr(tr, "command", lambda run, device="gpu", resume=None, extra=(): real(run, device, None, extra))
    ran, _ = interrupted_then_relaunched(tmp_path / "broken")
    assert ran != [1]


# ---------- the GPU smoke takes the GPU function, the CPU smoke the CPU one; --gpu alone is refused ----------
class FakeFn:
    def __init__(self, calls, name):
        self.calls, self.name = calls, name

    def remote(self, *args):
        self.calls.append(self.name)


class FakeVolume:
    def read_file(self, path):
        assert path.startswith("/smoke/")  # a smoke never reads the real runs
        return [b"=== launch, resume_from=None\n[Epoch 0/2] done\n=== launch, resume_from=/a\n[Epoch 1/2] done\n"]


def smoke_calls(mod, monkeypatch, gpu):
    calls = []
    monkeypatch.setattr(mod, "upload", lambda stages: None)
    monkeypatch.setattr(mod, "volume", FakeVolume())
    monkeypatch.setattr(mod, "train_cpu", FakeFn(calls, "cpu"))
    monkeypatch.setattr(mod, "train_gpu_smoke", FakeFn(calls, "gpu"))
    monkeypatch.setattr(mod, "train_gpu", FakeFn(calls, "real"))  # never reach the paid function from a test
    mod.main.info.raw_f(go=True, smoke=True, gpu=gpu)
    return calls


def test_gpu_smoke_runs_on_the_gpu_function(monkeypatch):
    pytest.importorskip("modal")
    mod = load_modal_script("L4", monkeypatch)
    assert smoke_calls(mod, monkeypatch, gpu=True) == ["gpu", "gpu"]  # one epoch, then the resumed launch
    assert smoke_calls(mod, monkeypatch, gpu=False) == ["cpu", "cpu"]
    with pytest.raises(SystemExit):
        mod.main.info.raw_f(go=True, gpu=True)  # a real run never goes through the smoke function


# ---------- the J0 gate on Modal: both arms, full size unless smoke, never on a CPU smoke or another stage ----------
class FakeEval:
    def __init__(self, calls):
        self.calls = calls

    def remote(self, *args):
        self.calls.append(("eval",) + args)
        return "porte"


def gate_calls(mod, monkeypatch, tmp_path, smoke):
    calls = []
    (tmp_path / "reports").mkdir(exist_ok=True)
    monkeypatch.setattr(mod, "ROOT", tmp_path)  # the gate report lands in tmp, not in the repo
    monkeypatch.setattr(mod, "upload", lambda stages: None)
    monkeypatch.setattr(mod, "train_gpu_smoke", FakeFn(calls, "gpu"))
    monkeypatch.setattr(mod, "train_gpu", FakeFn(calls, "real"))
    monkeypatch.setattr(mod, "evaluate_gpu", FakeEval(calls))
    mod.main.info.raw_f(go=True, smoke=smoke, gpu=smoke, evaluate=True)
    return calls


def test_j0_gate_on_modal(monkeypatch, tmp_path):
    pytest.importorskip("modal")
    mod = load_modal_script("L4", monkeypatch)
    assert gate_calls(mod, monkeypatch, tmp_path, smoke=True) == ["gpu", "gpu", ("eval", "smoke", 2, 1)]
    assert not (tmp_path / "reports" / "j0_gate.md").exists()  # a smoke never overwrites the real report
    assert gate_calls(mod, monkeypatch, tmp_path, smoke=False) == [("eval", "", 50, 3)]
    assert (tmp_path / "reports" / "j0_gate.md").read_text() == "porte"
    for bad in (dict(stage="J1"), dict(smoke=True), dict(arms="a0q")):
        with pytest.raises(SystemExit):
            mod.main.info.raw_f(go=True, evaluate=True, **bad)


# ---------- the card benchmark: one full epoch per J0 arm, each card in its own folder, never with other modes ----------
class FakeBenchFn:
    def __init__(self, calls):
        self.calls = calls

    def remote(self, *args):
        self.calls.append(args)


class FakeBenchVolume:
    def read_file(self, path):
        assert path.startswith("/bench_L4/logs/")
        return [b"[Epoch 0/1] done in 60s\n"]


def test_bench_one_full_epoch_per_arm_in_its_own_folder(monkeypatch):
    pytest.importorskip("modal")
    mod = load_modal_script("L4", monkeypatch)
    calls = []
    monkeypatch.setattr(mod, "upload", lambda stages: None)
    monkeypatch.setattr(mod, "volume", FakeBenchVolume())
    monkeypatch.setattr(mod, "train_gpu_smoke", FakeBenchFn(calls))
    monkeypatch.setattr(mod, "train_gpu", FakeFn([], "real"))
    mod.main.info.raw_f(go=True, bench=True)
    assert [c[1] for c in calls] == ["a0q", "b0s"]
    assert all(c[3] == mod.BENCH and c[4] == "bench_L4" for c in calls)
    assert not any("limit_train_batches" in x for x in mod.BENCH)  # a full epoch, LeHami's batch unchanged
    for bad in (dict(smoke=True), dict(evaluate=True), dict(stage="J1")):
        with pytest.raises(SystemExit):
            mod.main.info.raw_f(go=True, bench=True, **bad)


def kl_ok(run):
    """KL (JOURNAL 26/11) = K exactly, on J1's data, plus 46-frame clips (num_preds=45: 40 unrolled steps), own dir."""
    cmd, k = tr.command(run), tr.command(Run("J1", "a0qK", run.seed))
    extra = [a for a in cmd if a not in k]
    return (run.stage == "J1" and "data.name=weak_pendulum" in cmd and all(a in cmd for a in k if "run_suffix" not in a)
            and [a for a in extra if not a.startswith("run_suffix=")] == ["num_preds=45"]
            and run.ckpt_dir_name != Run("J1", "a0qK", run.seed).ckpt_dir_name)


def test_long_rollout_arm(monkeypatch):
    assert all(kl_ok(Run("J1", "a0qKL", s)) for s in range(3))
    assert not kl_ok(Run("J1b", "a0qKL", 0)), "KL on the varied data"
    assert not kl_ok(Run("J1", "a0qK", 0)), "K itself (8 unrolled steps)"
    monkeypatch.setitem(tr.ARM_OVERRIDES, "a0qKL", ["num_preds=45"])
    assert not kl_ok(Run("J1", "a0qKL", 0)), "KL without the quadratic kinetic energy"
    monkeypatch.setitem(tr.ARM_OVERRIDES, "a0qKL", ["+model.ham_flow.even_kinetic=quadratic", "num_preds=13"])
    assert not kl_ok(Run("J1", "a0qKL", 0)), "KL with K's clip length"
