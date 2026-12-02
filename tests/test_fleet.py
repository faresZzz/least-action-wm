"""Offline fleet contracts, each rejecting a realistic mutant."""
import importlib.util
import argparse
import json
import math
import shlex
import subprocess
import tarfile
import types
from pathlib import Path

import pytest

from least_action_wm.run import fleet as f
from least_action_wm.run.train import RUNS

ROOT = Path(__file__).resolve().parents[1]
J1 = [f"{r.arm}:{r.seed}" for r in RUNS["J1"]]


def script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"scripts/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


SANITY = "| validate/pred_loss | 0.001 |\n| validate/pred_loss_epoch | 0.001 |\n"  # Lightning's check, untrained


def log(values, speed=None, sanity=True):
    return (SANITY if sanity else "") + "".join((f"step 100/200 ({speed} it/s)\n" if speed else "")
                   + f"| validate/pred_loss | {v} |\n| validate/pred_loss_epoch | {v} |\n" for v in values)


def test_split_is_lpt_balanced_deterministic_and_complete():
    expected = [["b3f:0", "b3f:3", "b0s:2", "a0q:0", "a0q:3"],
                ["b3f:1", "b3f:4", "b0s:3", "a0q:1", "a0q:4"],
                ["b3f:2", "b0s:0", "b0s:1", "b0s:4", "a0q:2"]]

    def ok(fn):
        return (fn(J1, 3) == expected == fn(list(reversed(J1)), 3)
                and fn(["a0q:0"], 2) == [["a0q:0"], []] and fn([], 2) == [[], []])

    def round_robin(runs, cards):
        return [sorted(runs)[i::cards] for i in range(cards)]

    assert ok(f.split_runs)
    assert not ok(round_robin)


def test_epochs_keeps_speed_at_the_epoch_and_ignores_twin_lines():
    text = (log([.9]) + "step 1/200 (8.0 it/s)\n" + log([.5], sanity=False) + "step 2/200 (11.0 it/s)\n"
            + log([.3], sanity=False))
    expected = [{"epoch": 1, "val": .9}, {"epoch": 2, "val": .5, "it_s": 8.0},
                {"epoch": 3, "val": .3, "it_s": 11.0}]

    def ok(fn):
        rows = fn(log([float("nan"), float("inf")]))
        return (fn(text) == expected and fn("startup") == [] and math.isnan(rows[0]["val"])
                and math.isinf(rows[1]["val"]))

    def final_speed_everywhere(text):
        rows = f.epochs(text)
        speed = list(f.SPEED.finditer(text))
        return [dict(row, it_s=float(speed[-1].group(3))) for row in rows] if speed else rows

    assert ok(f.epochs)
    assert not ok(final_speed_everywhere)


def test_verdict_rules_boundaries_and_priority():
    peers = {s: [1.] * 12 for s in range(1, 4)}
    cases = [({0: [1., float("nan")]}, "cut", "R1"),
             ({0: [1., float("inf")]}, "cut", "R1"),
             ({0: [1., 1., 21.]}, "ok", ""),
             ({0: [1., 1., 1., 21.]}, "cut", "R1"),
             ({0: [1., 1., 1., 20.]}, "ok", ""),
             ({**peers, 0: [4.] * 8}, "cut", "R2"),
             ({**peers, 0: [4.] * 7}, "ok", ""),
             ({**peers, 0: [4.] * 6 + [3., 4.]}, "ok", ""),
             ({1: [1.] * 8, 2: [1.] * 8, 3: [1.] * 7, 0: [4.] * 8}, "ok", ""),
             ({1: [1.] * 8, 2: [1.] * 8, 0: [4.] * 8}, "ok", ""),
             ({**peers, 0: [3.] * 8}, "ok", ""),
             ({**peers, 0: [4.] * 12}, "cut", "R2"),
             ({**peers, 0: [4.] * 11 + [float("nan")]}, "cut", "R1"),
             ({0: [1.] * 10}, "ok", ""),
             ({0: [1.] * 11}, "alert", "R3"),
             ({0: [1.] + [2., 1.5] * 5}, "alert", "R3"),
             ({0: [1.] + [2.] * 9 + [.9]}, "ok", ""),
             ({0: [2., 1.] + [1.5] * 9}, "ok", ""),
             ({0: []}, "ok", "")]

    def ok(fn):
        for values, action, rule in cases:
            result, why = fn("a0q", 0, values)
            if result != action or (rule and not why.startswith(rule)):
                return False
        return True

    def two_peers(arm, seed, values, **kw):
        # Duplicate one peer: two peers now count as three.
        values = dict(values)
        if len(values) == 3:
            values[99] = values[1]
        return f.verdict(arm, seed, values, **kw)

    def plateau_cuts(*args, **kw):
        action, why = f.verdict(*args, **kw)
        return ("cut" if action == "alert" else action), why

    def early_outlier(arm, seed, values, **kw):
        if len(values.get(seed, [])) == 7 and len(values) >= 4:
            return "cut", "R2 too early"
        return f.verdict(arm, seed, values, **kw)

    assert ok(f.verdict)
    assert not ok(two_peers)
    assert not ok(plateau_cuts)
    assert not ok(early_outlier)


def test_cost_and_stall_use_elapsed_time_and_boundaries():
    rows = [{"dph_total": 2, "start_date": 0}, {"dph_total": .5, "start_date": 3600},
            {"dph_total": 99}, {"start_date": 1}, {"start_date": None, "dph_total": 9}]

    def ok(cost, stall):
        return (cost(rows, 7200) == 4.5 and cost([], 7200) == 0
                and not stall(100, 1299) and stall(100, 1300)
                and stall(100, 160, minutes=1))

    def bills_seconds(rows, now):
        return f.spent(rows, now) * 3600

    def late(last, now, minutes=20):
        return now - last > minutes * 60

    assert ok(f.spent, f.stalled)
    assert not ok(bills_seconds, f.stalled)
    assert not ok(f.spent, late)


def test_overview_compares_only_matching_arms_across_cards():
    cards = [[f"a0q:{i}", f"b0s:{i}"] for i in range(4)]
    logs = {f"a0q:{i}": log([4. if i == 0 else 1.] * 8, 8) for i in range(4)}
    logs.update({f"b0s:{i}": log([10.] * 8) for i in range(4)})

    def ok(fn):
        rows = fn(cards, logs)
        row = rows[0]
        return (len(rows) == 8 and row["run"] == "a0q:0" and row["card"] == 0
                and row["epoch"] == 8 and row["last"] == row["best"] == 4.
                and row["it_s"] == 8. and row["verdict"] == "cut"
                and all(r["verdict"] == "ok" for r in rows[1:]))

    def card_local(cards, logs):
        return [row for card in cards for row in f.overview([card], logs)]

    assert ok(f.overview)
    assert not ok(card_local)


def test_tableau_contains_training_costs_alerts_and_relaunch():
    rows = f.overview([["a0q:0"]], {"a0q:0": log([.5], 9)})

    def ok(fn):
        text = fn(rows, [{"gpu_name": "GPU", "dph_total": 2, "start_date": 0}], 3600, 5,
                  alerts=["card 0: stalled"], relaunch=["b3f:1"])
        return all(s in text for s in ("a0q:0 | 0 | 1/35 | 0.5 | 0.5 | 9.0 | ok", "GPU | 2 | 2.0000",
                                       "Fleet total: $2.0000; budget: $5.0000", "stalled", "à relancer", "b3f:1"))

    def loses_relaunch(*args, **kw):
        kw["relaunch"] = []
        return f.tableau(*args, **kw)

    assert ok(f.tableau)
    assert not ok(loses_relaunch)


def test_dry_run_cli_has_three_children_covering_j1(tmp_path, monkeypatch, capsys):
    cli = script("vast_fleet")
    monkeypatch.setattr(cli, "OUT", tmp_path)
    monkeypatch.setattr(cli.subprocess, "Popen", lambda *a, **kw: pytest.fail("dry-run spawned a child"))
    monkeypatch.setattr(cli.subprocess, "run", lambda *a, **kw: pytest.fail("dry-run contacted SSH"))
    argv = ["vast_fleet.py", "go", "--cards", "3", "--gpu", "RTX 3090", "--runs", "J1",
            "--k", "4", "--hours", "8", "--budget", "6", "--dry-run"]

    def ok(fn):
        monkeypatch.setattr(cli.sys, "argv", list(argv))
        fn()
        text = capsys.readouterr().out
        plan, _ = json.JSONDecoder().raw_decode(text)
        children = plan["commands"]
        runs = [run for cmd in children for run in cmd[cmd.index("--runs") + 1].split(",")]
        return (len(children) == 3 and sorted(runs) == sorted(J1) and len(runs) == 15
                and all(cmd[cmd.index("--max-cost") + 1] == "2.0" for cmd in children)
                and (tmp_path / f"fleet_{plan['id']}" / "plan.json").is_file())

    def drops_seed():
        cli.sys.argv[cli.sys.argv.index("J1")] = ",".join(J1[:-1])
        cli.main()

    assert ok(cli.main)
    assert not ok(drops_seed)


def test_dry_run_passes_the_stage_to_every_child(tmp_path, monkeypatch, capsys):
    """J1-bis trains on stage J1b: the plan and every child must carry it, or the cards train on J1's data."""
    cli = script("vast_fleet")
    monkeypatch.setattr(cli, "OUT", tmp_path)
    monkeypatch.setattr(cli.subprocess, "Popen", lambda *a, **kw: pytest.fail("dry-run spawned a child"))
    base = ["vast_fleet.py", "go", "--cards", "2", "--gpu", "RTX 5070 Ti", "--runs", "a0q:0,a0qK:0,a0q:1,a0qK:1",
            "--k", "2", "--hours", "2", "--budget", "2", "--dry-run"]

    def ok(argv):
        monkeypatch.setattr(cli.sys, "argv", list(argv))
        cli.main()
        plan, _ = json.JSONDecoder().raw_decode(capsys.readouterr().out)
        return plan["stage"] == "J1b" and all(cmd[cmd.index("--stage") + 1] == "J1b" for cmd in plan["commands"])

    assert ok(base + ["--stage", "J1b"])
    assert not ok(base), "without --stage the fleet must fall back to J1, which this check has to see"


def test_sibling_filter_preserves_own_and_unrelated_instances():
    launcher = script("vast_run")
    rows = [dict(id=1, label="lawm-fleet-abc-old"), dict(id=2, label="lawm-fleet-other-old"),
            dict(id=3, label="lawm-fleet-abc-mine"), dict(id=4, label="legacy")]

    def ok(fn):
        return ([r["id"] for r in fn(rows, [4], "abc", "lawm-fleet-abc-mine")] == [2, 3]
                and [r["id"] for r in fn(rows, [4])] == [1, 2, 3])

    def ignores_own(rows, ignore=(), fleet="", own_label=""):
        return launcher.unrelated(rows, ignore, fleet)

    assert ok(launcher.unrelated)
    assert not ok(ignores_own)


def test_monitor_cuts_once_stops_on_budget_alerts_stalls_and_lists_failed_runs(tmp_path, monkeypatch):
    cli = script("vast_fleet")
    cards = [["a0q:0", "b3f:0"], ["a0q:1"], ["a0q:2"], ["a0q:3"]]
    for i, card in enumerate(cards):
        out = tmp_path / f"out{i}"
        live = out / "live"
        (live / "logs").mkdir(parents=True)
        (tmp_path / f"card{i}.log").write_text(f"Instance {i}, résultats : {out}\n")
        (live / "ssh.json").write_text(json.dumps({"target": f"root@card{i}", "port": 22}))
        (live / "instance.json").write_text(json.dumps({"id": i, "gpu_name": "test GPU", "dph_total": 1,
                                                       "start_date": 0}))
        for run in card:
            key = "J1_" + run.replace(":", "_s")
            (live / "logs" / f"{key}.log").write_text(log([4. if run == "a0q:0" else 1.] * 8))
    manifest = tmp_path / "job_result.json"
    manifest.write_text(json.dumps({"results": {"J1_a0q_s0": "/checkpoints/done",
                                               "J1_b3f_s0": "FAILED: training error"}}))
    with tarfile.open(tmp_path / "out0" / "result.tar.gz", "w:gz") as archive:
        archive.add(manifest, arcname="job_result.json")

    class Child:
        def __init__(self, code):
            self.polls, self.code = 0, code

        def poll(self):
            self.polls += 1
            return self.code if self.polls == 4 else None

    def ok(fn):
        now, sent = [0], []
        monkeypatch.setattr(cli.time, "time", lambda: now[0])

        def sleep(seconds):
            now[0] = 1200 if now[0] == 0 else now[0] + seconds

        monkeypatch.setattr(cli.time, "sleep", sleep)
        monkeypatch.setattr(cli, "signal", lambda ssh, name, reason: sent.append((ssh["target"], name)) or True)
        (tmp_path / "decisions.log").unlink(missing_ok=True)
        fn(tmp_path, cards, [Child(1), Child(0), Child(0), Child(0)], 1)
        text = (tmp_path / "tableau.md").read_text()
        decisions = (tmp_path / "decisions.log").read_text()
        return (sent.count(("root@card0", "KILL_J1_a0q_s0")) == 1
                and len(sent) == 5 and sum(name == "STOP_ALL" for _, name in sent) == 4
                and "à relancer\n- b3f:0" in text and "- a0q:0" not in text
                and "test GPU" in text and "$1.6000" in text
                and "stalled" in decisions and "sent KILL_J1_a0q_s0" in decisions
                and "STOP_ALL" in decisions)

    def ignores_peers(*args):
        with monkeypatch.context() as patch:
            patch.setattr(f, "verdict", lambda *a, **kw: ("ok", ""))
            cli.monitor(*args)

    def counts_failed_as_done(*args):
        with monkeypatch.context() as patch:
            patch.setattr(cli, "done_runs", lambda out: {"J1_a0q_s0", "J1_b3f_s0"})
            cli.monitor(*args)

    assert ok(cli.monitor)
    assert not ok(ignores_peers)
    assert not ok(counts_failed_as_done)


def test_signals_quote_reasons_and_use_the_launcher_ssh_options(monkeypatch):
    cli = script("vast_fleet")
    why = "peer's loss > 3; $(bad)"

    def ok(fn):
        commands = []
        monkeypatch.setattr(cli.subprocess, "run", lambda cmd, **kw: commands.append(cmd)
                            or types.SimpleNamespace(returncode=0))
        success = fn({"target": "root@example.invalid", "port": 32001}, "KILL_J1_a0q_s0", why)
        command = commands[0]
        options = [command[i + 1] for i, s in enumerate(command) if s == "-o"]
        correct = (success and command[0] == "ssh" and "32001" in command
                   and "root@example.invalid" in command
                   and shlex.split(command[-1]) == ["echo", why, ">", "/workspace/home/KILL_J1_a0q_s0"]
                   and options == ["StrictHostKeyChecking=accept-new", "BatchMode=yes", "IdentitiesOnly=yes",
                                   "ConnectTimeout=15", "ServerAliveInterval=15", "ServerAliveCountMax=3"]
                   and command[command.index("-i") + 1].endswith("/.ssh/vast_ed25519"))
        monkeypatch.setattr(cli.subprocess, "run", lambda *a, **kw: types.SimpleNamespace(returncode=1))
        return correct and not fn({"target": "root@example.invalid", "port": 22}, "STOP_ALL", "budget")

    def unquoted(ssh, name, reason):
        return cli.subprocess.run(["ssh", ssh["target"], f"echo '{reason}' > /workspace/home/{name}"]).returncode == 0

    assert ok(cli.signal)
    assert not ok(unquoted)


def test_children_are_staggered_and_skip_previously_taken_offers(tmp_path, monkeypatch, capsys):
    cli = script("vast_fleet")
    a = types.SimpleNamespace(cards=3, gpu="RTX 3090", runs="J1", k=4, hours=8., budget=6., dry_run=False)

    def ok(fn):
        monkeypatch.setattr(cli, "OUT", tmp_path)
        launched, sleeps, watched = [], [], []

        pending = []

        def popen(cmd, **kw):  # the child names its offer only a while later (bundle being built)
            launched.append(cmd)
            pending.append((kw["stdout"].name, f"Offre {100 + len(launched)}\n"))
            return object()

        def sleep(sec):
            sleeps.append(sec)
            while pending:
                name, line = pending.pop()
                with open(name, "a") as stream:
                    stream.write(line)

        monkeypatch.setattr(cli.subprocess, "Popen", popen)
        monkeypatch.setattr(cli.time, "sleep", sleep)
        monkeypatch.setattr(cli, "monitor", lambda *args: watched.append(args))
        fn(a)
        capsys.readouterr()
        return (len(launched) == 3 and sleeps == [5, 5] and len(watched) == 1
                and "--skip-offer" not in launched[0]
                and launched[1][-2:] == ["--skip-offer", "101"]
                and launched[2][-3:] == ["--skip-offer", "101", "102"])

    def no_stagger(a):  # mutant: starts the next card without waiting for the previous one's offer
        with monkeypatch.context() as patch:
            patch.setattr(cli, "wait_offer", lambda log, limit=300: None)
            cli.go(a)

    assert ok(cli.go)
    assert not ok(no_stagger)


def test_fleet_launcher_reconciles_siblings_streams_live_and_checks_only_itself(tmp_path, monkeypatch):
    launcher = script("vast_run")
    v = launcher.v
    ssh_key = tmp_path / "ssh"
    ssh_key.write_text("fake key")
    Path(str(ssh_key) + ".pub").write_text("ssh-ed25519 fake-public")
    a = types.SimpleNamespace(fleet="abc", ssh_key=str(ssh_key), hours=.1, disk=40, max_cost=10,
                              ignore_instance=[88])

    def ok(fn):
        base = tmp_path / str(len(list(tmp_path.iterdir())))
        monkeypatch.setattr(launcher, "OUT", base)
        monkeypatch.setattr(v, "read_key", lambda: "fake-account")
        monkeypatch.setattr(v, "worst_cost", lambda *args: .1)
        monkeypatch.setattr(launcher, "make_bundle", lambda path: path.write_bytes(b"bundle") and path)
        state = {"exists": False, "label": "", "creates": 0, "done": 0, "copies": 0}
        clock = [0]
        monkeypatch.setattr(launcher.time, "monotonic", lambda: clock[0])
        monkeypatch.setattr(launcher.time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds))

        def api(method, path, key, body=None):
            if path.startswith("/asks/"):
                state["creates"] += 1
                if state["creates"] == 1:
                    raise v.OfferUnavailable("already rented")
                state.update(exists=True, label=body["label"])
                raise RuntimeError("lost creation response")
            if method == "DELETE":
                state["exists"] = False
            return {}

        def listing(key):
            rows = [dict(id=99, label="lawm-fleet-abc-sibling", actual_status="running"),
                    dict(id=88, label="unrelated-ignored", actual_status="running")]
            if state["creates"] >= 2:
                rows.append(dict(id=77, label="another-project", actual_status="running"))
            if state["exists"]:
                rows.append(dict(id=123, label=state["label"], actual_status="running",
                                 ssh_host="example.invalid", ssh_port=32001, dph_total=.2,
                                 start_date=100, gpu_name="test GPU"))
            return rows

        def run(cmd, **kw):
            if cmd[0] == "scp" and "/logs/." in cmd[-2]:
                state["copies"] += 1
                if state["copies"] == 1:
                    raise subprocess.TimeoutExpired(cmd, 40)
                (Path(cmd[-1]) / "J1_a0q_s0.log").write_text(log([.5]))
            elif cmd[0] == "scp" and cmd[-2].startswith("root@"):
                Path(cmd[-1]).write_bytes(b"result")
            elif cmd[0] == "scp":
                # SSH coordinates must be published before the bundle transfer.
                out = next(base.iterdir())
                assert json.loads((out / "live" / "ssh.json").read_text())["port"] == 32001
            elif cmd[-1] == "test -f /workspace/home/DONE":
                state["done"] += 1
                return types.SimpleNamespace(returncode=int(state["done"] == 1))
            return types.SimpleNamespace(returncode=0, stderr=b"")

        monkeypatch.setattr(v, "api", api)
        monkeypatch.setattr(v, "list_instances", listing)
        monkeypatch.setattr(launcher.subprocess, "run", run)
        try:
            fn(a, [{"id": 1}, {"id": 2}], {"runs": ["a0q:0"], "hours": .1})
        except RuntimeError:
            return False
        out = next(base.iterdir())
        metadata = json.loads((out / "live" / "instance.json").read_text())
        return (state["creates"] == 2 and not state["exists"] and state["copies"] == 2
                and state["label"].startswith("lawm-fleet-abc-")
                and (out / "live" / "logs" / "J1_a0q_s0.log").read_text() == log([.5])
                and metadata["id"] == 123 and metadata["dph_total"] == .2 and metadata["start_date"] == 100
                and metadata["ssh"] == ["example.invalid", 32001] and metadata["gpu_name"] == "test GPU"
                and "updated" in metadata and "Copie des logs live échouée" in (out / "launcher.log").read_text())

    def ignores_own_creation(*args):
        real = launcher.unrelated
        with monkeypatch.context() as patch:
            patch.setattr(launcher, "unrelated", lambda rows, ignore=(), fleet="", own_label="":
                          real(rows, ignore, fleet))
            launcher.launch(*args)

    assert ok(launcher.launch)
    assert not ok(ignores_own_creation)


def test_eval_rows_count_only_finished_conditions_and_flag_crashes():
    logs = {0: "loading\n[eval_j1] a0q:0 gd_b1_H9_lam0 lifted 3/20\n[eval_j1] a0q:0 gd_b1_H9_lam0.1 lifted 4/20\n",
            1: "[eval_j1] b0s:1 cem_b1_H9_lam0 lifted 0/20\nTraceback (most recent call last):\n  boom\n"}

    def ok(fn):
        r = fn([["a0q:0"], ["b0s:1", "b3f:2"]], logs, 40)
        return (r[0]["done"] == 2 and r[0]["total"] == 40 and r[1]["done"] == 1 and r[1]["total"] == 80
                and r[0]["verdict"] == "ok" and r[1]["verdict"] == "alert" and "lifted 4/20" in r[0]["last"])

    def every_line(cards, lg, per):  # mutant: counts every log line as a finished condition
        rows = f.eval_rows(cards, lg, per)
        for row in rows:
            row["done"] = len(lg.get(row["card"], "").splitlines())
        return rows
    assert ok(f.eval_rows)
    assert not ok(every_line)


def fake_points(root, models):
    for m in models:
        arm, seed = m.split(":")
        d = root / f"{arm}_s{seed}"
        d.mkdir(parents=True)
        (d / "best.ckpt").write_bytes(b"x")
        (d / "config.yaml").write_text("a: 1")


def test_eval_dry_run_splits_models_and_refuses_missing_points(tmp_path, monkeypatch, capsys):
    cli = script("vast_fleet")
    monkeypatch.setattr(cli, "OUT", tmp_path / "out")
    monkeypatch.setattr(cli.subprocess, "Popen", lambda *a, **kw: pytest.fail("dry-run spawned a child"))
    fake_points(tmp_path / "pts", J1)
    argv = ["vast_fleet.py", "eval", "--cards", "4", "--gpu", "RTX 5090", "--models", "J1", "--ckpts",
            str(tmp_path / "pts"), "--hours", "4", "--budget", "10", "--dry-run"]

    def ok(fn):
        monkeypatch.setattr(cli.sys, "argv", list(argv))
        fn()
        plan, _ = json.JSONDecoder().raw_decode(capsys.readouterr().out)
        models = [m for cmd in plan["commands"] for m in cmd[cmd.index("--eval-models") + 1].split(",")]
        return len(plan["commands"]) == 4 and sorted(models) == sorted(J1) and plan["per_model"] == 40

    def two_cards():  # mutant: the --cards value is ignored
        cli.sys.argv[cli.sys.argv.index("4")] = "2"
        cli.main()
    assert ok(cli.main)
    assert not ok(two_cards)
    (tmp_path / "pts" / "b3f_s4" / "best.ckpt").unlink()
    monkeypatch.setattr(cli.sys, "argv", list(argv))
    with pytest.raises(FileNotFoundError):
        cli.main()


def test_collect_puts_each_seed_in_the_layout_eval_reads(tmp_path, monkeypatch):
    cli = script("vast_fleet")
    monkeypatch.setattr(cli, "OUT", tmp_path)
    folder, out = tmp_path / "fleet_x", tmp_path / "card0_out"
    folder.mkdir()
    out.mkdir()
    (folder / "plan.json").write_text(json.dumps({"cards": [["a0q:0", "a0q:1"]]}))
    (folder / "card0.log").write_text(f"2026 Instance 1, résultats : {out}\n")
    with tarfile.open(out / "result.tar.gz", "w:gz") as tar:
        for seed in (0, 1):
            for name in ("best.ckpt", "config.yaml", "last.ckpt"):
                p = tmp_path / f"{seed}{name}"
                p.write_text(f"{seed}{name}")
                tar.add(p, arcname=f"checkpoints/lehami_x_weak_pendulum_J1_a0q_s{seed}/{name}")

    def ok(fn):
        dest = tmp_path / f"dest_{fn.__name__}"
        complete, missing = fn("x", dest)
        return (complete == ["a0q:0", "a0q:1"] and not missing
                and (dest / "a0q_s1" / "best.ckpt").read_text() == "1best.ckpt"
                and not (dest / "a0q_s0" / "last.ckpt").exists())

    def by_arm_only(fid, dest):  # mutant: seeds overwrite each other in one folder per arm
        complete, missing = cli.collect(fid, dest)
        for name in ("best.ckpt", "config.yaml"):
            (dest / "a0q_s1" / name).write_bytes((dest / "a0q_s0" / name).read_bytes())
        return complete, missing
    assert ok(cli.collect)
    assert not ok(by_arm_only)


def test_sanity_check_never_serves_as_the_baseline_of_a_cut():
    from least_action_wm.run import pod_job as pj
    text = log([.05, .06, .07, .08])  # trained epochs, after an untrained sanity loss of 0.001

    def ok(losses):
        return pj.diverged(losses(text)) is None and pj.diverged(losses(log([.05, .06, .07, 1.2]))) is not None
    assert ok(pj.trained_val_losses)
    assert not ok(pj.val_losses)  # mutant: the sanity value is kept, 0.08 > 20 x 0.001 cuts a healthy run


def test_eval_rows_alert_on_a_failed_condition():
    logs = {0: "[eval_j1] a0q:0 gd_b1_H9_lam0 lifted 3/20\n[eval_j1] FAILED a0q:0 gd_b4_H81_lam0.1: RuntimeError: x\n"}

    def ok(fn):
        r = fn([["a0q:0"]], logs, 40)[0]
        return r["verdict"] == "alert" and "1 condition(s) failed" in r["reason"]

    def traceback_only(cards, lg, per):  # mutant: only a Python traceback raises the alert
        rows = f.eval_rows(cards, lg, per)
        for row in rows:
            if "Traceback" not in lg.get(row["card"], ""):
                row.update(verdict="ok", reason="")
        return rows
    assert ok(f.eval_rows)
    assert not ok(traceback_only)


def test_ignore_instance_reaches_the_card():
    """A fleet launched beside another thread's instance names it to each card, so the card does not refuse to start.
    Mutant (the option dropped on the way): the card command lacks it."""
    vast_fleet = script("vast_fleet")
    a = argparse.Namespace(gpu="RTX 5070 Ti", k=3, hours=4.0, budget=2.0, cards=1, stage="J1D", extra=[],
                           max_cost_card=None, ignore_instance=[62720183])
    cmd = vast_fleet.child_command(a, "f", ["a0qK:0"])
    assert cmd[cmd.index("--ignore-instance") + 1] == "62720183"
    a.ignore_instance = []
    assert "--ignore-instance" not in vast_fleet.child_command(a, "f", ["a0qK:0"])
