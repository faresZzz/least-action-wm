"""Launch and watch several Vast cards; --dry-run is entirely offline."""
from __future__ import annotations

import argparse
import json
import math
import re
import shlex
import subprocess
import sys
import tarfile
import time
from pathlib import Path

from least_action_wm.run import fleet
from least_action_wm.run.pod_job import Job
from least_action_wm.run.train import RUNS

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/vast"
OFFER = re.compile(r"Offre (\d+)")
RESULTS = re.compile(r"résultats : (.+)")


def card_cap(a):
    """The launcher's worst case for one card (price x (hours + 1 h margin)); the fleet budget is enforced live."""
    return getattr(a, "max_cost_card", None) or a.budget / a.cards


def child_command(a, fleet_id, runs, skip=()):
    command = [sys.executable, str(ROOT / "scripts/vast_run.py"), "go", "--fleet", fleet_id,
               "--gpu", a.gpu, "--runs", ",".join(runs), "--k", str(a.k), "--hours", str(a.hours),
               "--max-cost", str(card_cap(a)), "--stage", getattr(a, "stage", "J1")]
    if getattr(a, "extra", None):
        command += ["--extra", *a.extra]  # Hydra overrides: trials only, J1 keeps LeHami's configuration
    if skip:
        command += ["--skip-offer", *map(str, sorted(set(skip)))]
    if getattr(a, "ignore_instance", None):  # another thread's running instance, left alone (26/11)
        command += ["--ignore-instance", *map(str, a.ignore_instance)]
    return command


def read_json(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def child_out(log):
    matches = RESULTS.findall(log.read_text(errors="replace") if log.exists() else "")
    return Path(matches[-1].strip()) if matches else None


def done_runs(out):
    if out is None:
        return set()
    try:
        with tarfile.open(out / "result.tar.gz") as archive:
            manifest = json.load(archive.extractfile("job_result.json"))
        return {key for key, value in manifest.get("results", {}).items()
                if isinstance(value, str) and not value.startswith("FAILED")}
    except (OSError, tarfile.TarError, ValueError, KeyError, AttributeError):
        return set()


def signal(ssh, filename, reason):
    common = ["-i", str(Path("~/.ssh/vast_ed25519").expanduser()),
              "-o", "StrictHostKeyChecking=accept-new", "-o", "BatchMode=yes",
              "-o", "IdentitiesOnly=yes", "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=15",
              "-o", "ServerAliveCountMax=3"]
    command = ["ssh", *common, "-p", str(ssh["port"]), ssh["target"],
               f"echo {shlex.quote(reason)} > {shlex.quote('/workspace/home/' + filename)}"]
    try:
        return subprocess.run(command, capture_output=True, timeout=40).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def monitor(folder, cards, children, budget, stage="J1"):
    sent, decisions, sizes, changed = set(), {}, {}, {}
    cuts = {}

    def record(key, message):
        if decisions.get(key) != message:
            decisions[key] = message
            with (folder / "decisions.log").open("a") as stream:
                stream.write(f"{time.strftime('%Y-%m-%d %H:%M:%S %z')} {message}\n")

    while True:
        now = time.time()
        logs, instances, addresses, alerts, relaunch = {}, [], [], [], []
        statuses = [child.poll() for child in children]
        for i, card in enumerate(cards):
            out = child_out(folder / f"card{i}.log")
            live = out / "live" if out else None
            instances.append(read_json(live / "instance.json") if live else {})
            addresses.append(read_json(live / "ssh.json") if live else {})
            grew = False
            for run in card:
                arm, seed = run.split(":")
                key = f"{stage}_{arm}_s{seed}"
                path = live / "logs" / f"{key}.log" if live else None
                try:
                    logs[run] = path.read_text(errors="replace") if path else ""
                    size = path.stat().st_size if path else 0
                except OSError:
                    logs[run], size = "", 0
                grew |= size > sizes.get((i, run), 0)
                sizes[i, run] = size
            if grew or i not in changed:
                changed[i] = now
            if statuses[i] is None and fleet.stalled(changed[i], now):
                message = f"card {i}: stalled (no log growth for 20 min)"
                alerts.append(message)
                record((i, "stall"), message)
            if statuses[i] not in (None, 0):
                completed = done_runs(out)
                relaunch += [run for run in card if f"{stage}_{run.replace(':', '_s')}" not in completed]
                record((i, "exit"), f"card {i}: child failed ({statuses[i]})")
        rows = fleet.overview(cards, logs)
        over_budget = fleet.spent(instances, now) >= budget
        if over_budget:
            record("budget", f"STOP_ALL: fleet spending reached budget ${budget:.4f}")
        attempted = set()
        for row in rows:
            run, i = row["run"], row["card"]
            if row["verdict"] != "ok":
                record(run, f"{run}: {row['verdict']} {row['reason']}")
            if row["verdict"] == "cut":
                cuts.setdefault(run, row["reason"])
            if run in cuts:
                row.update(verdict="cut", reason=cuts[run])
            filename = "STOP_ALL" if over_budget else f"KILL_{stage}_" + run.replace(":", "_s")
            token = (i, filename)
            if over_budget:
                row.update(verdict="cut", reason="fleet budget reached")
            if ((over_budget or run in cuts) and token not in sent and token not in attempted
                    and addresses[i] and statuses[i] is None):
                attempted.add(token)
                reason = "fleet budget reached" if over_budget else cuts[run]
                if signal(addresses[i], filename, reason):
                    sent.add(token)
                    record(token, f"card {i}: sent {filename}: {reason}")
                else:
                    record(token, f"card {i}: failed to send {filename}; will retry")
        (folder / "tableau.md").write_text(fleet.tableau(rows, instances, now, budget,
                                                       alerts=alerts, relaunch=relaunch))
        if all(status is not None for status in statuses):
            return
        time.sleep(120)


def go(a):
    runs = [f"{r.arm}:{r.seed}" for r in RUNS["J1"]] if a.runs == "J1" else a.runs.split(",")
    if (a.cards < 1 or a.cards > len(runs) or a.k < 1 or len(set(runs)) != len(runs)
            or any(not math.isfinite(x) or x <= 0 for x in (a.hours, a.budget))):
        raise ValueError("positive resources, unique runs and at least one run per card required")
    stage = getattr(a, "stage", "J1")
    Job(stage=stage, runs=runs).to_runs()
    cards = fleet.split_runs(runs, a.cards)
    fleet_id = time.strftime("%Y%m%d_%H%M%S") + f"_{time.time_ns()}"
    folder = OUT / f"fleet_{fleet_id}"
    folder.mkdir(parents=True, exist_ok=False)
    plan = {"id": fleet_id, "stage": stage, "cards": cards, "n_cards": a.cards, "runs": runs,
            "gpu": a.gpu, "k": a.k, "hours": a.hours,
            "budget": a.budget, "commands": [child_command(a, fleet_id, card) for card in cards]}
    (folder / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    print(json.dumps(plan, indent=2), flush=True)
    for command in plan["commands"]:
        print(shlex.join(command), flush=True)
    if a.dry_run:
        return
    children = start_children(folder, cards, lambda card, taken: child_command(a, fleet_id, card, taken))
    monitor(folder, cards, children, a.budget, stage)


def eval_command(a, fleet_id, models, skip=()):
    command = [sys.executable, str(ROOT / "scripts/vast_run.py"), "go", "--fleet", fleet_id, "--gpu", a.gpu,
               "--eval-models", ",".join(models), "--eval-ckpts", str(Path(a.ckpts).expanduser()),
               "--eval-levels-lam", a.levels_lam, "--hours", str(a.hours), "--max-cost", str(card_cap(a)),
               "--vcpu", "8", "--ram", "32"]
    if a.only:
        command += ["--eval-only", a.only]
    command += ["--eval-data", getattr(a, "data", "weak_pendulum.h5"),
                "--eval-split", getattr(a, "split", "split_weak_pendulum_episode_srnn_K80_val.15_seed42.json"),
                "--eval-l-max", str(getattr(a, "l_max", 1.0))]
    if skip:
        command += ["--skip-offer", *map(str, sorted(set(skip)))]
    return command


def wait_offer(log, limit=300):
    """Until the previous card has taken its offer (its bundle takes ~1 min to build), at most `limit` s."""
    end = time.time() + limit
    while time.time() < end and not (log.exists() and OFFER.search(log.read_text(errors="replace"))):
        time.sleep(5)


def start_children(folder, cards, make):
    children = []
    for i, card in enumerate(cards):
        if i:
            wait_offer(folder / f"card{i - 1}.log")
        taken = []
        for log in folder.glob("card*.log"):
            taken += [int(m) for m in OFFER.findall(log.read_text(errors="replace"))]
        with (folder / f"card{i}.log").open("w") as stream:
            children.append(subprocess.Popen(make(card, taken), cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT))
    return children


def monitor_eval(folder, cards, children, budget, per_model):
    sent, logged, sizes, changed = set(), {}, {}, {}

    def record(key, message):
        if logged.get(key) != message:
            logged[key] = message
            with (folder / "decisions.log").open("a") as stream:
                stream.write(f"{time.strftime('%Y-%m-%d %H:%M:%S %z')} {message}\n")

    while True:
        now, logs, instances, addresses, alerts = time.time(), {}, [], [], []
        statuses = [child.poll() for child in children]
        for i in range(len(cards)):
            out = child_out(folder / f"card{i}.log")
            live = out / "live" if out else None
            instances.append(read_json(live / "instance.json") if live else {})
            addresses.append(read_json(live / "ssh.json") if live else {})
            path = live / "logs" / "eval.log" if live else None
            try:
                logs[i], size = path.read_text(errors="replace"), path.stat().st_size
            except (OSError, AttributeError):
                logs[i], size = "", 0
            if size > sizes.get(i, 0) or i not in changed:
                changed[i] = now
            sizes[i] = size
            if statuses[i] is None and fleet.stalled(changed[i], now):
                alerts.append(f"card {i}: stalled (no log growth for 20 min)")
                record((i, "stall"), alerts[-1])
            if statuses[i] not in (None, 0):
                record((i, "exit"), f"card {i}: child failed ({statuses[i]}): its models are to rerun")
        rows = fleet.eval_rows(cards, logs, per_model)
        for r in rows:
            if r["verdict"] != "ok":
                record((r["card"], "row"), f"card {r['card']}: {r['reason']}")
        if fleet.spent(instances, now) >= budget:
            record("budget", f"STOP_ALL: fleet spending reached budget ${budget:.4f}")
            for i, ssh in enumerate(addresses):
                if ssh and statuses[i] is None and i not in sent and signal(ssh, "STOP_ALL", "fleet budget reached"):
                    sent.add(i)
                    record((i, "stop"), f"card {i}: sent STOP_ALL")
        (folder / "tableau.md").write_text(fleet.eval_tableau(rows, instances, now, budget, alerts=alerts))
        if all(status is not None for status in statuses):
            return
        time.sleep(120)


def go_eval(a):
    from least_action_wm.run import eval_j1 as ev
    models = [f"{r.arm}:{r.seed}" for r in RUNS["J1"]] if a.models == "J1" else a.models.split(",")
    if a.cards < 1 or a.cards > len(models) or any(not math.isfinite(x) or x <= 0 for x in (a.hours, a.budget)):
        raise ValueError("positive resources and at least one model per card required")
    cards = ev.split_models(models, a.cards, fleet.EVAL_HOURS)
    for card in cards:
        ev.bundle_files(Path(a.ckpts).expanduser(), card)  # every point present before any rental
    per_model = len(ev.conditions("a0q", 0, tuple(float(x) for x in a.levels_lam.split(",") if x)))
    if a.only:
        per_model = len(a.only.split(","))
    fleet_id = time.strftime("%Y%m%d_%H%M%S") + f"_{time.time_ns()}"
    folder = OUT / f"fleet_{fleet_id}"
    folder.mkdir(parents=True, exist_ok=False)
    plan = {"id": fleet_id, "mode": "eval", "cards": cards, "gpu": a.gpu, "hours": a.hours, "budget": a.budget,
            "per_model": per_model, "commands": [eval_command(a, fleet_id, card) for card in cards]}
    (folder / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    print(json.dumps(plan, indent=2), flush=True)
    if a.dry_run:
        return
    children = start_children(folder, cards, lambda card, taken: eval_command(a, fleet_id, card, taken))
    monitor_eval(folder, cards, children, a.budget, per_model)


def collect(fleet_id, dest):
    """Training results of a fleet -> dest/<arm>_s<seed>/{best.ckpt,config.yaml}, the layout eval_j1 reads."""
    folder = OUT / f"fleet_{fleet_id}"
    plan = json.loads((folder / "plan.json").read_text())
    want = {f"{plan.get('stage', 'J1')}_{r.replace(':', '_s')}": r for card in plan["cards"] for r in card}
    got = {}
    for i in range(len(plan["cards"])):
        out = child_out(folder / f"card{i}.log")
        if out is None or not (out / "result.tar.gz").exists():
            continue
        with tarfile.open(out / "result.tar.gz") as archive:
            for member in archive.getmembers():
                parts = Path(member.name).parts
                if len(parts) == 3 and parts[0] == "checkpoints" and parts[2] in ("best.ckpt", "config.yaml"):
                    key = next((k for k in want if parts[1].endswith(k)), None)
                    if key:
                        arm, seed = want[key].split(":")
                        target = Path(dest) / f"{arm}_s{seed}" / parts[2]
                        target.parent.mkdir(parents=True, exist_ok=True)
                        with archive.extractfile(member) as src:
                            target.write_bytes(src.read())
                        got.setdefault(want[key], set()).add(parts[2])
    complete = sorted(r for r, names in got.items() if names == {"best.ckpt", "config.yaml"})
    missing = sorted(set(want.values()) - set(complete))
    print(f"{len(complete)} points complets, {len(missing)} manquants : {missing}")
    return complete, missing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="cmd", required=True)
    launch = commands.add_parser("go")
    launch.add_argument("--cards", type=int, required=True)
    launch.add_argument("--gpu", required=True)
    launch.add_argument("--runs", required=True)
    launch.add_argument("--k", type=int, required=True)
    launch.add_argument("--hours", type=float, required=True)
    launch.add_argument("--budget", type=float, required=True)
    launch.add_argument("--dry-run", action="store_true")
    launch.add_argument("--max-cost-card", type=float, default=None, help="worst case accepted per card (default budget / cards)")
    launch.add_argument("--extra", nargs="*", default=[])
    launch.add_argument("--stage", default="J1", help="J1 (weak pendulum) or J1b (varied data, J1-bis)")
    launch.add_argument("--ignore-instance", type=int, nargs="*", default=[], help="another thread's instance to leave alone")
    ev = commands.add_parser("eval")
    ev.add_argument("--cards", type=int, required=True)
    ev.add_argument("--gpu", required=True)
    ev.add_argument("--models", required=True, help="J1 or arm:seed,...")
    ev.add_argument("--ckpts", required=True)
    ev.add_argument("--hours", type=float, required=True)
    ev.add_argument("--budget", type=float, required=True)
    ev.add_argument("--levels-lam", default="0.1")
    ev.add_argument("--only", default="")
    ev.add_argument("--data", default="weak_pendulum.h5", help="training set of the models (J1-bis: weak_pendulum_varie.h5)")
    ev.add_argument("--split", default="split_weak_pendulum_episode_srnn_K80_val.15_seed42.json")
    ev.add_argument("--l-max", type=float, default=1.0, help="rod drawn full size in training (J1-bis V/VK: 1.4)")
    ev.add_argument("--dry-run", action="store_true")
    ev.add_argument("--max-cost-card", type=float, default=None, help="worst case accepted per card (default budget / cards)")
    col = commands.add_parser("collect")
    col.add_argument("--fleet", required=True)
    col.add_argument("--dest", required=True)
    status = commands.add_parser("status")
    status.add_argument("--fleet", required=True)
    a = parser.parse_args()
    if a.cmd == "status":
        print((OUT / f"fleet_{a.fleet}" / "tableau.md").read_text(), end="")
    elif a.cmd == "collect":
        raise SystemExit(1 if collect(a.fleet, a.dest)[1] else 0)
    else:
        try:
            go(a) if a.cmd == "go" else go_eval(a)
        except (ValueError, KeyError) as exc:
            parser.error(str(exc))


if __name__ == "__main__":
    main()
