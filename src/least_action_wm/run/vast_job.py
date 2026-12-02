"""Train inside Vast; retain results until the Mac explicitly acknowledges retrieval."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from least_action_wm.run.pod_job import Job, Run, diverged, expired, kill_run, pack, train, watch
from least_action_wm.run.train import ROOT
from least_action_wm.run.vast import api


def exit_action(fetched: bool) -> str:
    return "destroy" if fetched else "stop"


def end_instance(action):
    # Injected per-instance credentials can stop/destroy this instance:
    # https://docs.vast.ai/guides/instances/docker-environment.md#using-the-cli-from-inside-an-instance
    # REST PUT state / DELETE: https://github.com/vast-ai/vast-python/blob/master/vast.py
    instance, key = os.environ.get("CONTAINER_ID"), os.environ.get("CONTAINER_API_KEY")
    if not instance or not key:
        print("Instance credentials missing; Mac must finish lifecycle", flush=True)
        return False
    try:
        api("DELETE" if action == "destroy" else "PUT", f"/instances/{int(instance)}/", key,
            None if action == "destroy" else {"state": "stopped"})
        return True
    except (RuntimeError, ValueError):
        print("Instance lifecycle request failed; Mac must finish lifecycle", flush=True)
        return False


def eval_command(job, home: Path) -> list[str]:
    e = job.eval
    cmd = [sys.executable, "-m", "least_action_wm.run.eval_j1", "--ckpts", str(ROOT / "eval_ckpts"),
           "--out", str(home / "eval_j1"), "--models", e["models"],
           "--data", str(home / "datasets" / e.get("data", "weak_pendulum.h5")),  # moved there by vast_boot.sh
           "--split", str(ROOT / "configs" / e.get("split", "split_weak_pendulum_episode_srnn_K80_val.15_seed42.json")),
           "--levels-lam", str(e.get("levels_lam", "0.1")), "--l-max", str(e.get("l_max", 1.0))]
    return cmd + (["--only", e["only"]] if e.get("only") else [])


def run_eval(job, home: Path, started: float, verdicts: dict, poll=10.0) -> str:
    """J1's evaluation in a child process, its output in logs/eval.log (copied live to the Mac); STOP_ALL or the
    deadline end it (conditions already written stay: eval_j1 skips them on a restart)."""
    (home / "eval_j1").mkdir(exist_ok=True)
    with (home / "logs" / "eval.log").open("a") as log:
        proc = subprocess.Popen(eval_command(job, home), cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        while proc.poll() is None:
            if (home / "STOP_ALL").exists() or expired(started, time.time(), job.hours):
                verdicts["_eval"] = "STOP_ALL" if (home / "STOP_ALL").exists() else f"deadline of {job.hours} h"
                proc.terminate()
                try:
                    proc.wait(60)
                except subprocess.TimeoutExpired:
                    proc.kill()
                break
            time.sleep(poll)
    return f"returncode {proc.wait()}"


def main():
    job = Job.from_env()
    home, started = Path(job.home), time.time()
    for name in ("checkpoints", "logs", "datasets"):
        (home / name).mkdir(parents=True, exist_ok=True)
    for name in ("DONE", "FETCHED"):
        (home / name).unlink(missing_ok=True)
    stop, verdicts, results = threading.Event(), {}, {}
    threading.Thread(target=watch, args=(job, home, started, stop, verdicts), daemon=True).start()

    def one(run: Run):
        try:
            if (home / "STOP_ALL").exists() or (home / f"KILL_{run.key}").exists():
                results[run.key] = "FAILED: killed by the Mac"
                return
            results[run.key] = str(train(run, home, device="gpu", extra=job.extra))
        except Exception as exc:
            results[run.key] = f"FAILED: {type(exc).__name__}: {str(exc)[:200]}"

    try:
        if job.bench:
            from least_action_wm.run.bench import run_k
            res = [run_k(home, job.bench["arm"], int(k), int(job.bench["steps"])) for k in job.bench["ks"]]
            (home / "bench.json").write_text(json.dumps(res, indent=1))
        if job.devis:  # after the bench, never at the same time: each would slow the other down
            from least_action_wm.run import devis_k
            (home / "devis").mkdir(exist_ok=True)
            res = devis_k.run_k(ROOT / "devis_ckpts", home / "devis", [int(k) for k in job.devis["ks"]],
                                int(job.devis.get("reps", 2)))
            (home / "devis_k.json").write_text(json.dumps(res, indent=1))
        if job.eval:
            results["eval"] = run_eval(job, home, started, verdicts)
        if not (job.bench or job.devis or job.eval):
            with ThreadPoolExecutor(max_workers=max(1, job.k)) as pool:
                list(pool.map(one, job.to_runs()))
    except Exception as exc:
        verdicts["_job"] = f"FAILED: {type(exc).__name__}: {str(exc)[:200]}"
    finally:
        stop.set()
    pack(home, home / "result.tar.gz", verdicts, results)
    (home / "DONE").touch()
    until = time.monotonic() + float(os.environ.get("LAWM_FETCH_WAIT_MIN", "30")) * 60
    while not (home / "FETCHED").exists() and time.monotonic() < until:
        time.sleep(5)
    end_instance(exit_action((home / "FETCHED").exists()))


if __name__ == "__main__":
    main()
