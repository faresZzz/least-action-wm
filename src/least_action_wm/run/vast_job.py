"""Train inside Vast; retain results until the Mac explicitly acknowledges retrieval."""
from __future__ import annotations

import json
import os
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
        if not (job.bench or job.devis):
            with ThreadPoolExecutor(max_workers=max(1, job.k)) as pool:
                list(pool.map(one, job.to_runs()))
    except Exception as exc:
        verdicts["_job"] = f"FAILED: {type(exc).__name__}: {str(exc)[:200]}"
    finally:
        stop.set()
    pack(home, home / "result.tar.gz", verdicts, results)
    (home / "DONE").touch()
    until = time.monotonic() + float(os.environ.get("SLD_FETCH_WAIT_MIN", "30")) * 60
    while not (home / "FETCHED").exists() and time.monotonic() < until:
        time.sleep(5)
    end_instance(exit_action((home / "FETCHED").exists()))


if __name__ == "__main__":
    main()
