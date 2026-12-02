"""The job that runs INSIDE a RunPod pod: k trainings side by side, a divergence watchdog, a hard deadline, results
packed for the Mac, and the pod stopped or deleted at the end so that nothing is paid for after the work.

    python -m least_action_wm.run.pod_job            # reads the job from $LAWM_JOB (JSON), see `Job`

Everything lives under `home` (default /workspace/home): on RunPod the volume disk survives a *stop* (the container
disk does not), so a pod that stops itself without having delivered its results can still be read later.
The pure decisions (`diverged`, `expired`, `exit_action`) are tested both ways in tests/test_pod_job.py; the I/O
around them is exercised by the cents-sized trial on a real pod. No secret is read or written here: the pod-scoped
RUNPOD_API_KEY that RunPod injects is used only by `runpodctl pod stop|delete` on this very pod.
"""
from __future__ import annotations

import json
import math
import os
import re
import subprocess
import tarfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from least_action_wm.run.train import RUNS, Run, train

ANSI = re.compile(r"\x1b\[[0-9;]*m")
VAL = re.compile(r"validate/pred_loss\s*\|\s*(\S+)")  # LeHami's end-of-epoch table: once per epoch, "_epoch" excluded


def val_losses(log_text: str) -> list[float]:
    """The validation prediction loss of each finished epoch, in order (nan / inf kept as such)."""
    out = []
    for m in VAL.finditer(ANSI.sub("", log_text)):
        try:
            out.append(float(m.group(1)))
        except ValueError:
            continue
    return out


def trained_val_losses(log_text: str) -> list[float]:
    """Validation losses of the trained epochs: the first table of a launch is Lightning's sanity check on the
    untrained model (18/11: its loss is the lowest of the run, collapsed latents at init), never a baseline."""
    return val_losses(log_text)[1:]


def diverged(losses: list[float], *, warmup: int = 3, factor: float = 20.0) -> str | None:
    """Why a run should be cut now, or None. Cut when a loss is not a finite number, or when, once `warmup` epochs
    are past, the latest validation loss is more than `factor` times the best one seen so far (a blow-up, not the
    ordinary noise of a validation curve). The 20x factor was confirmed by Captain on 2026-11-17."""
    for i, v in enumerate(losses):
        if not math.isfinite(v):
            return f"non-finite validation loss at epoch {i}"
    if len(losses) > warmup:
        best = min(losses[:-1])
        if best > 0 and losses[-1] > factor * best:
            return f"validation loss {losses[-1]:.4g} > {factor:g} x best {best:.4g}"
    return None


def expired(started: float, now: float, hours: float) -> bool:
    return now - started >= hours * 3600


RUNPODCTL = os.environ.get("RUNPODCTL", "runpodctl")  # the pinned 3.1.1 set by the boot script


def exit_action(delivered: bool) -> str:
    """Delete the pod only once the results have reached the Mac; otherwise stop it, which keeps /workspace."""
    return "delete" if delivered else "stop"


@dataclass
class Job:
    stage: str = "J1"
    runs: list[str] = field(default_factory=list)  # "arm:seed", e.g. "b3f:0"
    k: int = 3  # trainings side by side on the one card
    hours: float = 2.0  # hard deadline for the whole job
    extra: list[str] = field(default_factory=list)  # Hydra overrides (tests only; J1 keeps LeHami's configuration)
    home: str = "/workspace/home"
    out_code: str = ""  # one-time code of `runpodctl send` for the results (chosen by the Mac)
    send_wait_min: float = 30.0
    bench: dict | None = None  # {"arm": "b3f", "ks": [1, 2, 4], "steps": 200}: measure speed and GPU use, train nothing
    devis: dict | None = None  # {"ks": [1, 4], "reps": 2}: planners' timings, k processes at once (run/devis_k.py)
    eval: dict | None = None  # {"models": "a0q:0,b0s:1", "levels_lam": "0.1", "only": ""}: J1's evaluation (run/eval_j1.py)

    @classmethod
    def from_env(cls, env=os.environ):
        return cls(**json.loads(env["LAWM_JOB"]))

    def to_runs(self) -> list[Run]:
        want = {tuple(r.split(":")) for r in self.runs}
        known = {(r.arm, str(r.seed)): r for r in RUNS[self.stage]}
        runs = [known.get(w) or Run(self.stage, w[0], int(w[1])) for w in sorted(want)]  # seeds >= 100: bench/trial
        return runs


def kill_run(key: str):
    """Stop the LeHami process of one run (identified by its run_suffix on the command line)."""
    subprocess.run(["pkill", "-f", f"run_suffix=_{key}"], check=False)


def watch(job: Job, home: Path, started: float, stop: threading.Event, verdicts: dict, poll=30.0):
    """Every `poll` s: cut a diverging run, and everything when the deadline passes."""
    while not stop.wait(poll):
        if (home / "STOP_ALL").exists():
            verdicts["_stop_all"] = "killed by the Mac"
            for r in job.to_runs():
                kill_run(r.key)
            return
        if expired(started, time.time(), job.hours):
            verdicts["_deadline"] = f"deadline of {job.hours} h"
            for r in job.to_runs():
                kill_run(r.key)
            return
        for r in job.to_runs():
            marker = home / f"KILL_{r.key}"
            if r.key not in verdicts and marker.exists():
                lines = marker.read_text(errors="replace").splitlines()
                verdicts[r.key] = "killed by the Mac: " + (lines[0] if lines else "")
                kill_run(r.key)
            log = home / "logs" / f"{r.key}.log"
            if r.key in verdicts or not log.exists():
                continue
            why = diverged(trained_val_losses(log.read_text(errors="replace").rsplit("=== launch", 1)[-1]))
            if why:
                verdicts[r.key] = why
                kill_run(r.key)


def pack(home: Path, dest: Path, verdicts: dict, results: dict) -> Path:
    """Everything the analysis will ask for, in one archive: checkpoints (best, last, config, done, environment),
    every run's log, the Manager caches without their (large, redundant) checkpoints, and a manifest."""
    for extra in ("bench.json", "devis_k.json"):
        if (home / extra).exists():
            results[extra] = "included"
    manifest = home / "job_result.json"
    manifest.write_text(json.dumps({"results": results, "verdicts": verdicts}, indent=1))
    with tarfile.open(dest, "w:gz") as tar:
        tar.add(manifest, arcname="job_result.json")
        for name in ("bench.json", "devis_k.json", "boot.log", "boot_times.txt"):  # boot.*: where the pod's time went (install...)
            if (home / name).exists():
                tar.add(home / name, arcname=name)
        for sub in ("checkpoints", "logs", "logs_bench", "devis", "eval_j1"):  # devis: each timing process's grid and log  # logs_bench: why a bench run failed, if one did
            if (home / sub).exists():
                tar.add(home / sub, arcname=sub)
        if (home / "spt").exists():
            tar.add(home / "spt", arcname="spt", filter=lambda ti: None if ti.name.endswith(".ckpt") else ti)
    return dest


def deliver(archive: Path, code: str, wait_min: float) -> bool:
    """`runpodctl send` blocks until the Mac has received the archive: True only if it did, within `wait_min`."""
    if not code:
        return False
    try:
        r = subprocess.run([RUNPODCTL, "send", "--code", code, str(archive)], timeout=wait_min * 60, check=False)
        return r.returncode == 0
    except subprocess.TimeoutExpired:
        return False


def end_pod(action: str):
    pod = os.environ.get("RUNPOD_POD_ID")
    if pod:
        subprocess.run([RUNPODCTL, "pod", action, pod], check=False)


def main():
    job = Job.from_env()
    home, started = Path(job.home), time.time()
    for d in ("checkpoints", "logs", "datasets"):
        (home / d).mkdir(parents=True, exist_ok=True)
    runs, verdicts, results = job.to_runs(), {}, {}
    if job.bench:  # the cents-sized trial: same measure as the Modal bench (run/bench.py), on this card
        from least_action_wm.run.bench import run_k
        res = [run_k(home, job.bench["arm"], int(k), int(job.bench["steps"])) for k in job.bench["ks"]]
        (home / "bench.json").write_text(json.dumps(res, indent=1))
        runs = []
    stop = threading.Event()
    threading.Thread(target=watch, args=(job, home, started, stop, verdicts), daemon=True).start()

    def one(run: Run):
        try:
            if (home / "STOP_ALL").exists() or (home / f"KILL_{run.key}").exists():
                results[run.key] = "FAILED: killed by the Mac"
                return
            results[run.key] = str(train(run, home, device="gpu", extra=job.extra))
        except Exception as e:  # noqa: BLE001 - a cut or failed run must not stop the others
            results[run.key] = f"FAILED: {type(e).__name__}: {str(e)[:200]}"

    with ThreadPoolExecutor(max_workers=max(1, job.k)) as ex:
        list(ex.map(one, runs))
    stop.set()
    delivered = deliver(pack(home, home / "result.tar.gz", verdicts, results), job.out_code, job.send_wait_min)
    print("delivered" if delivered else "NOT delivered: stopping the pod, results kept on /workspace", flush=True)
    end_pod(exit_action(delivered))


if __name__ == "__main__":
    main()
