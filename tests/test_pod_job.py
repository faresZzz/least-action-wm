"""Pod job decisions: each check passes on the real code and fails on a deliberately wrong version (rule 31)."""
import json
import math
import re
import tarfile

from least_action_wm.run import pod_job as pj

TABLE = "|  \x1b[0;34;40mvalidate/pred_loss\x1b[0m  |  \x1b[0;32;40m{v}\x1b[0m  |\n|  validate/pred_loss_epoch  |  {v}  |\n"


def log_of(values):
    return "".join(TABLE.format(v=v) for v in values)


NAN = float("nan")


def val_ok(fn):
    return (fn(log_of([0.5, 0.25, 0.1])) == [0.5, 0.25, 0.1] and fn("no table") == [] and math.isnan(fn(log_of([0.5, NAN]))[1]))


def diverged_ok(fn):
    healthy = fn([0.5, 0.4, 0.3, 0.28, 0.27]) is None and fn([0.5, 0.4, 0.5, 0.3, 0.35]) is None  # noise is not a verdict
    cuts = (fn([0.5, 0.4, NAN]) is not None and fn([0.5, float("inf")]) is not None
            and fn([0.5, 0.4, 0.3, 0.2, 9.0]) is not None)
    warm = fn([0.5, 0.4, 9.0]) is None  # still warming up
    return healthy and cuts and warm


def test_val_losses_reads_the_epoch_table_once_per_epoch():
    assert val_ok(pj.val_losses)

    def counts_every_line(text):  # mutant: also reads the "_epoch" twin line, so every epoch appears twice
        return [float(m) for m in re.findall(r"validate/pred_loss\w*\s*\|\s*(\S+)", pj.ANSI.sub("", text))]
    assert not val_ok(counts_every_line)


def test_diverged_cuts_blowups_and_nan_but_not_noise():
    assert diverged_ok(pj.diverged)

    def worse_than_previous(losses, **_):  # mutant: cuts on any rise, i.e. on ordinary noise
        return "rise" if any(b > a for a, b in zip(losses, losses[1:])) else None
    assert not diverged_ok(worse_than_previous)

    def ignores_nan(losses, **kw):  # mutant: only the blow-up rule, nan slips through
        return pj.diverged([v for v in losses if math.isfinite(v)], **kw)
    assert not diverged_ok(ignores_nan)


def action_ok(f):
    return f(True) == "delete" and f(False) == "stop"  # never delete what the Mac did not receive


def test_deadline_and_exit_action():
    assert pj.expired(0, 7200, 2.0) and not pj.expired(0, 7199, 2.0)
    assert action_ok(pj.exit_action)
    assert not action_ok(lambda delivered: "delete")  # mutant: always delete, results lost when the send failed


def test_pack_keeps_checkpoints_and_logs_and_drops_spt_ckpts(tmp_path):
    home = tmp_path / "home"
    (home / "checkpoints" / "run").mkdir(parents=True)
    (home / "checkpoints" / "run" / "best.ckpt").write_bytes(b"b")
    (home / "logs").mkdir()
    (home / "logs" / "J1_a0q_s0.log").write_text("log")
    (home / "spt" / "r" / "checkpoints").mkdir(parents=True)
    (home / "spt" / "r" / "checkpoints" / "last.ckpt").write_bytes(b"x")
    (home / "spt" / "r" / "metrics.csv").write_text("m")
    out = pj.pack(home, tmp_path / "r.tar.gz", {"k": "why"}, {"J1_a0q_s0": "ok"})
    names = tarfile.open(out).getnames()
    assert "checkpoints/run/best.ckpt" in names and "logs/J1_a0q_s0.log" in names and "spt/r/metrics.csv" in names
    assert "spt/r/checkpoints/last.ckpt" not in names  # redundant copy of the published last.ckpt
    assert json.loads(tarfile.open(out).extractfile("job_result.json").read())["verdicts"] == {"k": "why"}


def test_job_runs_include_trial_seeds():
    job = pj.Job(stage="J1", runs=["a0q:100", "b3f:0"])
    assert [r.key for r in job.to_runs()] == ["J1_a0q_s100", "J1_b3f_s0"]
    assert pj.Job.from_env({"LAWM_JOB": json.dumps({"stage": "J1", "runs": ["a0q:0"], "k": 2})}).k == 2


def test_bench_job_is_read_from_the_environment_and_its_file_is_packed(tmp_path):
    job = pj.Job.from_env({"LAWM_JOB": json.dumps({"stage": "J1", "bench": {"arm": "b3f", "ks": [1, 2], "steps": 50}})})
    assert job.bench["ks"] == [1, 2] and job.runs == []
    home = tmp_path / "h"
    home.mkdir()
    (home / "bench.json").write_text("[]")
    (home / "logs_bench").mkdir()
    (home / "logs_bench" / "k1_0.log").write_text("step 50/200 (9.0 it/s)")
    names = tarfile.open(pj.pack(home, tmp_path / "r.tgz", {}, {})).getnames()
    assert "bench.json" in names  # the measure must come back with the results
    assert "logs_bench/k1_0.log" in names  # and the bench logs, to read a failed bench run
    (home / "boot_times.txt").write_text("1 boot\n")
    assert "boot_times.txt" in tarfile.open(pj.pack(home, tmp_path / "r3.tgz", {}, {})).getnames()  # install timing
    (home / "bench.json").unlink()
    assert "bench.json" not in tarfile.open(pj.pack(home, tmp_path / "r2.tgz", {}, {})).getnames()  # absent: not invented


def test_watch_honors_mac_kill_and_stop_files(tmp_path, monkeypatch):
    class Poll:
        def __init__(self):
            self.count = 0

        def wait(self, _):
            self.count += 1
            return self.count > 2

    def ok(fn):
        home = tmp_path
        job = pj.Job(runs=["a0q:0", "b3f:1"])
        marker = home / "KILL_J1_a0q_s0"
        marker.write_text("outlier\nextra detail\n")
        kills, verdicts = [], {}
        monkeypatch.setattr(pj, "kill_run", kills.append)
        fn(job, home, pj.time.time(), Poll(), verdicts, poll=0)
        one = kills == ["J1_a0q_s0"] and verdicts == {"J1_a0q_s0": "killed by the Mac: outlier"}
        marker.unlink()
        (home / "STOP_ALL").touch()
        kills.clear()
        verdicts.clear()
        fn(job, home, pj.time.time(), Poll(), verdicts, poll=0)
        all_runs = kills == ["J1_a0q_s0", "J1_b3f_s1"] and "_stop_all" in verdicts
        (home / "STOP_ALL").unlink()
        return one and all_runs

    def only_with_logs(job, home, started, stop, verdicts, poll=0):
        # Mutant: new kill files are checked only after a training log exists.
        if not (home / "logs").exists():
            return
        pj.watch(job, home, started, stop, verdicts, poll)

    def ignores_stop_all(job, home, started, stop, verdicts, poll=0):
        marker = home / "STOP_ALL"
        existed = marker.exists()
        if existed:
            marker.unlink()
        pj.watch(job, home, started, stop, verdicts, poll)
        if existed:
            marker.touch()

    assert ok(pj.watch)
    assert not ok(only_with_logs)
    assert not ok(ignores_stop_all)
