"""Mac side of RunPod: the create request, the pods left, the key file, the cost (rule 31: each check also fails on a
deliberately wrong version)."""
import base64
import json
import math
import os

import pytest

from least_action_wm.run import runpod as rp


def test_create_body_carries_the_job_and_the_boot_script_but_no_key():
    b = rp.create_body({"LAWM_JOB": "{}"}, gpu="NVIDIA GeForce RTX 4090", cloud="COMMUNITY", disk_gb=40, min_vcpu=16,
                       min_ram_gb=48, name="t", boot="echo hi")
    assert b["gpu"] == {"id": "NVIDIA GeForce RTX 4090", "count": 1, "minVcpuCountPerGpu": 16, "minRamPerGpu": 48,
                        "minCudaVersion": "13.0"}
    assert b["cloud"] == "COMMUNITY" and b["disk"] == 40 and "22/tcp" in b["ports"]
    assert base64.b64decode(b["env"]["LAWM_BOOT"]).decode() == "echo hi"
    assert "RUNPOD_API_KEY" not in json.dumps(b) and "Bearer" not in json.dumps(b)  # nothing secret in the request body
    leaky = rp.create_body({"LAWM_JOB": "{}", "RUNPOD_API_KEY": "k"}, gpu="g", cloud="COMMUNITY", disk_gb=1, min_vcpu=1,
                           min_ram_gb=1, name="t", boot="x")
    assert "RUNPOD_API_KEY" in json.dumps(leaky)  # the guard above does catch a body that carries a key


LISTING = [{"id": "a", "desiredStatus": "RUNNING"}, {"id": "b", "desiredStatus": "EXITED"},
           {"id": "c", "desiredStatus": "TERMINATED"}]


def left_ok(fn):  # an exited pod still owns a paid volume disk: it must be reported, a terminated one must not
    return [p["id"] for p in fn(LISTING)] == ["a", "b"] and fn({"pods": []}) == [] and fn([]) == []


def test_pods_left_counts_stopped_pods_and_ignores_terminated():
    assert left_ok(rp.pods_left)
    assert not left_ok(lambda l: [p for p in l if p["desiredStatus"] == "RUNNING"])  # mutant: forgets stopped pods


def test_read_key_refuses_a_key_file_others_can_read(tmp_path):
    f = tmp_path / "k"
    f.write_text("secret-value\n")
    os.chmod(f, 0o600)
    assert rp.read_key(f) == "secret-value"
    os.chmod(f, 0o644)
    with pytest.raises(PermissionError) as e:
        rp.read_key(f)
    assert "secret-value" not in str(e.value)  # the refusal never shows the key


def cost_ok(fn):
    return fn(0.5, 0.34) == pytest.approx(0.17) and fn(1.0, 0.34, disk_gb=73, hours_disk=10.0) == pytest.approx(0.44)


def test_cost_is_per_second_compute_plus_disk():
    assert cost_ok(rp.cost)
    assert not cost_ok(lambda h, r, disk_gb=0, hours_disk=0.0: math.ceil(h) * r)  # mutant: whole hours billed


def test_one_time_codes_differ_from_their_first_characters():
    def ok(make):  # the bundle code and the results code of one launch must not share croc's room (first characters)
        codes = [make() for _ in range(200)]
        return len(set(codes)) == 200 and len({c[:5] for c in codes}) > 190 and all(len(c) >= 16 for c in codes)
    assert ok(rp.one_time_code)
    import secrets
    assert not ok(lambda: "lawm-" + secrets.token_hex(6))  # broken: the 17/11 codes, all in one room


SEND_OUT = "sending 'lawm_bundle.tar.gz' (218.7 MB)\ncode is: lawm-5c3084525f90-7\non the other computer run\n"


def test_printed_code_keeps_the_relay_index():
    assert rp.printed_code(SEND_OUT) == "lawm-5c3084525f90-7"
    assert rp.printed_code("connecting...") is None  # not printed yet: wait, do not guess
    stripped = lambda t: rp.printed_code(t).rsplit("-", 1)[0]  # broken: the phrase alone (what failed on 17/11)
    assert stripped(SEND_OUT) != "lawm-5c3084525f90-7"


def test_receive_any_finds_the_index_the_sender_picked():
    tried = []
    ok = lambda code: tried.append(code) or code == "lawm-x-7"
    assert rp.receive_any("lawm-x", ok) == "lawm-x-7" and tried[-1] == "lawm-x-7" and len(tried) == 8
    assert rp.receive_any("lawm-x", lambda c: False) is None  # nobody sending: gives up, does not loop forever
    phrase_only = lambda phrase, run: phrase if run(phrase) else None  # broken: the code without its index
    assert phrase_only("lawm-x", ok) is None


def test_the_host_driver_must_run_the_locked_torch():
    """uv.lock's torch is built for CUDA 13: a body without a CUDA floor could land on a host whose driver is older."""
    import re
    from pathlib import Path
    lock = (Path(__file__).resolve().parents[1] / "uv.lock").read_text()
    cuda_major = int(re.search(r'name = "nvidia-cuda-runtime"\nversion = "(\d+)\.', lock).group(1))
    floor = lambda body: int(body["gpu"].get("minCudaVersion", "0.0").split(".")[0])
    b = rp.create_body({}, gpu="g", cloud="COMMUNITY", disk_gb=1, min_vcpu=1, min_ram_gb=1, name="t", boot="x")
    assert floor(b) >= cuda_major
    old = dict(b, gpu={k: v for k, v in b["gpu"].items() if k != "minCudaVersion"})  # broken: no floor (17/11 launcher)
    assert not floor(old) >= cuda_major


def test_a_pod_that_never_starts_is_given_up_after_the_limit():
    assert rp.never_started("initializing", 1201) and rp.never_started(None, 5000)  # 17/11: 33 min "initializing"
    assert not rp.never_started("running", 5000) and not rp.never_started("initializing", 600)
    broken = lambda status, waited: status is None  # broken: only a missing status counts as stuck
    assert not broken("initializing", 1201)  # it would have kept paying for the 17/11 host


def _host_check_code():
    from pathlib import Path
    boot = (Path(__file__).resolve().parents[1] / "scripts" / "runpod_boot.sh").read_text()
    start = boot.index("HOST CHECK FAILED")
    body = boot[boot.index("\n", start) + 1:]
    return body[:body.index("\nPY\n")]


def _run_host_check(init=0, version=13020, ctx=0, alloc=0):
    """Runs the boot script's host check against a fake libcuda; returns its exit code."""
    import ctypes as real
    import types

    class FakeCuda:
        def cuInit(self, flags): return init
        def cuDriverGetVersion(self, ref): ref._obj.value = version; return 0
        def cuDeviceGet(self, ref, i): return 0
        def cuCtxCreate_v2(self, ref, flags, dev): return ctx
        def cuMemAlloc_v2(self, ref, size): return alloc
    fake = types.SimpleNamespace(CDLL=lambda name: FakeCuda(), c_int=real.c_int, c_void_p=real.c_void_p,
                                 c_size_t=real.c_size_t, byref=real.byref)
    code = _host_check_code().replace("import ctypes, sys", "import sys")
    try:
        exec(code, {"ctypes": fake, "__name__": "__main__"})
    except SystemExit as e:
        return e.code
    return None


def test_host_check_refuses_old_drivers_and_broken_cards():
    assert _run_host_check() == 0                       # CUDA 13.2 driver, card answers: install goes on
    assert _run_host_check(version=12080) == 1          # CUDA 12.8 driver: our torch (CUDA 13) cannot run
    assert _run_host_check(init=999) == 1               # "CUDA unknown error" at init (the 17/11 4090 host)
    assert _run_host_check(ctx=2) == 1 and _run_host_check(alloc=2) == 1  # card visible but unusable
    weak = _host_check_code().replace("v.value >= 13000", "v.value >= 12000")  # broken: old floor
    assert "12000" in weak and "13000" in _host_check_code()
