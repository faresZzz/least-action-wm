"""Offline checks: each contract also rejects an intentionally wrong implementation."""
import importlib.util
import io
import json
from pathlib import Path
import urllib.error

import pytest

from least_action_wm.run import vast as v
from least_action_wm.run import vast_job as job

OFFER = dict(id=1, dph_base=.1467, storage_cost=.8667, inet_down_cost=.015625,
             inet_up_cost=.016927, duration=14 * 3600)
ROOT = Path(__file__).resolve().parents[1]


def test_full_cost_includes_disk_and_both_transfer_directions():
    def ok(fn):
        # The requested numbers yield .2138844, not .224: keep the explicit arithmetic.
        return (fn(OFFER, 40, 15, 12) == pytest.approx(.2138844109589041)
                and fn(OFFER, 0, 0, 12) == pytest.approx(.1467)
                and fn(OFFER, 40, 15, 6) > fn(OFFER, 40, 15, 12))
    assert ok(v.full_cost_per_hour)
    assert not ok(lambda o, d, g, h: o["dph_base"])
    assert not ok(lambda o, d, g, h: o["dph_base"] + o["storage_cost"] * d / 730)


def test_rank_uses_complete_cost_and_duration_in_seconds():
    cheap_display = dict(OFFER, id=1, dph_base=.10, storage_cost=5)
    cheap_full = dict(OFFER, id=2, dph_base=.16, storage_cost=.1)
    short = dict(OFFER, id=3, dph_base=.01, duration=13 * 3600 - 1)
    edge = dict(cheap_full, id=4, duration=13 * 3600)
    offers = [cheap_display, cheap_full, short, edge]

    def ok(fn):
        return ([o["id"] for o in fn(offers, 40, 15, 12, 13)] == [2, 4, 1]
                and fn([edge], 40, 15, 12, 14) == [] and offers[0] == cheap_display)
    assert ok(v.rank_offers)
    assert not ok(lambda offers, *args: sorted(offers, key=lambda o: o["dph_base"]))


def test_instances_left_keeps_stopped_and_unknown():
    rows = [{"id": n, "actual_status": status} for n, status in enumerate(
        ["running", "stopped", "offline", "loading", "destroyed", None])]

    def ok(fn):
        return ([r["id"] for r in fn(rows)] == [0, 1, 2, 3, 5]
                and fn({"instances": []}) == [] and fn({"instances": rows}) == fn(rows))
    assert ok(v.instances_left)
    assert not ok(lambda rows: [r for r in rows if r.get("actual_status") == "running"])


def test_never_started_obeys_boundary_and_running_exception():
    def ok(fn):
        return (fn("loading", 1200) and fn(None, 1201) and not fn("running", 5000)
                and not fn("loading", 1199) and fn("loading", 10, 10))
    assert ok(v.never_started)
    assert not ok(lambda status, waited, limit=1200: status is None)


def test_stopped_before_start_gives_up_early_only_when_vast_stopped_it():
    seen = {"actual_status": "created", "intended_status": "stopped"}

    def ok(fn):
        return (fn(seen, None, 200) and not fn(seen, None, 100)
                and not fn(dict(seen, intended_status="running"), None, 900)
                and not fn(dict(seen, actual_status="running"), 1.0, 900))
    assert ok(v.stopped_before_start)
    assert not ok(lambda i, r, w, grace_s=180: w >= grace_s)  # mutant: gives up on any slow start


def test_exit_action_never_destroys_unfetched_data():
    def ok(fn):
        return fn(True) == "destroy" and fn(False) == "stop"
    assert ok(job.exit_action)
    assert not ok(lambda fetched: "destroy")
    assert not ok(lambda fetched: "stop")


def test_read_key_is_private_and_never_prints(tmp_path, capsys):
    path = tmp_path / "key"
    path.write_text("test-secret-only\n")
    path.chmod(0o600)

    def ok(fn):
        capsys.readouterr()
        result = fn(path)
        output = capsys.readouterr()
        return result == "test-secret-only" and "test-secret-only" not in output.out + output.err
    assert ok(v.read_key)

    def leaky(path):
        value = path.read_text().strip()
        print(value)
        return value
    assert not ok(leaky)
    path.chmod(0o644)

    def refuses(fn):
        try:
            fn(path)
        except PermissionError as exc:
            return "test-secret-only" not in str(exc)
        return False
    assert refuses(v.read_key)
    assert not refuses(lambda path: path.read_text().strip())


def test_search_query_keeps_cuda_cpu_memory_and_market_filters():
    def ok(fn):
        q = fn(min_cuda=13.2, min_vcpu=24, min_ram_gb=48, min_vram_gb=12, gpu_names=["RTX 3090"])
        return (q.get("cuda_max_good") == {"gte": 13.2} and q.get("cpu_cores_effective") == {"gte": 24}
                and q.get("cpu_ram") == {"gte": 48000} and q.get("gpu_ram") == {"gte": 12000}
                and q.get("type") == "on-demand" and q.get("rentable") == {"eq": True}
                and q.get("verified") == {"eq": True} and q.get("num_gpus") == {"eq": 1}
                and q.get("reliability") == {"gte": .99} and q.get("inet_down") == {"gte": 500}
                and q.get("inet_up") == {"gte": 200}
                and q.get("cpu_ghz") == {"gte": 4.0}
                and q.get("direct_port_count") == {"gte": 1} and q.get("gpu_name") == {"in": ["RTX 3090"]})
    assert ok(v.search_query)
    assert not ok(lambda **kw: {k: val for k, val in v.search_query(**kw).items() if k != "cuda_max_good"})
    assert not ok(lambda **kw: dict(v.search_query(**kw), cpu_cores_effective={"gte": 1}))
    assert not ok(lambda **kw: dict(v.search_query(**kw), reliability={"gte": .98}))  # Captain's 99 %+ rule
    assert not ok(lambda **kw: {k: x for k, x in v.search_query(**kw).items() if k != "cpu_ghz"})  # fast-core rule


def test_worst_cost_includes_margin_without_doubling_traffic():
    def ok(fn):
        return fn(OFFER, 12, 40, 15) == pytest.approx(
            (.1467 + .8667 * 40 / 730) * 13 + .015625 * 13.5 + .016927 * 1.5)
    assert ok(v.worst_cost)
    assert not ok(lambda o, h, d, g: v.full_cost_per_hour(o, d, g, h) * h)


def test_ssh_address_uses_external_port_then_proxy():
    direct = dict(public_ipaddr="192.0.2.1", ports={"22/tcp": [{"HostPort": "32001"}]},
                  ssh_host="proxy.vast.ai", ssh_port=31000)

    def ok(fn):
        return (fn(direct) == ("192.0.2.1", 32001)
                and fn(dict(ssh_host="proxy.vast.ai", ssh_port=31000)) == ("proxy.vast.ai", 31000)
                and fn({}) is None)
    assert ok(v.ssh_address)
    assert not ok(lambda row: (row.get("public_ipaddr"), 22))


def test_ssh_addresses_try_direct_then_proxy():
    inst = {"public_ipaddr": "1.2.3.4", "ports": {"22/tcp": [{"HostPort": "50068"}]},
            "ssh_host": "ssh1.vast.ai", "ssh_port": 39602}

    def ok(fn):
        return (fn(inst) == [("1.2.3.4", 50068), ("ssh1.vast.ai", 39602)]
                and fn({"ssh_host": "ssh1.vast.ai", "ssh_port": "39602"}) == [("ssh1.vast.ai", 39602)]
                and fn({}) == [])
    assert ok(v.ssh_addresses)
    assert not ok(lambda i: [v.ssh_address(i)] if v.ssh_address(i) else [])  # mutant: direct only (17/11 failure)


def test_api_never_echoes_http_error_secrets(monkeypatch):
    def fail(*args, **kwargs):
        raise urllib.error.HTTPError("https://example.invalid", 403, "secret-value", {},
                                     io.BytesIO(b"secret-value"))
    monkeypatch.setattr(v.urllib.request, "urlopen", fail)

    def safe(fn):
        try:
            fn("GET", "/instances/", "secret-value")
        except RuntimeError as exc:
            return "secret-value" not in str(exc) and "403" in str(exc)
        return False
    assert safe(v.api)

    def leaky(*args):
        raise RuntimeError("403 secret-value")
    assert not safe(leaky)


def test_api_shows_vast_reason_but_redacts_the_key(monkeypatch):
    body = b'{"success": false, "error": "invalid_args", "msg": "bad header secret-value"}'

    def fail(*args, **kwargs):
        raise urllib.error.HTTPError("https://example.invalid", 400, "x", {}, io.BytesIO(body))
    monkeypatch.setattr(v.urllib.request, "urlopen", fail)

    def ok(fn):
        try:
            fn("PUT", "/asks/1/", "secret-value", {})
        except RuntimeError as exc:
            return "invalid_args" in str(exc) and "secret-value" not in str(exc)
        return False
    assert ok(v.api)

    def unredacted(*args):  # mutant: shows Vast's message as is
        raise RuntimeError("Vast HTTP 400 (invalid_args bad header secret-value)")
    assert not ok(unredacted)


def test_vanished_offer_is_retryable(monkeypatch):
    body = b'{"success": false, "error": "invalid_args", "msg": "error 404/3603: no_such_ask  Instance type by id 1 is not available."}'

    def fail(*args, **kwargs):
        raise urllib.error.HTTPError("https://example.invalid", 400, "x", {}, io.BytesIO(body))
    monkeypatch.setattr(v.urllib.request, "urlopen", fail)
    with pytest.raises(v.OfferUnavailable):
        v.api("PUT", "/asks/1/", "k", {})
    with pytest.raises(RuntimeError) as other:  # the same refusal elsewhere is NOT an offer to skip
        v.api("PUT", "/instances/1/", "k", {})
    assert not isinstance(other.value, v.OfferUnavailable)


def test_public_offers_has_no_authorization(monkeypatch):
    requests = []

    class Response:
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def read(self): return b'{"offers": []}'

    def open_request(req, **kw):
        requests.append(req)
        return Response()
    monkeypatch.setattr(v.urllib.request, "urlopen", open_request)

    def ok(fn):
        requests.clear()
        assert fn({}) == []
        return requests[0].get_method() == "GET" and not requests[0].has_header("Authorization")
    assert ok(v.public_offers)
    assert not ok(lambda q: v.api("GET", "/bundles/", "fake-secret")["offers"])


def test_instance_lifecycle_uses_only_injected_key(monkeypatch):
    calls = []
    monkeypatch.setenv("CONTAINER_ID", "123")
    monkeypatch.setenv("CONTAINER_API_KEY", "instance-only-test")
    monkeypatch.setattr(job, "api", lambda *args: calls.append(args) or {})

    def ok(fn):
        calls.clear()
        fn("destroy")
        fn("stop")
        return calls == [("DELETE", "/instances/123/", "instance-only-test", None),
                         ("PUT", "/instances/123/", "instance-only-test", {"state": "stopped"})]
    assert ok(job.end_instance)
    assert not ok(lambda action: job.api("DELETE", "/instances/123/", "instance-only-test", None))


def test_listing_pages_before_checking_left(monkeypatch):
    calls = []

    def fake_api(method, path, key):
        calls.append(path)
        return {"instances": [{"id": 2}]} if "after_token" in path else {"instances": [{"id": 1}], "next_token": "n"}
    monkeypatch.setattr(v, "api", fake_api)

    def ok(fn):
        return [r["id"] for r in fn("test")] == [1, 2]
    assert ok(v.list_instances)
    from urllib.parse import parse_qs, urlsplit
    def token_ok(path):
        return parse_qs(urlsplit(path).query).get("after_token") == ["n"]
    assert token_ok(calls[-1])
    assert not token_ok(calls[-1].replace("after_token=n", "after_token=%22n%22"))
    assert not ok(lambda key: fake_api("GET", "/instances/", key)["instances"])


def test_boot_and_create_body_use_vast_and_carry_no_account_key():
    spec = importlib.util.spec_from_file_location("vast_launcher_test", ROOT / "scripts/vast_run.py")
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)
    body = launcher.create_body({"hours": 1}, 40, "test", 7200)
    boot = v.BOOT.read_text()

    def ok(body, boot):
        return (body["disk"] == 40 and body["runtype"] == "ssh_direc ssh_proxy"
                and body["env"]["LAWM_HARD_S"] == "7200" and body["cancel_unavail"] is True
                and "nohup bash" in body["onstart"] and "runpodctl" not in boot
                and "v.value >= 13000" in boot and "cuMemAlloc_v2" in boot
                and "uv==0.11.7" in boot and "least_action_wm.run.vast_job" in boot
                and "API_KEY" not in json.dumps(body["env"]))
    assert ok(body, boot)
    assert not ok(dict(body, runtype="args"), boot)
    assert not ok(body, boot.replace("v.value >= 13000", "v.value >= 12000"))


def test_onstart_fits_vast_limit_and_rebuilds_the_boot_script():
    """Vast caps onstart at 4048 characters; the payload must also decode back to the exact boot script."""
    import base64, gzip, re
    spec = importlib.util.spec_from_file_location("vast_launcher_size", ROOT / "scripts/vast_run.py")
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)
    boot = v.BOOT.read_bytes()

    def ok(onstart):
        m = re.search(r"echo '([A-Za-z0-9+/=]+)' \| base64 -d \| gunzip > ", onstart)
        return len(onstart) <= 4048 and m is not None and gzip.decompress(base64.b64decode(m.group(1))) == boot

    assert ok(launcher.create_body({"hours": 1}, 40, "t", 7200)["onstart"])
    plain = base64.b64encode(boot).decode()  # mutant: the first version, base64 without gzip (4862 characters)
    assert not ok(f"echo '{plain}' | base64 -d | gunzip > /tmp/lawm_vast_boot.sh\nnohup bash x &\n")


def test_onstart_installs_our_public_key_before_booting():
    spec = importlib.util.spec_from_file_location("vast_launcher_key", ROOT / "scripts/vast_run.py")
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)
    body = launcher.create_body({"hours": 1}, 40, "t", 7200, "ssh-ed25519 AAAA test")

    def ok(b):
        s = b["onstart"]
        return (b["env"].get("LAWM_SSH_PUB") == "ssh-ed25519 AAAA test" and "authorized_keys" in s
                and s.index("authorized_keys") < s.index("nohup bash"))
    assert ok(body)
    assert not ok(dict(body, onstart=body["onstart"].split("\n", 1)[1]))  # mutant: relies on Vast alone (18/11)


def test_cpu_only_job_uses_every_effective_vcpu_and_skips_the_cuda_check():
    """CTE M2 (18/11): 6 evaluations side by side get vCPU // 6 threads each, from the share Vast rents us
    (cpu_cores_effective), never from the whole host (cpu_cores)."""
    import types
    spec = importlib.util.spec_from_file_location("vast_launcher_cpu", ROOT / "scripts/vast_run.py")
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)
    a = types.SimpleNamespace(run="py eval.py --jobs {jobs} --threads {threads}", jobs=6, workdir="cte",
                              fetch="results/jalon1/full/eval_*", cpu_only=True)
    offer = {"cpu_cores_effective": 32.0, "cpu_cores": 256}
    boot = v.BOOT.read_text()

    def ok(env_fn, boot):
        env = env_fn(a, offer)
        return (env["LAWM_RUN"] == "py eval.py --jobs 6 --threads 5" and env["LAWM_WORKDIR"] == "cte"
                and env["LAWM_CPU_ONLY"] == "1" and env_fn(a, {"cpu_cores_effective": 4})["LAWM_RUN"].endswith("1")
                and 'LAWM_CPU_ONLY:-0}" = 1 ]' in boot and 'bash -c "$LAWM_RUN"' in boot and "touch /workspace/home/DONE" in boot)
    assert ok(launcher.generic_env, boot)

    def whole_host(a, o):  # mutant: counts the host's 256 cores, not our share
        return launcher.generic_env(a, dict(o, cpu_cores_effective=o.get("cpu_cores", 1)))
    assert not ok(whole_host, boot)
    assert not ok(launcher.generic_env, boot.replace('LAWM_CPU_ONLY:-0}" = 1 ]', 'LAWM_CPU_ONLY:-0}" = 9 ]'))
    assert launcher.generic_env(types.SimpleNamespace(run=""), offer) == {}  # least-action-wm jobs unchanged


@pytest.mark.parametrize("retrieval_ok", [True, False])
def test_launcher_acknowledges_only_complete_retrieval_and_cleans_up(tmp_path, monkeypatch, retrieval_ok):
    import subprocess
    import types

    spec = importlib.util.spec_from_file_location("vast_flow_test", ROOT / "scripts/vast_run.py")
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)
    monkeypatch.setattr(launcher, "OUT", tmp_path / "out")
    ssh_key = tmp_path / "ssh"
    ssh_key.write_text("unused test private key")
    Path(str(ssh_key) + ".pub").write_text("ssh-ed25519 public-test")
    monkeypatch.setattr(v, "read_key", lambda: "account-test")
    monkeypatch.setattr(launcher, "make_bundle", lambda path: path.write_bytes(b"bundle") and path)
    clock = [0]
    monkeypatch.setattr(launcher.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(launcher.time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds))
    state = {"exists": False, "status": "running"}
    actions, commands = [], []

    def api(method, path, key, body=None):
        assert key == "account-test"
        if path.startswith("/asks/"):
            state["exists"] = True
            return {"new_contract": 123}
        if method == "DELETE":
            actions.append("destroy")
            state["exists"] = False
        elif method == "PUT":
            actions.append(body["state"])
            state["status"] = body["state"]
        return {}

    def listing(key):
        return ([dict(id=123, actual_status=state["status"], ssh_host="example.invalid", ssh_port=32001)]
                if state["exists"] else [])

    def run(command, **kwargs):
        commands.append(command)
        if command[0] == "scp" and command[-2].startswith("root@"):
            if not retrieval_ok and "boot_times.txt" in command[-2]:
                # Advance to deadline so no retries can change this failed retrieval.
                clock[0] = 100000
                raise subprocess.CalledProcessError(1, command)
            Path(command[-1]).write_bytes(b"result")
        return types.SimpleNamespace(returncode=0)

    monkeypatch.setattr(v, "api", api)
    monkeypatch.setattr(v, "list_instances", listing)
    monkeypatch.setattr(launcher.subprocess, "run", run)
    a = types.SimpleNamespace(ssh_key=str(ssh_key), hours=.1, disk=40, max_cost=10)
    if retrieval_ok:
        launcher.launch(a, [OFFER], {"hours": .1, "runs": []})
    else:
        with pytest.raises(RuntimeError, match="Fin incomplète"):
            launcher.launch(a, [OFFER], {"hours": .1, "runs": []})
    ack = any(command[-1] == "touch /workspace/home/FETCHED" for command in commands)

    def safe(acknowledged, final_actions):
        return acknowledged == retrieval_ok and final_actions == (["destroy"] if retrieval_ok else ["stopped"])
    assert safe(ack, actions)
    assert not safe(not ack, actions)  # mutant: acknowledge failed retrieval / omit successful acknowledgement
    assert not safe(ack, ["destroy"] if not retrieval_ok else ["stopped"])
    snapshots = next((tmp_path / "out").glob("*/instance_snapshots.jsonl")).read_text()
    assert "account-test" not in snapshots and '"env"' not in snapshots
