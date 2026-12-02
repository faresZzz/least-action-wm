"""Mac side of the RunPod runs: the request that creates a pod, the pods still alive, the cost, the API key file.

The key is read from ~/.config/runpod/api_key (chmod 600, written by Captain) and is never printed, logged, put in
the repo or passed on a command line. Endpoint and field names follow docs.runpod.io (API v2, "Create a pod"); the
free `pods_left` call on a real account is what confirms them before any paid pod exists.
"""
from __future__ import annotations

import base64
import json
import os
import re
import secrets
import ssl
import stat
import urllib.error
import urllib.request
from pathlib import Path

API = os.environ.get("RUNPOD_API", "https://api.runpod.io/v2")
KEY_FILE = Path(os.environ.get("RUNPOD_KEY_FILE", Path.home() / ".config" / "runpod" / "api_key"))
IMAGE = "runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404"
BOOT = Path(__file__).resolve().parents[3] / "scripts" / "runpod_boot.sh"


def read_key(path: Path = KEY_FILE) -> str:
    """The key, only if its file is private (no group or other permission bits). Never echoed."""
    mode = stat.S_IMODE(path.stat().st_mode)
    if mode & 0o077:
        raise PermissionError(f"{path} must be chmod 600 (found {oct(mode)})")
    return path.read_text().strip()


def one_time_code() -> str:
    """croc picks its relay room from the first characters of the code: two codes that start alike share a room, and a
    receiver for one breaks the sender of the other ("message authentication failed", 17/11, three times). So the
    code starts random: no fixed prefix."""
    return secrets.token_hex(10)


# uv.lock installs torch 2.15.0 built for CUDA 13.2: the host's NVIDIA driver must accept CUDA 13 (driver >= 580),
# whatever CUDA the image itself ships. An older driver gives a pod where torch does not see the GPU.
MIN_CUDA = "13.0"


def create_body(job_env: dict, *, gpu: str, cloud: str, disk_gb: int, min_vcpu: int, min_ram_gb: int, name: str,
                boot: str | None = None, image: str = IMAGE, min_cuda: str = MIN_CUDA) -> dict:
    """The POST /pods body. The boot script travels in an env var (base64) so that no image has to be built or
    pushed anywhere: the pod starts RunPod's own PyTorch image and runs it."""
    script = base64.b64encode((boot if boot is not None else BOOT.read_text()).encode()).decode()
    return {"name": name, "image": image, "cloud": cloud, "disk": disk_gb,
            "gpu": {"id": gpu, "count": 1, "minVcpuCountPerGpu": min_vcpu, "minRamPerGpu": min_ram_gb,
                    "minCudaVersion": min_cuda},
            "env": {**job_env, "LAWM_BOOT": script},
            "cmd": ["bash", "-c", 'echo "$LAWM_BOOT" | base64 -d > /boot.sh && bash /boot.sh'],
            "ports": ["22/tcp"]}


def _ssl_context():
    """The Python of this Mac ships without root certificates: use certifi's bundle when it is installed."""
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def api(method: str, path: str, key: str, body: dict | None = None):
    req = urllib.request.Request(f"{API}{path}", method=method, headers={
        "Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        data=None if body is None else json.dumps(body).encode())
    try:
        with urllib.request.urlopen(req, timeout=30, context=_ssl_context()) as r:
            raw = r.read()
            return json.loads(raw) if raw else {}
    except urllib.error.HTTPError as e:  # the body of an error never holds our key, but keep it short
        raise RuntimeError(f"RunPod {method} {path}: HTTP {e.code} {e.read()[:300]!r}") from None


def pods_left(listing) -> list[dict]:
    """The pods that still exist and may cost money: everything the listing returns that is not terminated.
    An exited (stopped) pod is kept in the list on purpose: it still owns a volume disk."""
    pods = listing.get("pods", listing.get("data", [])) if isinstance(listing, dict) else listing
    return [p for p in pods if str(p.get("desiredStatus", p.get("status", ""))).upper() not in ("TERMINATED",)]


def cost(hours_running: float, rate_per_hour: float, disk_gb: int = 0, hours_disk: float = 0.0) -> float:
    """Dollars: compute per second (so a fraction of an hour), plus the container disk at 0.10 $/GB/month."""
    return hours_running * rate_per_hour + disk_gb * 0.10 / 730.0 * hours_disk


# runpodctl 3.x (croc): `send --code PHRASE` prints "code is: PHRASE-<relay index>", the index picked at random
# (seen 5..9), and `receive` needs that full value; a wrong index fails at once with "room not ready".
CODE_LINE = re.compile(r"code is: (\S+)")


def printed_code(text: str) -> str | None:
    """The full code (phrase + relay index) that `runpodctl send` printed, or None if not printed yet."""
    m = CODE_LINE.search(text)
    return m.group(1) if m else None


def receive_any(phrase: str, run, max_index: int = 32) -> str | None:
    """Try PHRASE-0 .. PHRASE-(max_index-1) with `run(code) -> bool` (True = received); the code that worked, or None.
    For the pod's results: the pod picks the relay index when it sends, and the Mac has no other channel to learn it."""
    for i in range(max_index):
        if run(f"{phrase}-{i}"):
            return f"{phrase}-{i}"
    return None


START_LIMIT_S = 1200  # 17/11: a 4090 host stayed "initializing / awaiting_container" 33 min (billed) and never started


def never_started(runtime_status: str | None, waited_s: float, limit_s: float = START_LIMIT_S) -> bool:
    """True when the pod has had `limit_s` to start its container and still is not running: delete it, it bills."""
    return waited_s >= limit_s and (runtime_status or "").lower() != "running"
