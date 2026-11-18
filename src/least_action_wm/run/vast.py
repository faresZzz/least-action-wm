"""Vast REST helpers; importing this module never reads credentials or contacts Vast."""
from __future__ import annotations

import json
import math
import ssl
import stat
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://console.vast.ai/api/v0"
KEY_FILE = Path.home() / ".config/vastai/vast_api_key"
BOOT = Path(__file__).resolve().parents[3] / "scripts/vast_boot.sh"
# Vast's own small image (2.2 GB compressed, SSH set up by Vast): https://github.com/vast-ai/base-image
# 17/11: RunPod's image (10.6 GB) took 15 to 20 min to load on Vast. CUDA in the image does not matter (the torch
# wheels bring theirs) and uv fetches Python 3.12 itself (the image has 3.13).
IMAGE = "vastai/base-image:cuda-13.2-mini-py313-2026-10-23"


class OfferUnavailable(RuntimeError):
    """A definite refusal to rent an unavailable offer, safe to retry."""


def read_key(path: Path = KEY_FILE) -> str:
    mode = stat.S_IMODE(path.stat().st_mode)
    if mode & 0o077:
        raise PermissionError(f"{path} must be chmod 600 (found {oct(mode)})")
    return path.read_text().strip()


def _ssl_context():
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def _reason(exc, key: str) -> str:
    """Vast's own `error` / `msg` fields (17/11: the first rental failed with no clue), key redacted, 200 chars max."""
    try:
        body = json.loads(exc.read() or b"{}")
        text = " ".join(str(body.get(k, "")) for k in ("error", "msg") if body.get(k))
    except Exception:
        return ""
    if key:
        text = text.replace(key, "<clé>")
    return f" ({text[:200]})" if text else ""


def api(method: str, path: str, key: str, body: dict | None = None):
    # Bearer header: https://docs.vast.ai/api-reference/instances/create-instance
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    url = "https://console.vast.ai" + path if path.startswith("/api/") else API + path
    req = urllib.request.Request(url, method=method, headers=headers,
                                 data=None if body is None else json.dumps(body).encode())
    try:
        with urllib.request.urlopen(req, context=_ssl_context(), timeout=30) as response:
            raw = response.read()
            result = json.loads(raw) if raw else {}
    except urllib.error.HTTPError as exc:
        # Never echo URLs, headers or exception text; only Vast's short error/msg fields, with the key redacted.
        error = OfferUnavailable if method == "PUT" and path.startswith("/asks/") and exc.code in (404, 410) else RuntimeError
        reason = _reason(exc, key)
        # 17/11: a listed offer refused with HTTP 400 "no_such_ask ... is not available": also a vanished offer.
        if method == "PUT" and path.startswith("/asks/") and any(
                p in reason.lower() for p in ("no_such_ask", "not available")):
            error = OfferUnavailable
        raise error(f"Vast HTTP {exc.code}{reason}") from None
    except (urllib.error.URLError, TimeoutError):
        raise RuntimeError("Vast connection failed") from None
    if isinstance(result, dict) and result.get("success") is False:
        message = str(result.get("msg", result.get("error", ""))).lower()
        if method == "PUT" and path.startswith("/asks/") and any(
                phrase in message for phrase in ("no longer available", "not available", "unavailable",
                                                 "already rented", "not rentable", "not found")):
            raise OfferUnavailable("Vast offer unavailable")
        reason = " ".join(str(result.get(k, "")) for k in ("error", "msg") if result.get(k))
        raise RuntimeError(f"Vast rejected request ({(reason.replace(key, '<clé>') if key else reason)[:200]})")
    return result


def search_query(min_cuda=13.0, min_vcpu=16, min_ram_gb=32, min_vram_gb=8, gpu_names=None, min_cpu_ghz=4.0) -> dict:
    # Fields, aliases and RAM x1000: https://github.com/vast-ai/vast-python/blob/master/vast.py
    query = {"num_gpus": {"eq": 1}, "rentable": {"eq": True}, "verified": {"eq": True},
             "external": {"eq": False}, "type": "on-demand", "reliability": {"gte": 0.99},
             # Captain 17/11: only hosts with 99 %+ uptime. Network lowered on 18/11 (his OK): the 4.5 GB environment
             # takes ~70 s at 500 Mb/s against ~25 s at 1.6 Gb/s, not worth the dearer hosts.
             "inet_down": {"gte": 500}, "inet_up": {"gte": 200}, "direct_port_count": {"gte": 1},
             "cuda_max_good": {"gte": min_cuda}, "cpu_cores_effective": {"gte": min_vcpu},
             "cpu_ram": {"gte": min_ram_gb * 1000}, "gpu_ram": {"gte": min_vram_gb * 1000},
             # Captain 18/11: fast cores. Alone, a 4090 on a 2.25 GHz EPYC did 5.4 steps/s with its GPU 16 % busy,
             # a 3090 on a ~4.8 GHz Ryzen 8.8 steps/s: the training loop seems to wait on one CPU core.
             "cpu_ghz": {"gte": min_cpu_ghz}}
    if gpu_names:
        query["gpu_name"] = {"in": list(gpu_names)}
    return query


def public_offers(query: dict, key: str = "") -> list:
    # Official client uses POST /bundles/ (also documents old GET with q).
    # https://github.com/vast-ai/vast-python/blob/master/vast.py (search__offers)
    # NON VÉRIFIÉ by a published anonymous-access guarantee; public GET observed by user 17/11.
    # With the account key (scope misc) for `go`: the anonymous listing offered an ask that was no longer there (17/11).
    return api("GET", "/bundles/?" + urllib.parse.urlencode({"q": json.dumps(query)}), key)["offers"]


def full_cost_per_hour(offer, disk_gb, gb_moved, hours):
    if hours <= 0 or disk_gb < 0 or gb_moved < 0:
        raise ValueError("positive hours and nonnegative disk/traffic required")
    # storage $/GB/month, inet costs $/GB, duration seconds:
    # https://github.com/vast-ai/vast-python/blob/master/vast.py (search__offers help)
    # Missing pricing must never masquerade as free.
    values = [float(offer[k]) for k in ("dph_base", "storage_cost", "inet_down_cost", "inet_up_cost")]
    if any(not math.isfinite(v) or v < 0 for v in values):
        raise ValueError("invalid offer pricing")
    base, storage, down, up = values
    return base + storage * disk_gb / 730 + (down * gb_moved * .9 + up * gb_moved * .1) / hours


def rank_offers(offers, disk_gb, gb_moved, hours, min_duration_h):
    ranked = []
    for offer in offers:
        try:
            if float(offer["duration"]) < max(hours + 1, min_duration_h) * 3600:
                continue
            price = full_cost_per_hour(offer, disk_gb, gb_moved, hours)
        except (KeyError, TypeError, ValueError):
            continue
        ranked.append((price, offer))
    return [o for _, o in sorted(ranked, key=lambda item: item[0])]


def instances_left(listing):
    rows = listing.get("instances", []) if isinstance(listing, dict) else listing
    return [row for row in rows if str(row.get("actual_status", "")).lower() != "destroyed"]


def list_instances(key):
    # Current official client uses paginated v1; v0 list is deprecated.
    # https://github.com/vast-ai/vast-python/blob/master/vast.py (_fetch_all_instances_v1)
    # https://docs.vast.ai/api-reference/instances/show-instances
    rows, params = [], {"limit": 25, "order_by": [{"col": "id", "dir": "asc"}]}
    while True:
        data = api("GET", "/api/v1/instances/?" + urllib.parse.urlencode(
            {k: value if isinstance(value, str) else json.dumps(value) for k, value in params.items()}), key)
        rows.extend(data.get("instances") or [])
        if not data.get("next_token"):
            return rows
        params["after_token"] = data["next_token"]


def stopped_before_start(instance, running_since, waited_s, grace_s=180):
    """True when Vast itself asked to stop an instance that never ran, after a short grace."""
    return (running_since is None and instance.get("intended_status") == "stopped"
            and instance.get("actual_status") != "running" and waited_s >= grace_s)


def never_started(actual_status, waited_s, limit_s=1200):
    return actual_status != "running" and waited_s >= limit_s


def worst_cost(offer, hours, disk_gb, gb_moved):
    """Budget through hours + 1h: startup/delivery margin, including the same traffic estimate.

    NON VÉRIFIÉ as a billing cap: traffic above gb_moved or retained stopped disks cost extra.
    """
    return full_cost_per_hour(offer, disk_gb, gb_moved, hours + 1) * (hours + 1)


def ssh_addresses(instance):
    """Direct mapping first, then Vast's SSH proxy (official _ssh_url order); both tried, since on 17/11 the
    direct port of a running 3090 never answered.  https://github.com/vast-ai/vast-python/blob/master/vast.py"""
    found = []
    ports = instance.get("ports") or {}
    candidates = []
    if ports.get("22/tcp") and instance.get("public_ipaddr"):
        candidates.append((instance["public_ipaddr"], ports["22/tcp"][0].get("HostPort")))
    candidates.append((instance.get("ssh_host"), instance.get("ssh_port")))
    for host, port in candidates:
        try:
            if host and 0 < int(port) < 65536 and (host, int(port)) not in found:
                found.append((host, int(port)))
        except (ValueError, TypeError):
            pass
    return found


def ssh_address(instance):
    addresses = ssh_addresses(instance)
    return addresses[0] if addresses else None
