"""Offline scheduling and decisions for a J1 fleet."""
from __future__ import annotations

from statistics import median

from least_action_wm.run.bench import SPEED
from least_action_wm.run.pod_job import ANSI, VAL, diverged, val_losses

HOURS = {"a0q": 1.17, "b0s": 1.41, "b3f": 2.45,
         "a0qK": 1.17,  # J1-bis: not measured, a0q's time (only balances the cards)
         "a0qKL": 4.1}  # KL (26/11): a0q's time x 3.5, the upper Mac estimate of 40 unrolled steps


def split_runs(runs: list[str], n_cards: int) -> list[list[str]]:
    if n_cards < 1:
        raise ValueError("cards must be positive")
    cards, totals = [[] for _ in range(n_cards)], [0.0] * n_cards
    for run in sorted(runs, key=lambda r: (-HOURS[r.split(":")[0]], r)):
        i = min(range(n_cards), key=lambda i: (totals[i], i))
        cards[i].append(run)
        totals[i] += HOURS[run.split(":")[0]]
    return cards


def epochs(log_text: str) -> list[dict]:
    rows, speed = [], None
    text = ANSI.sub("", log_text)
    events = sorted([(m.start(), "speed", m) for m in SPEED.finditer(text)]
                    + [(m.start(), "val", m) for m in VAL.finditer(text)], key=lambda x: x[0])
    sanity = True  # the first table is Lightning's sanity check on the untrained model (pod_job.trained_val_losses)
    for _, kind, match in events:
        if kind == "speed":
            speed = float(match.group(3))
        else:
            values = val_losses(match.group(0))
            if values and sanity:
                sanity = False
            elif values:
                row = {"epoch": len(rows) + 1, "val": values[0]}
                if speed is not None:
                    row["it_s"] = speed
                rows.append(row)
    return rows


def verdict(arm, seed, val_by_seed: dict[int, list[float]], *, epochs_total=35):
    values = val_by_seed.get(seed, [])
    why = diverged(values)
    if why:
        return "cut", f"R1 {arm}:{seed}: {why}"
    last = range(len(values) - 3, len(values))
    if len(values) >= 8:
        outliers = []
        for e in last:
            others = [v[e] for s, v in val_by_seed.items() if s != seed and len(v) > e]
            outliers.append(len(others) >= 3 and values[e] > 3 * median(others))
        if all(outliers):
            return "cut", f"R2 {arm}:{seed}: > 3 x peer median for 3 epochs"
    if len(values) > 10 and min(values[-10:]) >= min(values[:-10]):
        return "alert", f"R3 {arm}:{seed}: no strict improvement for 10 epochs"
    return "ok", ""


def spent(instances: list[dict], now) -> float:
    return sum(float(r["dph_total"]) * max(0, now - float(r["start_date"])) / 3600
               for r in instances if r.get("dph_total") is not None and r.get("start_date") is not None)


def stalled(last_change_ts, now, minutes=20) -> bool:
    return now - last_change_ts >= minutes * 60


def overview(cards, logs):
    """Rows and decisions across cards, with peers restricted to the same arm."""
    parsed, peers = {}, {}
    for card in cards:
        for run in card:
            arm, seed = run.split(":")
            parsed[run] = epochs(logs.get(run, ""))
            peers.setdefault(arm, {})[int(seed)] = [r["val"] for r in parsed[run]]
    rows = []
    for i, card in enumerate(cards):
        for run in card:
            arm, seed = run.split(":")
            history = parsed[run]
            action, reason = verdict(arm, int(seed), peers[arm])
            rows.append({"run": run, "card": i, "epoch": len(history),
                         "last": history[-1]["val"] if history else None,
                         "best": min(r["val"] for r in history) if history else None,
                         "it_s": history[-1].get("it_s") if history else None,
                         "verdict": action, "reason": reason})
    return rows


def tableau(rows, instances, now, budget, *, alerts=(), relaunch=()):
    lines = ["| run | card | epoch/35 | last val | best val | it/s | verdict | reason |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        lines.append(f"| {r['run']} | {r['card']} | {r['epoch']}/35 | {r['last']} | {r['best']} | "
                     f"{r['it_s']} | {r['verdict']} | {r['reason']} |")
    lines += ["", "| card | GPU | $/h | $ so far |", "| --- | --- | --- | --- |"]
    for i, info in enumerate(instances):
        lines.append(f"| {i} | {info.get('gpu_name', '?')} | {info.get('dph_total', '?')} | "
                     f"{spent([info], now):.4f} |")
    lines += ["", f"Fleet total: ${spent(instances, now):.4f}; budget: ${budget:.4f}", *alerts]
    if relaunch:
        lines += ["", "à relancer", *[f"- {run}" for run in relaunch]]
    return "\n".join(lines) + "\n"


# ---- J1's evaluation on several cards ----
EVAL_HOURS = {"a0q": 0.25, "b0s": 1.12, "b3f": 1.21, "a0qK": 0.25, "a0qKL": 0.25}  # L40S hours of one model's 40 conditions (devis, 17/11)
EVAL_LINE = "[eval_j1] "


def eval_rows(cards, logs, per_model):
    """One row per card: conditions written / expected, the last one, and an alert on a Python traceback."""
    rows = []
    for i, models in enumerate(cards):
        text = logs.get(i, "")
        lines = [ln for ln in text.splitlines() if ln.startswith(EVAL_LINE)]
        failed = [ln for ln in lines if ln.startswith(EVAL_LINE + "FAILED")]
        crashed = "Traceback (most recent call last)" in text or bool(failed)
        rows.append({"card": i, "models": ",".join(models), "done": len(lines), "total": per_model * len(models),
                     "last": lines[-1][len(EVAL_LINE):] if lines else "",
                     "verdict": "alert" if crashed else "ok",
                     "reason": (f"{len(failed)} condition(s) failed" if failed else "traceback in eval.log") if crashed else ""})
    return rows


def eval_tableau(rows, instances, now, budget, *, alerts=()):
    lines = ["| card | models | conditions | last | verdict |", "| --- | --- | --- | --- | --- |"]
    for r in rows:
        lines.append(f"| {r['card']} | {r['models']} | {r['done']}/{r['total']} | {r['last']} | "
                     f"{r['verdict']} {r['reason']} |")
    lines += ["", "| card | GPU | $/h | $ so far |", "| --- | --- | --- | --- |"]
    for i, info in enumerate(instances):
        lines.append(f"| {i} | {info.get('gpu_name', '?')} | {info.get('dph_total', '?')} | {spent([info], now):.4f} |")
    lines += ["", f"Fleet total: ${spent(instances, now):.4f}; budget: ${budget:.4f}", *alerts]
    return "\n".join(lines) + "\n"
