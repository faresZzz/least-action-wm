"""Numbers of the independent review of J1 (2026-11-19): runs/regard_j1/*.json -> reports/regard_j1/resume.json.

    .venv/bin/python reports/regard_j1_resume.py

One row per model, medians over its rollouts; every number of reports/regard_j1.md and of the article comes from
this file. Measures: scripts/regard_stabilite.py ; definitions: src/least_action_wm/metrics/stability.py.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "runs" / "regard_j1"
OUT = ROOT / "reports" / "regard_j1"
FAMILIES = ("opt42", "zero81", "rand81", "val_ep")
FRAMES = (1, 4, 8, 12, 20, 30, 42, 60, 81)


def med(v):
    v = np.asarray(v, float)
    return float(np.nanmedian(v)) if v.size else None


def family(R, fam):
    ks = [k for k in R if k.startswith(fam)]
    if not ks:
        return None
    col = lambda key: np.array([R[k][key] for k in ks], float)  # noqa: E731
    T = len(R[ks[0]]["err"])
    out = dict(n=len(ks), frames=T, lam_max=med(col("lam_max")), lam_max_min=float(col("lam_max").min()),
               lam_max_max=float(col("lam_max").max()), n_pos=med(col("n_pos")), lam_sum=med(col("lam_sum")),
               lam_true=med([R[k]["lam_true"][0] for k in ks]),
               spectrum=np.median(np.array([R[k]["lam"] for k in ks]), 0).tolist(),
               eig_max=med([np.median(R[k]["eig_max"]) for k in ks]))
    for key in ("err", "err_pos", "err_vel", "off_model", "off_true"):
        a = col(key)
        out[key] = {t: float(np.median(a[:, t - 1])) for t in FRAMES if t <= T}
        out[key + "_curve"] = np.median(a, 0).tolist()
    if "resp" in R[ks[0]]:
        rc = lambda key: np.array([R[k]["resp"][key] for k in ks], float)  # noqa: E731
        cos, ratio, sn, tn = rc("fid_cos"), rc("fid_ratio"), rc("sens_norm"), rc("true_norm")
        third = cos.shape[1] // 3
        out["err42_by_start"] = [float(R[k]["err_pos"][41]) for k in ks] if T >= 42 else []
        out["resp"] = dict(age=R[ks[0]]["resp"]["age"], cos_by_start=[float(np.nanmedian(c)) for c in cos], sens_rate=med(rc("sens_rate")), true_rate=med(rc("true_rate")),
                           cos=med(cos), cos_old=med(cos[:, :third]), cos_young=med(cos[:, -third:]),
                           cos_curve=np.nanmedian(cos, 0).tolist(), ratio=med(ratio),
                           sens_curve=np.median(sn, 0).tolist(), true_curve=np.median(tn, 0).tolist(),
                           oldest_model=med(sn[:, 0]), oldest_true=med(tn[:, 0]),
                           trace_ratio=med((sn ** 2).sum(1) / (tn ** 2).sum(1)))
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    res = {"models": {}, "onestep": {}, "manifold": {}}
    for f in sorted(SRC.glob("J?_*_s*.json")):
        d = json.loads(f.read_text())
        row = {"kind": d["kind"], "modes": d.get("modes"), "n_starts": d.get("n_starts", 5)}
        for fam in FAMILIES:
            if (r := family(d["rollouts"], fam)) is not None:
                row[fam] = r
        res["models"][f.stem] = row
    for key, pat in (("onestep", "onestep_*.json"), ("manifold", "manifold_*.json")):
        for f in sorted(SRC.glob(pat)):
            d = json.loads(f.read_text())
            if key == "manifold" and "proj" in d:
                E = np.array([p["err"] for p in d["proj"]])
                K = np.array([p["kicked"] for p in d["proj"]])
                d["proj_err"] = {t: float(np.median(E[:, t - 1])) for t in FRAMES if t <= E.shape[1]}
                d["proj_err_curve"] = np.median(E, 0).tolist()
                d["kicked"] = float(np.median(K))
                del d["proj"]
            res[key][f.stem.split("_", 1)[1]] = d
    if (SRC / "sweep.json").exists():
        res["sweep"] = json.loads((SRC / "sweep.json").read_text())
    (OUT / "resume.json").write_text(json.dumps(res, indent=1))
    # the table read at a glance
    print(f"{'model':<12}{'plan':<8}{'lam1':>7}{'n>0':>5}{'true':>7}{'rate':>7}{'cos':>6}{'trace':>10}{'err8':>6}{'err42':>7}{'off42':>7}")
    for name, row in res["models"].items():
        for fam in FAMILIES:
            if fam not in row:
                continue
            r, rp = row[fam], row[fam].get("resp")
            print(f"{name:<12}{fam:<8}{r['lam_max']:>7.3f}{r['n_pos']:>5.0f}{r['lam_true']:>7.3f}"
                  + (f"{rp['sens_rate']:>7.3f}{rp['cos']:>6.2f}{rp['trace_ratio']:>10.3g}" if rp else " " * 23)
                  + f"{r['err_pos'][8]:>6.2f}{r['err_pos'].get(42, float('nan')):>7.2f}{r['off_model'].get(42, float('nan')):>7.2f}")
        if row["modes"]:
            mo = row["modes"]
            print(f"{'':<12}modes: saddle {mo['saddle']:.0f} flip {mo['flip']:.0f} complex {mo['complex']:.0f} "
                  f"K_neg {mo['K_neg']:.0f} V_neg {mo['V_neg']:.0f} growth {mo['max_growth']:.3f}")
    for key in ("onestep", "manifold"):
        for name, d in res[key].items():
            print(key, name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in d.items()
                              if k in ("all", "rank_pos", "K_cos", "K_ratio", "proj_err", "kicked")})


if __name__ == "__main__":
    main()
