"""Article of the independent review of J1: reports/regard_j1/resume.json -> reports/regard_j1/regard_sld_j1.html.

    .venv/bin/python reports/regard_j1_resume.py && .venv/bin/python reports/regard_j1_page.py

Every number in the text is filled from resume.json (no figure is typed by hand); the charts are inline SVG drawn
here, coloured through the page's tokens so they read in both themes. Text: reports/regard_j1_texte.html.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "regard_j1"
R = json.loads((OUT / "resume.json").read_text())
M = R["models"]
A = [M[f"J1_a0q_s{s}"] for s in range(5) if f"J1_a0q_s{s}" in M]
B = [M[f"J1_b0s_s{s}"] for s in range(5) if f"J1_b0s_s{s}" in M]


def fr(x, nd=2):
    """French number: comma, thin space for thousands, powers of ten for large values, no negative zero."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n. d."
    if abs(x) >= 1e4:
        e = int(math.floor(math.log10(abs(x))))
        return f"{x / 10 ** e:.1f}".replace(".", ",") + f" × 10<sup>{e}</sup>"
    if abs(x) >= 100:
        return f"{x:,.0f}".replace(",", "\u202f")
    if round(x, nd) == 0:
        x = 0.0
    return f"{x:.{nd}f}".replace(".", ",").replace("-", "−")


def span(rows, f, nd=2):
    v = [f(r) for r in rows]
    lo, hi = fr(min(v), nd), fr(max(v), nd)
    return lo if lo == hi else f"{lo} à {hi}"


# ---------- charts ----------
class Chart:
    """One plot area with linear x and linear or log y; everything placed with the same two scales."""

    def __init__(self, x0, x1, y0, y1, logy=False, w=640, h=320, left=62, right=16, top=14, bottom=44):
        self.b = (x0, x1, y0, y1)
        self.logy, self.w, self.h = logy, w, h
        self.m = (left, right, top, bottom)
        self.out = []

    def X(self, x):
        x0, x1 = self.b[:2]
        return self.m[0] + (x - x0) / (x1 - x0) * (self.w - self.m[0] - self.m[1])

    def Y(self, y):
        y0, y1 = self.b[2:]
        t = (math.log10(y) - math.log10(y0)) / (math.log10(y1) - math.log10(y0)) if self.logy else (y - y0) / (y1 - y0)
        return self.h - self.m[3] - t * (self.h - self.m[2] - self.m[3])

    def axes(self, xticks, yticks, xlabel, ylabel, ylab=None):
        L, Rr, T, Bm = self.m
        for y in yticks:
            self.out.append(f'<line class="grid" x1="{L}" x2="{self.w - Rr}" y1="{self.Y(y):.1f}" y2="{self.Y(y):.1f}"/>')
            lab = ylab(y) if ylab else fr(y, 2)
            self.out.append(f'<text class="tick" x="{L - 8}" y="{self.Y(y) + 4:.1f}" text-anchor="end">{lab}</text>')
        for x in xticks:
            self.out.append(f'<line class="axis" x1="{self.X(x):.1f}" x2="{self.X(x):.1f}" y1="{self.h - Bm}" y2="{self.h - Bm + 5}"/>')
            self.out.append(f'<text class="tick" x="{self.X(x):.1f}" y="{self.h - Bm + 18}" text-anchor="middle">{fr(x, 1) if isinstance(x, float) else x}</text>')
        self.out.append(f'<line class="axis" x1="{L}" x2="{self.w - Rr}" y1="{self.h - Bm}" y2="{self.h - Bm}"/>')
        self.out.append(f'<text class="lab" x="{(L + self.w - Rr) / 2:.0f}" y="{self.h - 8}" text-anchor="middle">{xlabel}</text>')
        self.out.append(f'<text class="lab" x="14" y="{(T + self.h - Bm) / 2:.0f}" text-anchor="middle" transform="rotate(-90 14 {(T + self.h - Bm) / 2:.0f})">{ylabel}</text>')

    def line(self, xs, ys, cls, width=1.6, dash=None, cut=False):
        """`cut`: stop the line at the first point under the frame instead of flattening it on the bottom edge."""
        y0, y1 = self.b[2:]
        pts = []
        for x, y in zip(xs, ys):
            if y is None or y != y or (self.logy and y <= 0):
                continue
            if cut and y < y0:
                break
            pts.append((x, min(max(y, y0), y1)))
        if len(pts) < 2:
            return
        d = " ".join(f"{'M' if i == 0 else 'L'}{self.X(x):.1f},{self.Y(y):.1f}" for i, (x, y) in enumerate(pts))
        extra = f' stroke-dasharray="{dash}"' if dash else ""
        self.out.append(f'<path class="s {cls}" d="{d}" fill="none" stroke-width="{width}"{extra}/>')

    def hline(self, y, cls="ref", label=None, anchor="end"):
        L, Rr = self.m[:2]
        self.out.append(f'<line class="{cls}" x1="{L}" x2="{self.w - Rr}" y1="{self.Y(y):.1f}" y2="{self.Y(y):.1f}"/>')
        if label:
            x = self.w - Rr - 4 if anchor == "end" else L + 6
            self.out.append(f'<text class="note" x="{x}" y="{self.Y(y) - 5:.1f}" text-anchor="{anchor}">{label}</text>')

    def vline(self, x, label=None, cls="ref"):
        T, Bm = self.m[2:]
        self.out.append(f'<line class="{cls}" x1="{self.X(x):.1f}" x2="{self.X(x):.1f}" y1="{T}" y2="{self.h - Bm}"/>')
        if label:
            self.out.append(f'<text class="note" x="{self.X(x) + 4:.1f}" y="{T + 11}" text-anchor="start">{label}</text>')

    def band(self, xa, xb, label=None):
        T, Bm = self.m[2:]
        self.out.append(f'<rect class="band" x="{self.X(xa):.1f}" y="{T}" width="{self.X(xb) - self.X(xa):.1f}" height="{self.h - Bm - T}"/>')
        if label:
            self.out.append(f'<text class="note" x="{self.X(xa) + 4:.1f}" y="{self.h - Bm - 6}" text-anchor="start">{label}</text>')

    def text(self, x, y, s, cls="note", anchor="start"):
        self.out.append(f'<text class="{cls}" x="{self.X(x):.1f}" y="{self.Y(y):.1f}" text-anchor="{anchor}">{s}</text>')

    def svg(self, title):
        return (f'<svg viewBox="0 0 {self.w} {self.h}" role="img" aria-label="{title}" class="chart">'
                + "".join(self.out) + "</svg>")


def legend(items):
    return '<div class="legend">' + "".join(f'<span><i class="sw {c}"></i>{t}</span>' for c, t in items) + "</div>"


def fig_spectre():
    c = Chart(1, 64, -0.22, 0.22, h=330)
    c.axes([1, 8, 16, 24, 32, 40, 48, 56, 64], [-0.2, -0.1, 0, 0.1, 0.2], "rang de la direction (de la plus étirée à la plus écrasée)",
           "taux par image")
    c.hline(0, "zero")
    for b in B:
        sp = b["opt42"]["spectrum"][:64]
        c.line(range(1, len(sp) + 1), sp, "lewm", 1.6, cut=True)
    if "J0_a0q_s0" in M:
        sp = M["J0_a0q_s0"]["opt42"]["spectrum"]
        c.line(range(1, 65), sp, "j0", 1.8, "5 3")
    for a in A:
        c.line(range(1, 65), a["opt42"]["spectrum"], "lehami", 1.4)
    lt = A[0]["opt42"]["lam_true"]
    c.out.append(f'<circle class="truth" cx="{c.X(1):.1f}" cy="{c.Y(lt):.1f}" r="4"/><circle class="truth" cx="{c.X(2):.1f}" cy="{c.Y(-lt):.1f}" r="4"/>')
    c.text(4, lt + 0.045, "vrai pendule : 2 directions", "note")
    c.text(6, -0.185, "LeWM : toutes ses autres directions sont sous −0,2 par image (hors cadre)", "note")
    return c.svg("Spectres de Lyapunov le long du plan optimal") + legend(
        [("lehami", f"LeHami, J1 ({len(A)} graines)"), ("j0", "LeHami, J0 (1 graine)"),
         ("lewm", f"LeWM jumeau, J1 ({len(B)} graines, 64 premières directions sur 192)"), ("truth", "vrai pendule")])


def fig_sens():
    c = Chart(0, 81, 0.1, 3000, logy=True, h=320)
    c.axes([0, 9, 21, 42, 60, 81], [0.1, 1, 10, 100, 1000], "âge du couple (images avant la fin du plan)",
           "réponse du modèle ÷ réponse vraie", ylab=lambda y: fr(y, 1) if y < 1 else f"{y:.0f}")
    c.hline(1, "zero", "modèle = vrai pendule")
    for rows, cls in ((B, "lewm"), (A, "lehami")):
        for r in rows:
            rp = r["zero81"]["resp"]
            ratio = [s / t if t > 0 else None for s, t in zip(rp["sens_curve"], rp["true_curve"])]
            c.line(rp["age"], ratio, cls, 1.4)
    return c.svg("Réponse aux couples selon leur âge") + legend(
        [("lehami", "LeHami, J1"), ("lewm", "LeWM jumeau, J1")])


def fig_err():
    c = Chart(1, 81, 0.003, 6, logy=True, h=320)
    c.band(1, 8, "8 pas supervisés")
    c.axes([1, 8, 20, 42, 60, 81], [0.01, 0.1, 1], "image du déroulé (plan nul : le pendule oscille doucement en bas)",
           "écart au vrai état (unité du coût)", ylab=lambda y: fr(y, 2))
    c.hline(2, "ref", "2 = deux états sans rapport")
    for rows, cls in ((B, "lewm"), (A, "lehami")):
        for r in rows:
            c.line(range(1, 82), r["zero81"]["err_pos_curve"], cls, 1.4)
    return c.svg("Écart au vrai état le long du plan nul") + legend([("lehami", "LeHami, J1"), ("lewm", "LeWM jumeau, J1")])


def fig_sweep():
    sw = R["sweep"]
    x = sw["lags_rad"]
    c = Chart(0, 1.6, 0, 2.6, h=320)
    c.axes([0.0, 0.2, 0.4, 0.63, 0.8, 1.2, 1.6], [0, 0.5, 1, 1.5, 2, 2.5], "rotation du pendule entre deux images (rad)",
           "distance entre les deux latents (0 à 2)", ylab=lambda y: fr(y, 1))
    c.vline(0.63, "passage en bas à la levée : 0,63 rad par image")
    c.hline(2, "ref", "2 = sans rapport")
    for name, d in sw["models"].items():
        cls = {"J0_a0q": "j0", "J1_a0q": "lehami", "J1_b0s": "lewm", "J0_b0s": "lewm0"}[name[:6]]
        c.line(x, d["dist"], cls, 1.8 if name.startswith("J0") else 1.3, "5 3" if name.startswith("J0") else None)
    return c.svg("Vitesse du latent quand le pendule tourne") + legend(
        [("j0", "LeHami, J0"), ("lehami", "LeHami, J1"), ("lewm0", "LeWM, J0"), ("lewm", "LeWM, J1")])


# ---------- tables ----------
def table_seeds():
    rows = []
    for name in [f"J1_a0q_s{s}" for s in range(5)] + ["J0_a0q_s0"] + [f"J1_b0s_s{s}" for s in range(5)] + ["J0_b0s_s0"]:
        if name not in M:
            continue
        m = M[name]
        o, z = m["opt42"], m["zero81"]
        mo = m["modes"]
        jal, arm, seed = name.split("_")
        label = f"{'LeHami' if arm == 'a0q' else 'LeWM jumeau'} · {jal} · graine {seed[1:]}"
        rows.append(
            f"<tr class=\"{'r-' + arm}\"><th scope=\"row\">{label}</th><td>{fr(o['lam_max'], 3)}</td><td>{o['n_pos']:.0f}</td>"
            f"<td>{fr(z['lam_max'], 3)}</td><td>{fr(z['resp']['sens_rate'], 3)}</td>"
            f"<td>{fr(z['resp']['oldest_model'] / z['resp']['oldest_true'], 1)}</td>"
            + (f"<td>{mo['K_neg']:.0f}</td><td>{mo['V_neg']:.0f}</td><td>{mo['saddle']:.0f}</td>" if mo else "<td>–</td><td>–</td><td>–</td>")
            + "</tr>")
    return "".join(rows)


def table_onestep():
    rows = []
    order = ["J0_a0q_s0", "J0_b0s_s0"] + [f"a0q_s{s}" for s in range(5)] + [f"b0s_s{s}" for s in range(5)]
    for name in order:
        if name not in R["onestep"]:
            continue
        d = R["onestep"][name]
        j0 = name.startswith("J0")
        arm, seed = name.replace("J0_", "").split("_")
        label = f"{'LeHami' if arm == 'a0q' else 'LeWM jumeau'} · {'J0' if j0 else 'J1'} · graine {seed[1:]}"
        cells = ""
        for b in d["by_speed"][1:]:
            cells += f"<td>{fr(b['model'] / b['keep'])}</td>"
        drift = d["by_speed"][3]
        cells += f"<td>{fr(drift['drift'] / drift['keep']) if 'drift' in drift else '–'}</td>"
        rows.append(f"<tr class=\"r-{arm}\"><th scope=\"row\">{label}</th>{cells}</tr>")
    return "".join(rows)


def values():
    a0 = A[0]
    v = {}
    v["n_a"], v["n_b"] = len(A), len(B)
    for fam in ("opt42", "zero81", "rand81", "val_ep"):
        v[f"lam_{fam}"] = span(A, lambda r: r[fam]["lam_max"], 3)
        v[f"npos_{fam}"] = span(A, lambda r: r[fam]["n_pos"], 0)
        v[f"true_{fam}"] = fr(a0[fam]["lam_true"], 3)
        v[f"err8_{fam}"] = span(A, lambda r: r[fam]["err_pos"]["8"])
        v[f"err42_{fam}"] = span(A, lambda r: r[fam]["err_pos"]["42"])
        v[f"off42_{fam}"] = span(A, lambda r: r[fam]["off_model"]["42"], 1)
    v["lam_all_lo"] = fr(min(r[f]["lam_max"] for r in A for f in ("opt42", "zero81", "rand81", "val_ep")), 2)
    v["lam_all_hi"] = fr(max(r[f]["lam_max"] for r in A for f in ("opt42", "zero81", "rand81", "val_ep")), 2)
    v["npos_all"] = f"{min(r[f]['n_pos'] for r in A for f in ('opt42', 'zero81', 'rand81', 'val_ep')):.0f} à {max(r[f]['n_pos'] for r in A for f in ('opt42', 'zero81', 'rand81', 'val_ep')):.0f}"
    ls = max(abs(r[f]["lam_sum"]) for r in A for f in ("opt42", "zero81", "rand81"))
    e = int(math.floor(math.log10(ls)))
    v["lam_sum"] = f"{ls / 10 ** e:.0f} × 10<sup>−{-e}</sup>"
    lam_mid = float(np.median([r["opt42"]["lam_max"] for r in A]))
    v["lam_mid"] = fr(lam_mid, 2)
    v["stretch_pct"] = fr(100 * (math.exp(lam_mid) - 1), 0)
    v["stretch42"] = fr(math.exp(lam_mid * 42), 0)
    v["stretch81"] = fr(math.exp(lam_mid * 81), 0)
    v["true42"] = fr(math.exp(a0["opt42"]["lam_true"] * 42), 1)
    v["rate_opt"] = span(A, lambda r: r["opt42"]["resp"]["sens_rate"], 2)
    v["rate_zero"] = span(A, lambda r: r["zero81"]["resp"]["sens_rate"], 2)
    v["rate_true_opt"] = span(A, lambda r: r["opt42"]["resp"]["true_rate"], 3)
    v["rate_true_zero"] = span(A, lambda r: r["zero81"]["resp"]["true_rate"], 3)
    v["cos_opt"] = span(A, lambda r: r["opt42"]["resp"]["cos"])
    v["cos_zero"] = span(A, lambda r: r["zero81"]["resp"]["cos"])
    v["trace_zero"] = span(A, lambda r: r["zero81"]["resp"]["trace_ratio"], 1)
    v["trace_rand"] = span(A, lambda r: r["rand81"]["resp"]["trace_ratio"], 1)
    v["oldest_zero"] = span(A, lambda r: r["zero81"]["resp"]["oldest_model"] / r["zero81"]["resp"]["oldest_true"], 0)
    v["err1_plans"] = span(A, lambda r: r["opt42"]["err_pos"]["1"])
    v["err8_zero"] = span(A, lambda r: r["zero81"]["err_pos"]["8"])
    v["err42_zero"] = span(A, lambda r: r["zero81"]["err_pos"]["42"])
    v["err81_zero"] = span(A, lambda r: r["zero81"]["err_pos"]["81"])
    v["err42_val"] = span(A, lambda r: r["val_ep"]["err_pos"]["42"])
    v["off42_val"] = span(A, lambda r: r["val_ep"]["off_model"]["42"], 1)
    v["trace_j0_zero"] = fr(M["J0_a0q_s0"]["zero81"]["resp"]["trace_ratio"])
    v["offtrue"] = fr(max(max(r[f]["off_true"].values()) for r in A for f in ("opt42", "zero81", "rand81")), 3)
    for k in ("saddle", "K_neg", "V_neg", "flip"):
        v[k] = span(A, lambda r: r["modes"][k], 0)
    v["growth"] = span(A, lambda r: 100 * (r["modes"]["max_growth"] - 1), 0)
    j0 = M["J0_a0q_s0"]
    v["j0_lam"] = span([j0], lambda r: r["opt42"]["lam_max"], 3) if False else f"{fr(min(j0[f]['lam_max'] for f in ('opt42', 'zero81', 'rand81')), 3)} à {fr(max(j0[f]['lam_max'] for f in ('opt42', 'zero81', 'rand81')), 3)}"
    v["j0_npos"] = f"{max(j0[f]['n_pos'] for f in ('opt42', 'zero81', 'rand81')):.0f}"
    v["j0_growth"] = fr(100 * (j0["modes"]["max_growth"] - 1), 1)
    v["j0_K_neg"], v["j0_V_neg"] = f"{j0['modes']['K_neg']:.0f}", f"{j0['modes']['V_neg']:.0f}"
    v["j0_cos"] = f"{fr(min(j0[f]['resp']['cos'] for f in ('opt42', 'zero81', 'rand81')))} à {fr(max(j0[f]['resp']['cos'] for f in ('opt42', 'zero81', 'rand81')))}"
    v["j0_trace"] = f"{fr(min(j0[f]['resp']['trace_ratio'] for f in ('opt42', 'zero81', 'rand81')))} à {fr(max(j0[f]['resp']['trace_ratio'] for f in ('opt42', 'zero81', 'rand81')))}"
    if B:
        v["b_lam"] = f"{fr(min(r[f]['lam_max'] for r in B for f in ('opt42', 'zero81')), 3)} à {fr(max(r[f]['lam_max'] for r in B for f in ('opt42', 'zero81')), 3)}"
        v["b_npos"] = f"{max(r[f]['n_pos'] for r in B for f in ('opt42', 'zero81')):.0f}"
        v["b_fast"] = span(B, lambda r: float((np.array(r["opt42"]["spectrum"]) < -0.3).sum()), 0)
        v["b_npos_txt"] = "aucun taux positif" if v["b_npos"] == "0" else "au plus un taux positif"
        v["b_lam_opt_max"] = fr(max(r["opt42"]["lam_max"] for r in B), 3)
        v["b_true_opt"] = fr(B[0]["opt42"]["lam_true"], 3)
        v["b_oldest_zero"] = span(B, lambda r: r["zero81"]["resp"]["oldest_model"] / r["zero81"]["resp"]["oldest_true"], 1)
        v["b_trace_zero"] = span(B, lambda r: r["zero81"]["resp"]["trace_ratio"], 1)
        cs = [c for r in B for c in r["opt42"]["resp"]["cos_by_start"]]
        v["b_cos_good"] = f"{fr(max(cs))}"
        v["b_cos_lo"], v["b_cos_hi"] = fr(min(cs)), fr(max(cs))
        e42 = [e for r in B for e in r["opt42"]["err42_by_start"]]
        v["b_err42_lo"], v["b_err42_hi"] = fr(min(e42), 1), fr(max(e42), 1)
        v["b_err8"] = span(B, lambda r: r["opt42"]["err_pos"]["8"])
        v["b_err8_zero"] = span(B, lambda r: r["zero81"]["err_pos"]["8"])
        v["b_err81_zero"] = span(B, lambda r: r["zero81"]["err_pos"]["81"])
        v["b_err42_val"] = span(B, lambda r: r["val_ep"]["err_pos"]["42"])
        v["b_off42"] = span(B, lambda r: r["opt42"]["off_model"]["42"])
        v["b_off42_val"] = span(B, lambda r: r["val_ep"]["off_model"]["42"])
        v["b_starts"] = str(B[0]["n_starts"])
    O = R["onestep"]
    oa = [O[k] for k in O if k.startswith("a0q")]
    ob = [O[k] for k in O if k.startswith("b0s")]
    v["n_oa"], v["n_ob"] = len(oa), len(ob)
    v["os_a"] = span(oa, lambda d: d["all"]["model"])
    v["os_a_keep"] = span(oa, lambda d: d["all"]["keep"])
    v["os_b"] = span(ob, lambda d: d["all"]["model"])
    v["os_b_keep"] = span(ob, lambda d: d["all"]["keep"])
    fast = lambda d, k: d["by_speed"][3][k] / d["by_speed"][3]["keep"]  # noqa: E731
    v["os_a_fast"] = span(oa, lambda d: fast(d, "model"))
    v["os_b_fast"] = span(ob, lambda d: fast(d, "model"))
    v["drift_a_fast"] = span(oa, lambda d: fast(d, "drift"), 1)
    v["os_j0_fast"] = fr(fast(O["J0_a0q_s0"], "model"))
    v["drift_j0_fast"] = fr(fast(O["J0_a0q_s0"], "drift"))
    v["keep_a_fast"] = span(oa, lambda d: d["by_speed"][3]["keep"])
    v["keep_b_fast"] = span(ob, lambda d: d["by_speed"][3]["keep"])
    S = R["sweep"]["models"]
    i02, i06 = R["sweep"]["lags_rad"].index(0.2), R["sweep"]["lags_rad"].index(0.6)
    sa = [S[k] for k in S if k.startswith("J1_a0q")]
    sb = [S[k] for k in S if k.startswith("J1_b0s")]
    v["rank_j0a"], v["rank_j0b"] = fr(S["J0_a0q_s0"]["rank"], 1), fr(S["J0_b0s_s0"]["rank"], 1)
    v["rank_a"], v["rank_b"] = span(sa, lambda d: d["rank"], 1), span(sb, lambda d: d["rank"], 1)
    v["d06_j0a"], v["d06_a"], v["d06_b"] = fr(S["J0_a0q_s0"]["dist"][i06]), span(sa, lambda d: d["dist"][i06]), span(sb, lambda d: d["dist"][i06])
    v["d02_j0a"], v["d02_a"], v["d02_b"] = fr(S["J0_a0q_s0"]["dist"][i02]), span(sa, lambda d: d["dist"][i02]), span(sb, lambda d: d["dist"][i02])
    man = [d for d in R["manifold"].values() if "K_cos" in d]
    v["n_man"] = len(man)
    v["K_cos"], v["K_ratio"] = span(man, lambda d: d["K_cos"]), span(man, lambda d: d["K_ratio"])
    v["proj8"] = span(man, lambda d: d["proj_err"]["8"])
    v["proj42"] = span(man, lambda d: d["proj_err"]["42"])
    v["kicked"] = span(man, lambda d: d["kicked"], 3)
    return v


def main():
    v = values()
    v.update(fig_spectre=fig_spectre(), fig_sens=fig_sens(), fig_err=fig_err(), fig_sweep=fig_sweep(),
             table_seeds=table_seeds(), table_onestep=table_onestep())
    html = (HERE / "regard_j1_texte.html").read_text()
    missing = []
    for key, val in v.items():
        html = html.replace("{{" + key + "}}", str(val))
    import re
    missing = sorted(set(re.findall(r"\{\{(\w+)\}\}", html)))
    if missing:
        raise SystemExit(f"placeholders without a value: {missing}")
    (OUT / "regard_sld_j1.html").write_text(html)
    print("written", OUT / "regard_sld_j1.html", len(html), "bytes")


if __name__ == "__main__":
    main()
