"""Build the diagnostic article from its numbers: reports/diagnostic_echec/diagnostic_sld.html.

    .venv/bin/python reports/diagnostic_echec_page.py     # rerun when an evaluation arrives; missing counts show "à venir"

Text: reports/diagnostic_echec/texte.html, with {{keys}} filled here. Numbers: runs/diagnostic_echec/*.json (the four
tests and R), the closed-loop counts of the evaluations (conditions.jsonl). Rules: reports/diagnostic_echec/regles.md.
"""
from __future__ import annotations

import collections
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS, REP = ROOT / "runs" / "diagnostic_echec", ROOT / "reports" / "diagnostic_echec"
EVALS = {"J1b": ROOT / "runs/j1bis_eval/J1b/eval_j1/conditions.jsonl", "J1K": ROOT / "runs/j1bis_eval/J1/eval_j1/conditions.jsonl",
         "J1": ROOT / "runs/j1_eval/eval_j1/conditions.jsonl"}
# model name -> (evaluation, arm in that evaluation, family, label)
MODELS = {"V": ("J1b", "a0q", "lehami", "V"), "VK": ("J1b", "a0qK", "lehami", "VK"), "K": ("J1K", "a0qK", "lehami", "K"),
          "B": ("J1b", "b0s", "lewm", "B"), "a0qJ1": ("J1", "a0q", "lehami", "a0q J1"),
          "b0sJ1": ("J1", "b0s", "lewm", "b0s J1"), "b3f": ("J1", "b3f", "lewm", "b3f J1")}
UNSEEN = [("V", 1), ("V", 2), ("VK", 1), ("VK", 2), ("B", 1), ("B", 2), ("K", 0), ("K", 1), ("K", 2)]


def held_totals():
    tot, n = collections.Counter(), collections.Counter()
    for ev, f in EVALS.items():
        if f.exists():
            for line in f.read_text().splitlines():
                r = json.loads(line)
                tot[(ev, r["arm"], r["seed"])] += r["held"]
                n[(ev, r["arm"], r["seed"])] += 1
    return {k: v for k, v in tot.items() if n[k] == 40}


def recog(name, seed):
    f = RUNS / f"{name}_s{seed}.json"
    if not f.exists():
        return None
    r = json.loads(f.read_text())
    if "recog_ratio" in r.get("t2", {}):
        return r["t2"]["recog_ratio"]
    raw = json.loads((RUNS / f"{name}_s{seed}_raw.json").read_text())["t2"]
    return float(np.median([q["j_pred"]["u*"] / max(q["j_pred"]["0.0u*"], 1e-9) for q in raw]))


def rows():
    H = held_totals()
    out = []
    for name, (ev, arm, fam, lab) in MODELS.items():
        for s in range(3):
            R = recog(name, s)
            if R is None:
                continue
            res = json.loads((RUNS / f"{name}_s{s}.json").read_text())
            out.append(dict(name=name, seed=s, fam=fam, lab=lab, R=R, held=H.get((ev, arm, s)),
                            jdown=res.get("t3", {}).get("j_down", float("nan")) / res["tau"], unseen=(name, s) in UNSEEN))
    return out


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def fr(x, d=2):
    return "à venir" if x is None else f"{x:.{d}f}".replace(".", ",")


def scatter(rs):
    """R (log) against held episodes over 40 conditions (square-root scale)."""
    W, Hh, L, B, T, Rm = 640, 340, 58, 44, 16, 16
    xs = lambda R: L + (math.log10(R) - math.log10(0.1)) / (math.log10(4) - math.log10(0.1)) * (W - L - Rm)
    ys = lambda h: Hh - B - math.sqrt(h) / math.sqrt(130) * (Hh - B - T)
    g = [f'<svg class="chart" viewBox="0 0 {W} {Hh}" role="img" aria-label="R contre épisodes tenus">']
    for h in (0, 5, 20, 50, 120):
        y = ys(h)
        g.append(f'<line class="grid" x1="{L}" x2="{W - Rm}" y1="{y:.1f}" y2="{y:.1f}"/>'
                 f'<text class="tick" x="{L - 8}" y="{y + 4:.1f}" text-anchor="end">{h}</text>')
    for R in (0.1, 0.2, 0.5, 1, 2, 4):
        x = xs(R)
        g.append(f'<line class="grid" x1="{x:.1f}" x2="{x:.1f}" y1="{T}" y2="{Hh - B}"/>'
                 f'<text class="tick" x="{x:.1f}" y="{Hh - B + 16}" text-anchor="middle">{fr(R, 1) if R < 1 else int(R)}</text>')
    x1 = xs(1)
    g.append(f'<line class="ref" x1="{x1:.1f}" x2="{x1:.1f}" y1="{T}" y2="{Hh - B}"/>'
             f'<text class="note" x="{x1 + 5:.1f}" y="{T + 12}">R = 1 : pas mieux que rien</text>')
    g.append(f'<text class="lab" x="{(L + W) / 2:.0f}" y="{Hh - 6}" text-anchor="middle">R = coût prédit du vrai plan optimal ÷ coût prédit du plan nul (échelle log)</text>'
             f'<text class="lab" x="14" y="{(Hh - B) / 2:.0f}" transform="rotate(-90 14 {(Hh - B) / 2:.0f})" text-anchor="middle">épisodes tenus, 40 conditions</text>')
    for r in rs:
        if r["held"] is None:
            continue
        col = "var(--lehami)" if r["fam"] == "lehami" else "var(--lewm)"
        x, y = xs(min(max(r["R"], 0.1), 4)), ys(r["held"])
        fill = "var(--panel)" if r["unseen"] else col
        g.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5.5" fill="{fill}" stroke="{col}" stroke-width="2"/>'
                 f'<text class="note" x="{x + 8:.1f}" y="{y + (16 if r["unseen"] else -6):.1f}">{r["lab"]} g{r["seed"]}</text>')
    g.append("</svg>")
    return "".join(g)


def table(rs):
    head = ("<table><thead><tr><th class='l'>Modèle</th><th>Graine</th><th>R</th><th>« en bas » ÷ τ</th>"
            "<th>Tenus (40 conditions)</th><th class='l'>Vu avant de prédire</th></tr></thead><tbody>")
    body = []
    for r in sorted(rs, key=lambda r: r["R"]):
        cls = "r-a0q" if r["fam"] == "lehami" else "r-b0s"
        blind = '<span class="v bad">' + fr(r["jdown"]) + "</span>" if r["jdown"] < 1 else fr(r["jdown"], 1)
        body.append(f"<tr class='{cls}'><th scope='row'>{r['lab']}</th><td>{r['seed']}</td><td>{fr(r['R'])}</td><td>{blind}</td>"
                    f"<td>{'à venir' if r['held'] is None else r['held']}</td><td class='l'>{'non' if r['unseen'] else 'oui'}</td></tr>")
    return head + "".join(body) + "</tbody></table>"


def predictions(rs):
    un = [r for r in rs if r["unseen"] and r["held"] is not None]
    k = {"n_unseen_done": str(len(un))}
    if len(un) >= 3:
        rho = spearman([r["R"] for r in un], [r["held"] for r in un])
        k["pr1"] = (("" if len(un) == 9 else f"partiel, {len(un)} modèles sur 9 : ") + f"ρ = {fr(rho)}".replace("-", "−")
                    + ("" if len(un) < 9 else (" : tenue" if rho <= -0.5 else " : réfutée")))
    else:
        k["pr1"] = "à venir"
    if not un:
        k["pr2"] = "à venir"
        return k
    hi = [r for r in un if r["R"] >= 1]
    lo = [r for r in un if r["R"] <= 0.5]
    ok_hi = [r for r in hi if r["held"] <= 2]
    ok_lo = [r for r in lo if r["held"] >= 5]
    k["pr2"] = (f"R ≥ 1 : {len(ok_hi)} sur {len(hi)} tiennent au plus 2 ; R ≤ 0,5 : {len(ok_lo)} sur {len(lo)} tiennent au moins 5"
                + ((" (partiel, " + str(len(un)) + " sur 9)") if len(un) < 9 and len(ok_hi) == len(hi) and len(ok_lo) == len(lo)
                   else " (tenue)" if len(ok_hi) == len(hi) and len(ok_lo) == len(lo) else " (réfutée)"))
    return k


def main():
    rs = rows()
    keys = {"scatter": scatter(rs), "table_r": table(rs), **predictions(rs)}
    text = (REP / "texte.html").read_text()
    for k, v in keys.items():
        text = text.replace("{{" + k + "}}", v)
    style = (REP / "_style.html").read_text()
    html = ("<title>Pourquoi LeHami échoue encore</title>\n<meta name='claude:viewport-fit-sides' content='cover'>\n"
            + (REP / "_fonts.html").read_text() + style + "\n<div class='wrap'>\n" + text + "</div>\n")  # the Artifact skeleton adds doctype, head and body
    (REP / "diagnostic_sld.html").write_text(html)
    left = [line for line in html.splitlines() if "{{" in line]
    print("écrit", REP / "diagnostic_sld.html", "| clés non remplies :", len(left))


if __name__ == "__main__":
    main()
