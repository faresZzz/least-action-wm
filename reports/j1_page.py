"""Data of the J1 figure of the least-action-wm page, from runs/j1_analyse/summary.json -> docs/figures/lawm-j1-donnees.js.

    .venv/bin/python reports/j1_page.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
S = json.loads((ROOT / "runs" / "j1_analyse" / "summary.json").read_text())
HS, PLANNERS = (9, 21, 42, 81), ("gd", "cem", "cem_lehami", "grasp")
out = {"H": list(HS), "planners": {"gd": "Gradient", "cem": "CEM au même budget", "cem_lehami": "CEM de LeHami",
                                   "grasp": "GRASP"},
       "arms": {"a0q": "LeHami", "b0s": "LeWM b0s (jumeau)", "b3f": "LeWM b3f", "oracle": "Oracle (plafond)"},
       "plancher": S["floors"]["random"]["held_mean"], "gate": 5, "held": {}}
for p in PLANNERS:
    for arm in ("a0q", "b0s", "b3f"):
        out["held"][f"{arm}|{p}"] = [S["gate"]["table"][f"{arm}|{p}|{H}|0.1"] for H in HS]  # 5 seeds per H
    if all(f"{p}|1|{H}|0.1" in S["oracle"] for H in HS):
        out["held"][f"oracle|{p}"] = [[S["oracle"][f"{p}|1|{H}|0.1"]["held"]] for H in HS]
js = "/* Généré par reports/j1_page.py à partir de runs/j1_analyse/summary.json. Ne pas éditer. */\n"
(ROOT / "docs" / "figures" / "lawm-j1-donnees.js").write_text(js + "window.LAWMJ1 = " + json.dumps(out, ensure_ascii=False) + ";\n")
print("ok")
