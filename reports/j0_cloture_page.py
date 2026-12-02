"""Data of the page's figure on the one-step error (closing J0): runs/j0_close/j0_close.json -> docs/figures/lawm-j0-cloture.js.

    uv run python reports/j0_cloture_page.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
r = json.loads((ROOT / "runs" / "j0_close" / "j0_close.json").read_text())
g = r["geometry"]
ORDER = [4, 5, 6, 7, 0, 1, 2, 3, 4]  # sectors from -180° to 180°, 0 = bottom, the top closes both ends
DEG = [-180, -135, -90, -45, 0, 45, 90, 135, 180]
out = {"vitesse": ["< 1", "1 – 2", "2 – 3", "3 – 5", "≥ 5"], "angle": DEG, "n": g["n_instants"], "episodes": g["n_episodes"],
       "ratio": {k: g["lat"][k] for k in ("a", "b", "a_over_b")}}
for arm in ("a0q", "b0s"):
    sp = [t["median"] for t in g["by_speed"][arm]["lat"]]
    se = [t["median"] for t in g["by_sector"][arm]["lat"]]
    out[arm] = {"vitesse": [v / sp[0] for v in sp], "angle": [se[k] / se[0] for k in ORDER]}
text = ("/* Généré par reports/j0_cloture_page.py à partir de runs/j0_close/j0_close.json. Ne pas éditer. */\n"
        "window.LAWMJ0C = " + json.dumps(out) + ";\n")
(ROOT / "docs" / "figures" / "lawm-j0-cloture.js").write_text(text)
print(json.dumps({a: {k: [round(v, 2) for v in out[a][k]] for k in ("vitesse", "angle")} for a in ("a0q", "b0s")}))
