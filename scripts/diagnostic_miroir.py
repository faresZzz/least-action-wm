"""Exploratory (24/11, after test 3b): is V's position latent blind to the up/down mirror theta -> pi - theta?

    .venv/bin/python scripts/diagnostic_miroir.py V:0,V:1,V:2,VK:0,B:0,b3f:0,a0qJ1:0   # -> runs/diagnostic_echec/miroir.json

Normalised squared q distance (the cost's own sigma, mean over q dims) between still frames at theta and at its
up/down mirror pi - theta, its left/right mirror -theta, and a plain neighbour theta + 0.5.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("diagnostic_echec", ROOT / "scripts" / "diagnostic_echec.py")
D = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(D)

ANGLES = (0.0, 0.3, 0.6, 1.0, 1.3)


@torch.no_grad()
def distances(p):
    m = p.m
    sc = torch.clamp(m.sigma, min=m.sigma_min)[: m.d]

    def q(th):
        f = m.features(m.context([th] * m.n_frames))[0]
        return f[: m.d] / sc  # LeHami: q ; LeWM: the current latent z (first half of the cost features)
    out = []
    for a in ANGLES:
        qa = q(a)
        out.append(dict(theta=a, updown=float(((qa - q(np.pi - a)) ** 2).mean()),
                        leftright=float(((qa - q(-a)) ** 2).mean()) if a else None,
                        neighbour=float(((qa - q(a + 0.5)) ** 2).mean())))
    return out


if __name__ == "__main__":
    res = {}
    for item in sys.argv[1].split(","):
        n, s = item.split(":")
        r = distances(D.Probe(n, int(s)))
        res[item] = r
        print(item, " ".join(f"θ={x['theta']}: haut/bas {x['updown']:.3f} voisin {x['neighbour']:.3f}" for x in r),
              flush=True)
    (D.OUT / "miroir.json").write_text(json.dumps(res, indent=1))
