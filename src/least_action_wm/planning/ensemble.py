"""Pessimistic ensemble of world models for the planner (step 8 of reports/diagnostic_cause/regles.md).

Seeds of one arm do not share a latent space, so their disagreement is measured on the goal cost: each member's cost
is rescaled by mean(j_down) / j_down_k (j_down_k = the member's cost of the pendulum hanging at rest), then

    J_beta(u) = mean_k J_k(u) + beta * std_k J_k(u) + effort(u)

The effort term is added once. `EnsembleWorld` has the interface eval_j1.run expects from a world (gradient planner
only: no `grasp`).
"""
from __future__ import annotations

import torch

from least_action_wm.planning.cost import effort_cost


class EnsembleWorld:
    dtype = torch.float32

    def __init__(self, worlds, j_down, beta, mutant=None):
        assert len({(w.n_frames, w.n_past) for w in worlds}) == 1, "members must see the same frames and past"
        self.worlds, self.beta, self.mutant = list(worlds), float(beta), mutant
        self.n_frames, self.n_past = self.worlds[0].n_frames, self.worlds[0].n_past
        jd = torch.as_tensor(j_down, dtype=torch.float32)
        self.scale = jd.mean() / jd

    def costs(self, th_hist, past, h, rows_per_ep):
        """u (B, N) -> rescaled goal costs (K members, B), effort left out."""
        objs = [w.objective(th_hist, None, past, h, 0.0, rows_per_ep) for w in self.worlds]
        return lambda u: torch.stack([o(u) * s for o, s in zip(objs, self.scale)])

    def spread(self, C):
        """Standard deviation over the members (ddof 0); the small floor keeps the gradient finite when they agree."""
        if self.mutant == "ecart_lignes":  # realistic slip: std over the batch rows instead of the members
            return (C.var(1, unbiased=False, keepdim=True) + 1e-12).sqrt().expand_as(C)[0]
        return (C.var(0, unbiased=False) + 1e-12).sqrt()

    def objective(self, th_hist, s_now, past, h, lam, rows_per_ep):
        f = self.costs(th_hist, past, h, rows_per_ep)

        def obj(u):
            C = f(u)
            return C.mean(0) + self.beta * self.spread(C) + effort_cost(u, lam)
        return obj
