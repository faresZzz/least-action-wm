"""Pessimistic ensemble (planning/ensemble.py). Each check passes on the real code and fails on the realistic mutant
`ecart_lignes` (std over the batch rows instead of the members), kept here (rule: every test proven both ways)."""
import pytest
import torch

from least_action_wm.planning.cost import effort_cost
from least_action_wm.planning.ensemble import EnsembleWorld


class FakeWorld:
    """A member whose goal cost is a fixed quadratic in u, scaled by `a`."""
    n_frames, n_past = 3, 0

    def __init__(self, a):
        self.a = a

    def objective(self, th_hist, s_now, past, h, lam, rows_per_ep):
        return lambda u: self.a * (u ** 2).sum(-1) + effort_cost(u, lam)


U = torch.tensor([[0.0, 1.0], [2.0, -1.0], [0.5, 0.5]])


def check_copies(mutant):
    """Three copies of one member: no disagreement, and J_beta is the member's own objective for every beta."""
    one = FakeWorld(2.0).objective(None, None, None, 6, 0.1, 1)(U)
    for beta in (0.0, 1.0, 3.0):
        ens = EnsembleWorld([FakeWorld(2.0)] * 3, [5.0, 5.0, 5.0], beta, mutant)
        C = ens.costs(None, None, 6, 1)(U)
        assert ens.spread(C).max() < 1e-5
        assert torch.allclose(ens.objective(None, None, None, 6, 0.1, 1)(U), one, atol=1e-5)


def check_disagreement(mutant):
    """Members 1, 2, 3 x the same cost, j_down equal: spread = std(1, 2, 3) x cost, mean = 2 x cost."""
    ens = EnsembleWorld([FakeWorld(a) for a in (1.0, 2.0, 3.0)], [4.0, 4.0, 4.0], 3.0, mutant)
    base = (U ** 2).sum(-1)
    std = torch.tensor([1.0, 2.0, 3.0]).std(unbiased=False)
    want = 2 * base + 3.0 * std * base + effort_cost(U, 0.1)
    assert torch.allclose(ens.objective(None, None, None, 6, 0.1, 1)(U), want, atol=1e-4)


def check_scale():
    """j_down puts members on one scale: a member twice as costly everywhere, with twice the j_down, agrees."""
    ens = EnsembleWorld([FakeWorld(1.0), FakeWorld(2.0)], [1.0, 2.0], 1.0)
    assert ens.spread(ens.costs(None, None, 6, 1)(U)).max() < 1e-5


def test_copies_and_disagreement():
    check_copies(None)
    check_disagreement(None)
    check_scale()


def test_mutant_std_over_rows_is_caught():
    with pytest.raises(AssertionError):
        check_copies("ecart_lignes")
    with pytest.raises(AssertionError):
        check_disagreement("ecart_lignes")


def test_gradient_finite_when_members_agree():
    u = U.clone().requires_grad_(True)
    EnsembleWorld([FakeWorld(2.0)] * 3, [1.0] * 3, 3.0).objective(None, None, None, 6, 0.1, 1)(u).sum().backward()
    assert torch.isfinite(u.grad).all()
