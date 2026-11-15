"""The Mac patch (patches/lehami_mps.diff): LeHami's flow gives the same gradients on MPS as on CPU.

Unpatched, autograd.grad(V.sum(), q) on MPS is wrong for batches >= 15, so batches 16 and 64 catch a regression.
"""
import copy

import pytest
import torch
from lehami.ham_flow import HamiltonianFlow, SeparableHamiltonianFlow

pytestmark = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs Apple MPS")

LATENT, ACTION, STEPS = 8, 2, 3


def grads(flow, q, p, u, dev):
    flow = copy.deepcopy(flow).to(dev).train()
    q, p, u = (t.to(dev).clone().requires_grad_() for t in (q, p, u))
    qn, pn = q, p
    for _ in range(STEPS):
        qn, pn = flow(qn, pn, u)
    loss = (qn**2).sum() + (pn**2).sum()
    loss.backward()
    out = {"q": q.grad, "p": p.grad, "u": u.grad}
    out.update({n: w.grad for n, w in flow.named_parameters() if w.grad is not None})
    return {k: v.detach().cpu() for k, v in out.items()}


@pytest.mark.parametrize("make", [
    lambda: SeparableHamiltonianFlow(LATENT, ACTION, hidden_dim=64, n_layers=2, dt=0.1),
    lambda: HamiltonianFlow(LATENT, ACTION, hidden_dim=64, n_layers=2, dt=0.1),
], ids=["separable_leapfrog", "stormer_verlet"])
@pytest.mark.parametrize("batch", [1, 16, 64])
def test_flow_gradients_cpu_vs_mps(make, batch):
    torch.manual_seed(0)
    flow = make()
    q, p, u = torch.randn(batch, LATENT), torch.randn(batch, LATENT), torch.randn(batch, ACTION)
    gc, gm = grads(flow, q, p, u, "cpu"), grads(flow, q, p, u, "mps")
    assert gc.keys() == gm.keys()
    for name in gc:
        rel = ((gc[name] - gm[name]).norm() / (gc[name].norm() + 1e-12)).item()
        assert rel < 1e-4, f"{name}: relative error {rel:.1e}"


def test_check_catches_the_unpatched_gradient():
    """Negative case: the same CPU/MPS comparison on the unpatched form grad(V.sum()) must exceed the threshold."""
    torch.manual_seed(0)
    mlp = torch.nn.Sequential(torch.nn.Linear(16, 256), torch.nn.Tanh(), torch.nn.Linear(256, 1, bias=False))

    def grad(dev, x):
        x = x.to(dev).requires_grad_()
        (g,) = torch.autograd.grad(copy.deepcopy(mlp).to(dev)(x).sum(), [x], create_graph=True)
        return g.detach().cpu()

    x = torch.randn(64, 16)
    gc, gm = grad("cpu", x), grad("mps", x)
    rel = ((gc - gm).norm() / gc.norm()).item()
    if rel < 1e-4:
        pytest.skip("this torch no longer has the MPS .sum() bug: the patch may be dropped")
    assert rel >= 1e-4
