"""Model adapters on random-weight a0q, b0s and b3f (no checkpoint needed). Each check runs on the real code
(must pass) and on a broken version (must fail), rule 31."""
import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir

from least_action_wm.data.make_dataset import generate
from least_action_wm.models.dynamics import ROOT, LatentModel, lehami, render
from least_action_wm.planning.cost import expand_blocks, goal_cost

CONF = ROOT / "third_party" / "LeHami" / "lehami" / "training" / "configs"
ARMS = {"a0q": "phase2_lehami_sg_sep_conv_w1_swingup_exp079_a0q",
        "b0s": "phase0_lewm_ms_conv_w1_swingup_exp072_b0s",
        "b3f": "phase0_lewm_ms_conv_w3_free_swingup_exp099_b3f"}


@pytest.fixture(scope="module")
def models():
    lehami()  # puts LeHami's model package on the path
    from lehami.builders import REGISTRY
    out = {}
    with initialize_config_dir(config_dir=str(CONF), version_base=None):
        for arm, exp in ARMS.items():
            cfg = compose("config", overrides=[f"+experiment={exp}", "data.name=weak_pendulum"])
            torch.manual_seed(0)
            model = REGISTRY[cfg.model.name](cfg)[0].eval()
            with torch.no_grad():  # LeWM's AdaLN-zero starts with actions ignored: give zero-init weights a value
                for p in model.parameters():
                    if not p.any():
                        p.normal_(0.0, 0.05)
            out[arm] = LatentModel(model, cfg)
    return out


# ---------- rendering: the encoder must see the frames it is trained on ----------
def check_render(tmp_path, **kw):
    out = tmp_path / "mini.h5"
    generate(out, n_per_cell=2, seed=0)
    import h5py
    with h5py.File(out) as f:
        th, px = f["state"][:80, 0], f["pixels"][:80]
    assert np.array_equal(render(th, **kw), px), "rendered frames differ from the dataset's"


def test_render_matches_the_dataset(tmp_path):
    check_render(tmp_path)
    with pytest.raises(AssertionError):
        check_render(tmp_path, L_max=1.4)  # LeHami's planner default: a shorter rod than in our data


# ---------- contexts and rollouts ----------
def check_context(m, n_frames):
    ctx = m.context(np.linspace(0.0, 0.3, n_frames))
    traj = m.rollout(ctx, torch.zeros(2, 6), past=None if m.n_past == 0 else [0.0] * m.n_past)
    assert len(traj) == 6 + m.lag, "the rollout must reach the instant now + H"
    return ctx


@pytest.mark.parametrize("arm,frames,past", [("a0q", 4, 0), ("b0s", 3, 2), ("b3f", 5, 3)])
def test_context_needs_exactly_the_model_frames(models, arm, frames, past):
    m = models[arm]
    assert (m.n_frames, m.n_past) == (frames, past)
    check_context(m, frames)
    with pytest.raises(Exception):
        check_context(m, frames - 1)  # one frame short: no full stencil / history


# ---------- the planning cost is differentiable through the model ----------
def objective(m, N, detach=False):
    ctx = m.context(np.linspace(0.0, 0.3, m.n_frames))
    goal = m.goal()
    past = None if m.n_past == 0 else [0.0] * m.n_past

    def obj(u):
        if detach:  # broken on purpose: torques leave the graph (e.g. a numpy round trip)
            u = u.detach()
        traj = m.rollout(ctx, expand_blocks(u, 3 * N), past)
        return goal_cost(m.features(ctx, traj), goal, 1.0)
    return obj


def check_gradient(obj, N=4):
    u = (torch.arange(N, dtype=torch.float32) / N - 0.5).unsqueeze(0).requires_grad_(True)
    obj(u).sum().backward()
    g = u.grad[0] if u.grad is not None else torch.zeros(N)
    eps = 1e-2
    fd = torch.stack([(obj(u.detach() + eps * e) - obj(u.detach() - eps * e))[0] / (2 * eps)
                      for e in torch.eye(N).unsqueeze(1)])
    assert fd.abs().max() > 1e-6, "the cost does not depend on the torques at all"
    assert torch.allclose(g, fd, rtol=0.03, atol=0.01 * fd.abs().max().item()), (g, fd)


@pytest.mark.parametrize("arm", ARMS)
def test_cost_gradient_matches_finite_differences(models, arm):
    check_gradient(objective(models[arm], 4))
    with pytest.raises(AssertionError):
        check_gradient(objective(models[arm], 4, detach=True))


# ---------- sigma floor ----------
def check_floor(m, frac_override=None):
    g = torch.Generator().manual_seed(0)
    feats = torch.randn(500, 8, generator=g)
    feats[:, 2] *= 1e-4  # a coordinate that barely moves
    m.fit_sigma(feats)
    if frac_override is not None:
        m.sigma_min = frac_override
    w = 1 / torch.clamp(m.sigma, min=m.sigma_min) ** 2
    assert w.max() <= 1.01 / (0.1 * m.sigma.median()) ** 2, "a near-constant coordinate dominates the cost"


def test_sigma_floor_caps_dead_coordinates(models):
    m = models["b0s"]
    check_floor(m)
    assert m.sigma_min == pytest.approx(0.1 * float(m.sigma.median()))
    with pytest.raises(AssertionError):
        check_floor(m, frac_override=0.0)  # no floor


# ---------- one-step Jacobian: same as LeHami's eval_jacobian_volume ----------
def check_step_jacobian(m, shift=0.0):
    """Ours at torques a + shift against LeHami's at a; shift != 0 is the broken call (wrong torque paired)."""
    E = lehami("eval_jacobian_volume")
    ctx = m.context(np.linspace(0.0, 0.3, m.n_frames))
    a = torch.tensor([0.5, -1.0, 2.0][-m.h:])
    ours = m.step_jacobian(ctx, a + shift)
    if m.kind == "lehami":
        ref = E.jac_lehami(m.model, torch.cat(ctx, -1), m.model.action_encoder(a.view(1, 1, 1))[:, 0], None)
    else:
        ref = E.jac_lewm(m.model, ctx, m.model.action_encoder(a.view(1, -1, 1)))[2]
    assert torch.allclose(ours, ref, atol=1e-5), float((ours - ref).abs().max())


@pytest.mark.parametrize("arm", ARMS)
def test_step_jacobian_matches_lehami(models, arm):
    check_step_jacobian(models[arm])
    with pytest.raises(AssertionError):
        check_step_jacobian(models[arm], shift=1.5)
