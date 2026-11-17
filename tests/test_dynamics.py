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


# ---------- GRASP's block step: chained blocks must equal LeHami's rollout ----------
def chained(m, ctx, u, u_past, use_prev=True, use_last=True, hold=3):
    """Flat state after N blocks of `block_step` (u: (B, N) block torques), as GRASP chains them."""
    s, prev = m.flat(m.expand(ctx, len(u))), torch.full((len(u),), u_past)
    for b in range(u.shape[1]):
        last = torch.full((len(u),), b == u.shape[1] - 1)
        s = m.block_step(s, u[:, b], prev if use_prev else None, last if use_last else None, hold)
        prev = u[:, b]
    return s


@pytest.mark.parametrize("arm", ["a0q", "b0s", "b3f"])
def test_block_step_matches_the_rollout(models, arm):
    m = models[arm]
    torch.manual_seed(1)
    ctx = m.context(np.linspace(0.0, 0.3, m.n_frames))
    u, u_past = torch.rand(2, 4) * 8 - 4, 1.5
    with torch.no_grad():
        traj = m.rollout(ctx, expand_blocks(u, 12), past=None if m.n_past == 0 else [u_past] * m.n_past)
        ref = m.final_state(ctx, traj)
        assert torch.allclose(chained(m, ctx, u, u_past), ref, atol=1e-5)
        # broken on purpose: each model is caught by the defect that concerns it
        broken = {"a0q": dict(hold=1), "b0s": dict(use_prev=False), "b3f": dict(use_last=False)}[arm]
        assert not torch.allclose(chained(m, ctx, u, u_past, **broken), ref, atol=1e-5)


@pytest.mark.parametrize("arm", ["a0q", "b3f"])
def test_grasp_plans_on_a_model(models, arm):
    """GRASP on a model, end to end (block_step for the relaxed phase, the rollout for the sync and the choice):
    the goal is where a known plan u* leads, so the zero plan is away from it and GRASP must close part of the gap (random weights: torques act weakly)."""
    from least_action_wm.planning.grasp import plan_grasp
    m = models[arm]
    ctx = m.context(np.linspace(0.0, 0.3, m.n_frames))
    past = None if m.n_past == 0 else [0.5] * m.n_past
    with torch.no_grad():
        traj = m.rollout(ctx, expand_blocks(torch.tensor([[4.0, -4.0, 4.0, -4.0]]), 12), past)
        goal, goal_state = m.features(ctx, traj), m.final_state(ctx, traj)

    def obj(u):
        return goal_cost(m.features(ctx, m.rollout(ctx, expand_blocks(u, 12), past)), goal, 1.0)

    def plan(**kw):
        u, c, _ = plan_grasp(obj, m.block_step, m.flat(ctx), goal_state[0], 4, 4.0, lam=0.0, iters=5,
                             interval=8, sync_steps=2, u_past=0.5, generator=torch.Generator().manual_seed(0), **kw)
        return u, c
    zero = float(obj(torch.zeros(1, 4)))
    u, c = plan()
    assert u.abs().max() <= 4.0 and c < 0.9 * zero
    _, c_still = plan(lr_a=0.0, sync_lr=0.0)  # broken on purpose: actions never move
    assert not c_still < 0.9 * zero


# ---------- closing J0: LeHami's set is drawn with L_max = 1.4 m; one predictor step per row ----------
J0_SET = ROOT / "data" / "pendulum_swingup.h5"


@pytest.mark.skipif(not J0_SET.exists(), reason="LeHami's set is regenerated locally, not in git")
def test_render_matches_lehami_set_with_its_rod_scale():
    import h5py
    with h5py.File(J0_SET) as f:
        e = int(np.flatnonzero(f["length"][:] == 1.0)[0])  # a 1 m rod: L_max = 1 would draw it 1.4x too long
        o = int(f["ep_offset"][e])
        th, px, L, mass = f["state"][o:o + 80, 0], f["pixels"][o:o + 80], float(f["length"][e]), float(f["mass"][e])
    assert np.array_equal(render(th, L, mass, L_max=1.4), px)
    assert not np.array_equal(render(th, L, mass, L_max=1.0), px)  # broken: our weak set's scale


def one_step_vs_rollout(m, shift=0):
    """The batched one-step must equal the first step of LeHami's rollout; `shift` slides the torques (broken)."""
    ctx = m.context(np.linspace(0.0, 0.3, m.n_frames))
    full = [0.7, -1.2, 2.5, 0.4]  # torques at instants t-3 .. t, the last one driving the step
    with torch.no_grad():
        ref = m.rollout(ctx, torch.tensor([[full[-1], 0.0]]), past=full[-m.h:-1] or None)[0]
        ref = torch.cat(ref, -1) if m.kind == "lehami" else ref
        slots = torch.tensor([full[len(full) - m.h - shift:len(full) - shift]])  # shift = 1: off by one instant
        return torch.allclose(m.one_step(ctx, slots), ref, atol=1e-5)


@pytest.mark.parametrize("arm", ["a0q", "b0s"])
def test_one_step_matches_the_rollout(models, arm):
    assert one_step_vs_rollout(models[arm])
    assert not one_step_vs_rollout(models[arm], shift=1)  # broken: the wrong torques at the slots
