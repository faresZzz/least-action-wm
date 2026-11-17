"""Model adapters (task 7): one interface over LeHami a0q, LeWM b0s / b3f.

Encoding and rollout go through LeHami's own code (`run_eval._encode_episode` / `_encode_z_lewm`, the causal
momentum stencil, and `plan_pendulum_swingup.latent_rollout`, which LeHami's tests pin to the training forward
pass). This file adds what the protocol needs on top: rendering at OUR dataset's rod length, the cost features
with sigma and its floor, the full state read by the probe, and the one-step map for the contraction.
Rules: JOURNAL.md, 2026-11-16, task 7.

Time convention: frame i shows the state at instant i; torque u[i] is applied from instant i to i + 1. A context
built from frames up to now holds the latest latent at instant `now - lag` (lag = 0 except for b3f's window).
"""
from __future__ import annotations

import importlib.util
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from least_action_wm.envs.pendulum import MAX_ROD_PX, bob_radius, render_frame

ROOT = Path(__file__).resolve().parents[3]
LEHAMI_SRC = ROOT / "third_party" / "LeHami" / "lehami" / "experiments" / "src"
SIGMA_FLOOR_FRAC = 0.1  # sigma_min = 0.1 x median sigma (JOURNAL, task 7)


@lru_cache(None)
def lehami(name: str = "plan_pendulum_swingup"):
    """LeHami's experiment module by file path (it is not a package; its own sys.path set-up stays in its code)."""
    spec = importlib.util.spec_from_file_location(name, LEHAMI_SRC / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def render(thetas, L=1.0, m=1.0, L_max=1.0):
    """Frames exactly as `data/make_dataset.py` draws them (rod scaled by the dataset's own L_max, here 1 m).

    LeHami's planner renders with L_max = 1.4 (its multi-length set), which on our dataset draws a shorter rod
    than the encoder was trained on; tests/test_dynamics.py pins this.
    """
    return np.stack([render_frame(float(t), MAX_ROD_PX * L / L_max, bob_radius(m)) for t in thetas])


class LatentModel:
    """A trained (or smoke) LeHami / LeWM checkpoint behind the protocol's interface."""

    def __init__(self, model, cfg, device="cpu", L_max=1.0):
        P = lehami()
        self.model, self.cfg, self.device = model, cfg, device
        self.L_max = L_max  # rod scale of the dataset the encoder saw: 1 m (weak pendulum), 1.4 m (LeHami's set, J0)
        self.kind = "lewm" if P._mom_type(cfg.model.name) == "lewm" else "lehami"
        self.d = int(P._latent_dim(cfg))
        if self.kind == "lehami":
            self.h, self.lag, self.window = 1, 0, 1
            self.n_frames = P._anchor_frame(cfg, "sg") + 1  # the causal momentum stencil (4 frames)
            self.n_past = 0
        else:
            self.h = int(cfg.history_size)
            self.window = P._enc_window(model)
            self.lag = self.window - 1 - P._enc_shift(model)
            self.n_frames = self.h + self.window - 1
            self.n_past = self.h - 1 + self.lag
        self.sigma = self.sigma_min = None

    @classmethod
    def from_checkpoint(cls, path, device="cpu", L_max=1.0):
        model, cfg = lehami().load_model(Path(path), device)
        return cls(model, cfg, device, L_max)

    # ---- encoding ----
    @torch.no_grad()
    def encode(self, thetas, L=1.0, m=1.0):
        """Per-instant latents of one frame sequence (T,) -> (T - window + 1, d); latent j is instant j + window - 1 - lag."""
        P = lehami()
        x = P._preprocess_batch(render(thetas, L, m, self.L_max), int(self.cfg.img_size), self.device)
        return P._encode_z_lewm(self.model, x) if self.kind == "lewm" else P._encode_episode(self.model, x)[1]

    def states_at(self, lat, idx):
        """Full states at latent indices idx (needs idx >= n_frames - window): LeHami (q, p), LeWM (n, h, d)."""
        idx = torch.as_tensor(idx)
        need = self.n_frames - self.window  # history a state needs, in latents (negative indices would wrap silently)
        if int(idx.min()) < need:
            raise ValueError(f"latent index {int(idx.min())} has less than the {need} latents of history it needs")
        if self.kind == "lehami":
            from lehami.derivative import CAUSAL_WINDOW, p_causal_last  # on sys.path once LeHami's module is loaded
            offs = torch.arange(-(CAUSAL_WINDOW - 1), 1)
            p = p_causal_last(lat[idx[:, None] + offs], float(self.cfg.model.get("fd_dt", 1.0)))
            return lat[idx], p
        offs = torch.arange(-(self.h - 1), 1)
        return lat[idx[:, None] + offs]

    def context(self, thetas, L=1.0, m=1.0):
        """Planning context from the last n_frames observed angles (oldest first), batch of one."""
        lat = self.encode(list(thetas)[-self.n_frames:], L, m)
        return self.states_at(lat, [len(lat) - 1])

    def goal(self):
        """Cost features of the upright clip at rest (theta = pi on every frame)."""
        ctx = self.context([np.pi] * self.n_frames)
        return self.features(ctx)

    # ---- rollout ----
    def expand(self, ctx, n):
        return tuple(c.expand(n, -1) for c in ctx) if self.kind == "lehami" else ctx.expand(n, -1, -1)

    def rollout(self, ctx, u_frames, past=None):
        """Self-fed rollout under per-frame torques (B, H) -> list of states, one per step (LeWM: H + lag steps).

        `past`: the n_past torques already applied before now (oldest first), LeWM only; None = zeros.
        shortcut: one `past` shared by the whole batch (LeHami's contract), per-row past when batching episodes.
        """
        u = u_frames.to(torch.float32)
        return lehami().latent_rollout(self.model, self.cfg, self.expand(ctx, len(u)), u, self.device,
                                       return_all=True, past_actions=None if past is None else list(past))

    def final_state(self, ctx, traj):
        """Full state at the end of a rollout, flattened: LeHami (q, p); LeWM the last h latents."""
        if self.kind == "lehami":
            return torch.cat(traj[-1], -1)
        seq = torch.cat([self.expand(ctx, len(traj[-1])), torch.stack(traj, 1)], 1)
        return seq[:, -self.h:].flatten(1)

    def features(self, x, traj=None):
        """Cost features. LeHami (q, p); LeWM (z, z - z_prev). x: a context, or the context of a rollout `traj`."""
        if self.kind == "lehami":
            q, p = traj[-1] if traj else x
            return torch.cat([q, p], -1)
        seq = x if traj is None else torch.cat([self.expand(x, len(traj[-1])), torch.stack(traj, 1)], 1)
        return torch.cat([seq[:, -1], seq[:, -1] - seq[:, -2]], -1)

    def one_step(self, state, u_slots):
        """One frame of the predictor from full states, one torque sequence per row (closing J0, one-step error).

        LeHami: state (q, p), u_slots (B, 1) -> (q', p') flat (B, 2d). LeWM: state (B, h, d), u_slots (B, h) the
        torques paired with the context slots, the last one driving the step (as `rollout`) -> z_next (B, d).
        """
        u = torch.as_tensor(u_slots, dtype=torch.float32)
        if self.kind == "lehami":
            emb = self.model.action_encoder(u[:, -1].reshape(-1, 1, 1))
            return self.model.predictor(torch.cat(state, -1).unsqueeze(1), emb, None).squeeze(1)
        return self.model.predict(state, self.model.action_encoder(u.unsqueeze(-1)))[:, -1]

    # ---- GRASP: flat states and one block of the model ----
    def flat(self, ctx):
        """The state GRASP optimises, flat (B, D): LeHami (q, p); LeWM its h context latents (as `final_state`)."""
        return torch.cat(ctx, -1) if self.kind == "lehami" else ctx.flatten(1)

    def goal_state(self):
        """Flat state of the upright clip at rest, GRASP's last target."""
        return self.flat(self.context([np.pi] * self.n_frames))

    def state_sigma(self):
        """sigma and floor for GRASP's distance on flat states: LeHami the cost's own; LeWM z's, for every slot."""
        return (self.sigma if self.kind == "lehami" else self.sigma[: self.d].repeat(self.h)), self.sigma_min

    def block_step(self, s, u, u_prev=None, last=None, hold=3):
        """One block for GRASP: `hold` frames under torque u (B,) from flat states s (B, D) -> (B, D).

        Same predictor calls as `rollout` (LeHami's `latent_rollout`), with a torque per row. LeWM pairs every
        context slot with the torque applied at its instant: these are the previous block's u_prev (B,) (None =
        zeros, as at the first decision), since a context always ends inside one held block. b3f's latent lags
        the plant by `lag` instants, so the last block of a plan (`last`, (B,) bool) runs `lag` more steps, as
        `rollout` does to reach the goal's instant; the torques it needs are already in the window.
        """
        u = u.to(torch.float32)
        if self.kind == "lehami":
            emb, qp = self.model.action_encoder(u.view(-1, 1, 1)), s
            for _ in range(hold):
                qp = self.model.predictor(qp.unsqueeze(1), emb, None).squeeze(1)
            return qp
        B = len(s)
        up = torch.zeros(B) if u_prev is None else u_prev.to(torch.float32)
        u_all = torch.cat([up[:, None].expand(B, self.n_past), u[:, None].expand(B, hold)], 1).unsqueeze(-1)

        def roll(ctx, ua, steps):
            for t in steps:
                z = self.model.predict(ctx, self.model.action_encoder(ua[:, t:t + self.h]))[:, -1]
                ctx = torch.cat([ctx[:, 1:], z[:, None]], 1)
            return ctx
        ctx = roll(s.view(B, self.h, self.d), u_all, range(hold))
        if self.lag and last is not None and bool(last.any()):
            i = last.nonzero().squeeze(1)
            ctx = ctx.clone()
            ctx[i] = roll(ctx[i], u_all[i], range(hold, hold + self.lag))
        return ctx.flatten(1)

    # ---- sigma with its floor ----
    def fit_sigma(self, feats):
        """sigma per cost coordinate from (n, D) training features; floor = SIGMA_FLOOR_FRAC x median."""
        self.sigma = feats.std(0)
        self.sigma_min = float(SIGMA_FLOOR_FRAC * self.sigma.median())
        half = self.sigma.shape[0] // 2  # both kinds: first half position (q / z), second half velocity (p / dz)
        clamped = self.sigma < self.sigma_min
        return {"sigma_min": self.sigma_min, "clamped_pos": float(clamped[:half].float().mean()),
                "clamped_vel": float(clamped[half:].float().mean())}

    # ---- one latent step, for the contraction ----
    def step_jacobian(self, ctx, a_window):
        """Jacobian of one latent step at `ctx` under the torques of the step.

        LeHami: d(q', p') / d(q, p), square 2d. LeWM: G = d z_next / d(context slots), (d, h d); the full context map
        is its block companion (metrics.sensitivity.companion). `a_window`: (h,) torques paired with the context slots,
        the last one driving the step.
        """
        a = torch.as_tensor(a_window, dtype=torch.float32).view(1, -1, 1)
        if self.kind == "lehami":
            emb = self.model.action_encoder(a[:, -1:])

            def f(v):
                return self.model.predictor(v.view(1, 1, -1), emb, None).reshape(-1)
            v0 = torch.cat(ctx, -1).reshape(-1).detach()
        else:
            emb = self.model.action_encoder(a)

            def f(v):
                return self.model.predict(v.view(1, self.h, self.d), emb)[:, -1].reshape(-1)
            v0 = ctx.reshape(-1).detach()
        with torch.enable_grad():
            return torch.autograd.functional.jacobian(f, v0)
