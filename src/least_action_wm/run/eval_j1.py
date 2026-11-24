"""J1's evaluation: closed loop from images on the learned models (protocol, "Systèmes et réglages", J1 line).

Each condition = one trained model (arm, seed) x one planner setting (planning/frozen.py) x one horizon x one effort
weight; its 20 fixed starts (closed_loop.start_states) run 150 frames, 5 free frames first, a new plan every 6 frames
with the deadline shape. At each decision the model sees only rendered frames of the true angles (its own context
length) and, for LeWM, the torques already applied; the chosen torques are played on the NumPy simulator.

The loop is written once for any `World`: `OracleWorld` (true state, closed_loop's own objective) must reproduce
closed_loop.run exactly (tests/test_eval_j1.py), and `ModelWorld` swaps in a LatentModel. Everything the analysis
needs is saved per condition (states, torques, every plan, predictor steps, GPU seconds per decision); the measures
themselves are computed on the Mac (metrics.episode). A condition already on disk is skipped: a card that restarts
goes on where it stopped.

    python -m least_action_wm.run.eval_j1 --ckpts <dir> --out <dir> --models a0q:0,b0s:3 [--levels-lam 0.1]
"""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from least_action_wm.envs.pendulum import simulate
from least_action_wm.metrics.episode import first_held
from least_action_wm.metrics.success import first_in_box
from least_action_wm.planning import frozen
from least_action_wm.planning.budget import Budget
from least_action_wm.planning.cem import plan_cem
from least_action_wm.planning.cost import effort_cost, expand_blocks, goal_cost
from least_action_wm.planning.gd import plan_gd
from least_action_wm.planning.grasp import plan_grasp
from least_action_wm.run import closed_loop as cl

HORIZONS = (9, 21, 42, 81)
PLANNERS = {"gd": frozen.GD, "cem": frozen.CEM, "grasp": frozen.GRASP}


# ---- the conditions ----
@dataclass(frozen=True)
class Condition:
    arm: str
    seed: int
    planner: str  # gd | cem | grasp | cem_lehami
    level: str  # "¼" | "1" | "4" ("1" for cem_lehami)
    H: int
    lam: float

    @property
    def name(self):
        lv = {"¼": "q", "1": "1", "4": "4"}[self.level]
        return f"{self.planner}_b{lv}_H{self.H}_lam{self.lam:g}"

    def setting(self):
        return frozen.CEM_LEHAMI if self.planner == "cem_lehami" else PLANNERS[self.planner][self.level]


def conditions(arm, seed, levels_lam=(0.1,)):
    """The protocol's order inside J1: GD, CEM at equal budget, LeHami's CEM, GRASP, at the 4 horizons and 2 weights
    (32), then the budget levels ¼ and 4 of GD and CEM at H = 42 and 81, for the effort weights `levels_lam`."""
    out = [Condition(arm, seed, p, "1", H, lam) for p in ("gd", "cem", "cem_lehami", "grasp")
           for H in HORIZONS for lam in frozen.LAMBDAS]
    out += [Condition(arm, seed, p, lv, H, lam) for p in ("gd", "cem") for lv in ("¼", "4") for H in (42, 81)
            for lam in levels_lam]
    return out


def split_models(models, n_cards, hours):
    """Longest-processing-time split of models ("arm:seed") between cards, `hours[arm]` = evaluation hours of one model."""
    cards, load = [[] for _ in range(n_cards)], [0.0] * n_cards
    for mdl in sorted(models, key=lambda r: (-hours[r.split(":")[0]], r)):
        i = min(range(n_cards), key=lambda c: (load[c], c))
        cards[i].append(mdl)
        load[i] += hours[mdl.split(":")[0]]
    return cards


def bundle_files(ckpts: Path, models) -> dict:
    """arcname -> local file for a card's bundle: eval_ckpts/<arm>_s<seed>/{best.ckpt,config.yaml} (missing = refuse)."""
    out = {}
    for mdl in models:
        arm, seed = mdl.split(":")
        for name in ("best.ckpt", "config.yaml"):
            f = Path(ckpts) / f"{arm}_s{seed}" / name
            if not f.is_file():
                raise FileNotFoundError(f"point manquant pour l'évaluation : {f}")
            out[f"eval_ckpts/{arm}_s{seed}/{name}"] = f
    return out


# ---- worlds ----
class OracleWorld:
    """The true pendulum as the planner's model: the reference that the loop must reproduce (closed_loop.run)."""
    n_frames, n_past, dtype = 1, 0, torch.float64

    def objective(self, th_hist, s_now, past, h, lam, rows_per_ep):
        return cl.objective(s_now, h, frozen.SHAPE, lam, rows_per_ep)

    def grasp(self, th_hist, s_now, past):
        return dict(step=cl.oracle_step, s0=cl.feats(torch.as_tensor(s_now)), goal=cl.UPRIGHT, sigma=1.0, sigma_min=0.0)


class ModelWorld:
    """A LatentModel seen through rendered frames; costs and steps moved to the CPU for the planners."""
    dtype = torch.float32

    def __init__(self, m):
        self.m, self.n_frames, self.n_past = m, m.n_frames, m.n_past
        self.goal = m.goal()

    def contexts(self, th_hist):
        """Per-episode contexts from the last n_frames observed angles of each episode, stacked (E rows)."""
        cs = [self.m.context(list(th)) for th in th_hist]
        if self.m.kind == "lehami":
            return tuple(torch.cat([c[i] for c in cs]) for i in range(2))
        return torch.cat(cs)

    def rows(self, ctx, r):
        if self.m.kind == "lehami":
            return tuple(c.repeat_interleave(r, 0) for c in ctx)
        return ctx.repeat_interleave(r, 0)

    def rollout(self, ctx, u_frames, past):
        """m.rollout with one past per row (LeWM); identical to m.rollout when every row shares its past."""
        m = self.m
        if m.kind == "lehami" or past is None:
            return m.rollout(ctx, u_frames, None if past is None else past[0].tolist())
        u = torch.cat([torch.as_tensor(past, dtype=torch.float32), u_frames.to(torch.float32).cpu()], 1)
        u_all = u.to(m.device).unsqueeze(-1)
        traj, z = [], ctx
        for t in range(u_frames.shape[1] + m.lag):  # to the goal's instant, as LeHami's latent_rollout
            nxt = m.model.predict(z, m.model.action_encoder(u_all[:, t:t + m.h]))[:, -1]
            z = torch.cat([z[:, 1:], nxt[:, None]], 1)
            traj.append(nxt)
        return traj

    def objective(self, th_hist, s_now, past, h, lam, rows_per_ep):
        m, ctx = self.m, self.contexts(th_hist)
        ctx_r = self.rows(ctx, rows_per_ep)
        past_r = None if past is None else np.repeat(past, rows_per_ep, 0)

        def obj(u):
            traj = self.rollout(ctx_r, expand_blocks(u, h).to(m.device), past_r)
            z = m.features(ctx_r, traj)
            c = goal_cost(z, self.goal, m.sigma, m.sigma_min).cpu()
            return c + effort_cost(u, lam)
        return obj

    def grasp(self, th_hist, s_now, past):
        m = self.m
        sig, sig_min = m.state_sigma()

        def step(s, u, u_prev=None, last=None):
            dev = m.device
            out = m.block_step(s.to(dev, torch.float32), u.to(dev), None if u_prev is None else u_prev.to(dev),
                               None if last is None else last.to(dev))
            return out.cpu()
        return dict(step=step, s0=m.flat(self.contexts(th_hist)).cpu(), goal=m.goal_state().cpu()[0],
                    sigma=sig.cpu() if torch.is_tensor(sig) else sig, sigma_min=sig_min)


# ---- the loop ----
def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def run(world, H, lam, setting, *, starts=None, plan_seed=0, n_frames=cl.EPISODE):
    """States (E, n_frames + 1, 2) from the first decision on, torques (E, n_frames), and a log of every decision:
    plans (list of (E, N_k)), predictor steps and seconds. Mirrors closed_loop.run (same seeds, same calls)."""
    starts = cl.start_states() if starts is None else np.asarray(starts, float)
    E, planner = len(starts), setting["planner"]
    free = [simulate(th, om, 1.0, 1.0, 0.1, cl.FREE + 1, np.zeros(cl.FREE + 1)) for th, om in starts]
    TH = np.zeros((E, cl.FREE + 1 + n_frames))  # observed angles, the free frames first
    TH[:, :cl.FREE + 1] = np.array([f[:, 0] for f in free])
    S, U = np.zeros((E, n_frames + 1, 2)), np.zeros((E, n_frames))
    S[:, 0] = np.array([f[-1] for f in free], float)
    Uall = np.zeros((E, cl.FREE + n_frames))  # torques per frame, free frames included (zeros)
    gen, prev, plans, steps, secs = torch.Generator().manual_seed(plan_seed), None, [], [], []
    rows = setting.get("samples") if planner == "cem" else setting.get("n_starts")
    dtype = torch.get_default_dtype()
    torch.set_default_dtype(world.dtype)
    try:
        for k, t in enumerate(range(0, n_frames, cl.REPLAN)):
            h, b = cl.horizon_at(frozen.SHAPE, H, t), Budget()
            now = cl.FREE + t
            th_hist = TH[:, now + 1 - world.n_frames:now + 1]
            past = Uall[:, now - world.n_past:now] if world.n_past else None
            obj = b.wrap(world.objective(th_hist, S[:, t].copy(), past, h, lam, rows), h)
            _sync()
            t0 = time.perf_counter()
            it = setting["iters"][k > 0]
            if planner == "cem":
                prev, _, _ = plan_cem(obj, h // cl.HOLD, cl.U_MAX, prev=prev, samples=setting["samples"], iters=it,
                                      elites=setting["elites"], generator=gen, n_episodes=E)
            elif planner == "grasp":
                g = world.grasp(th_hist, S[:, t].copy(), past)
                prev, _, _ = plan_grasp(obj, b.wrap(g["step"], cl.HOLD), g["s0"], g["goal"], h // cl.HOLD, cl.U_MAX,
                                        lam=lam, sigma=g["sigma"], sigma_min=g["sigma_min"], prev=prev,
                                        n_starts=setting["n_starts"], iters=it, generator=gen, n_episodes=E,
                                        u_past=None if isinstance(world, OracleWorld)
                                        else torch.as_tensor(Uall[:, now - 1]), **setting["grasp"])
            else:
                prev, _, _ = plan_gd(obj, h // cl.HOLD, cl.U_MAX, prev=prev, n_starts=setting["n_starts"], iters=it,
                                     lr=setting["lr"], generator=gen, n_episodes=E, optimizer=setting["optimizer"])
            _sync()
            secs.append(time.perf_counter() - t0)
            steps.append(b.steps)
            plans.append(prev.detach().cpu().numpy().copy())
            n = min(cl.REPLAN, n_frames - t)
            U[:, t:t + n] = expand_blocks(prev, n).cpu().numpy()
            Uall[:, now:now + n] = U[:, t:t + n]
            for e in range(E):
                S[e, t:t + n + 1] = simulate(*S[e, t], 1.0, 1.0, 0.1, n + 1, np.append(U[e, t:t + n], 0.0))
            TH[:, now + 1:now + n + 1] = S[:, t + 1:t + n + 1, 0]
    finally:
        torch.set_default_dtype(dtype)
    return S, U, {"plans": plans, "steps": steps, "seconds": secs}


def summary(S):
    lifted = [first_in_box(s) is not None for s in S]
    held = [first_held(s) is not None for s in S]
    return {"lifted": int(sum(lifted)), "held": int(sum(held)), "episodes": len(S)}


def chunk_for(c: Condition) -> int:
    """Episodes per batch, fixed per condition and the same for every model (the planner's random draws depend on
    it). GD at budget 4 has 800 rows of backprop: at H >= 42 that does not fit for LeWM (L40S 17/11, 5090 18/11)."""
    return 5 if (c.planner == "gd" and c.level == "4" and c.H >= 42) else 20


def out_of_memory(exc) -> bool:
    """CUDA out of memory, as torch raises it or as cuBLAS / cuDNN report it (18/11 on a 5090: CUBLAS_STATUS_ALLOC_FAILED)."""
    return isinstance(exc, torch.OutOfMemoryError) or (isinstance(exc, RuntimeError) and any(
        k in str(exc) for k in ("out of memory", "CUBLAS_STATUS_ALLOC_FAILED", "CUDNN_STATUS_ALLOC_FAILED")))


def run_chunked(world, c, chunk=None):
    """The 20 episodes in chunks of `chunk_for(c)`; halved again only on an out-of-memory, as a last resort (recorded:
    every chunk restarts the planner seed, so a halved condition is not comparable draw for draw)."""
    starts, chunk = cl.start_states(), chunk or chunk_for(c)
    while True:
        try:
            parts = [run(world, c.H, c.lam, c.setting(), starts=starts[i:i + chunk]) for i in range(0, len(starts), chunk)]
            break
        except (torch.OutOfMemoryError, RuntimeError) as exc:
            if not out_of_memory(exc) or chunk == 1:
                raise
            chunk //= 2
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    S = np.concatenate([p[0] for p in parts])
    U = np.concatenate([p[1] for p in parts])
    return S, U, [p[2] for p in parts], chunk


def save(out: Path, c: Condition, S, U, logs, chunk, wall):
    d = out / f"{c.arm}_s{c.seed}"
    d.mkdir(parents=True, exist_ok=True)
    n_dec = len(logs[0]["plans"])
    nmax = max(p.shape[1] for lg in logs for p in lg["plans"])
    plans = np.full((n_dec, len(S), nmax), np.nan, np.float32)
    row = 0
    for lg in logs:
        for k, p in enumerate(lg["plans"]):
            plans[k, row:row + len(p), :p.shape[1]] = p
        row += len(lg["plans"][0])
    np.savez_compressed(d / f"{c.name}.npz.part", S=S, U=U, plans=plans,
                        steps=np.array([lg["steps"] for lg in logs]), seconds=np.array([lg["seconds"] for lg in logs]))
    (d / f"{c.name}.npz.part.npz").replace(d / f"{c.name}.npz")  # numpy appends .npz: rename once complete
    rec = dict(vars(c), name=c.name, chunk=chunk, wall_s=round(wall, 1), **summary(S),
               gpu_s=round(float(sum(sum(lg["seconds"]) for lg in logs)), 1),
               steps=int(sum(sum(lg["steps"]) for lg in logs)))
    with (out / "conditions.jsonl").open("a") as f:
        f.write(json.dumps(rec) + "\n")
    return rec


def done(out: Path, c: Condition) -> bool:
    return (out / f"{c.arm}_s{c.seed}" / f"{c.name}.npz").exists()


def load_model(ckpts: Path, arm: str, seed: int, device: str, sigma_feats, L_max=1.0):
    """The run's best.ckpt, with sigma fitted on the training instants (task 7 rule, the model's training split).
    L_max: the rod length drawn full size in the model's training images (J1: 1 m; J1-bis varied set: 1.4 m)."""
    from least_action_wm.models.dynamics import LatentModel

    m = LatentModel.from_checkpoint(ckpts / f"{arm}_s{seed}" / "best.ckpt", device, L_max=L_max)
    m.fit_sigma(sigma_feats(m))
    m.sigma = m.sigma.to(device)
    return m


def train_features(data: Path, split: Path, n_ep=100, per_ep=20, seed=0):
    """Cost features of 2 000 training instants (scripts/j0_close.train_instants), each episode drawn at its own
    length and mass (weak pendulum: all L = m = 1; J1-bis varied set: 9 pendulums)."""
    import h5py

    train = np.array(json.loads(split.read_text())["train_episode_indices"])
    with h5py.File(data) as f:
        off, ln, st = f["ep_offset"][:], f["ep_len"][:], f["state"][:]
        L, mass = f["length"][:], f["mass"][:]

    def feats(m):
        rng = np.random.default_rng(seed)
        F = []
        for e in rng.choice(train, n_ep, replace=False):
            s = st[off[e]:off[e] + ln[e]].astype(np.float64)
            lat = m.encode(s[:, 0], float(L[e]), float(mass[e]))
            j = rng.choice(np.arange(m.n_frames - m.window, len(lat)), per_ep, replace=False)
            F.append(m.features(m.states_at(lat, j)))
        return torch.cat(F)
    return feats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", required=True, help="folder of <arm>_s<seed>/{best.ckpt,config.yaml}")
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", required=True, help="arm:seed,arm:seed,...")
    ap.add_argument("--data", default="data/weak_pendulum.h5")
    ap.add_argument("--split", default="configs/split_weak_pendulum_episode_srnn_K80_val.15_seed42.json")
    ap.add_argument("--levels-lam", default="0.1", help="effort weights of the budget levels ¼ and 4")
    ap.add_argument("--l-max", type=float, default=1.0, help="rod drawn full size in training (J1-bis V/VK: 1.4)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--only", default="", help="comma list of condition names (trial)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    feats = train_features(Path(a.data), Path(a.split))
    levels_lam = tuple(float(x) for x in a.levels_lam.split(",") if x)
    for mdl in a.models.split(","):
        arm, seed = mdl.split(":")
        todo = [c for c in conditions(arm, int(seed), levels_lam) if not done(out, c)
                and (not a.only or c.name in a.only.split(","))]
        if not todo:
            continue
        world = ModelWorld(load_model(Path(a.ckpts), arm, int(seed), a.device, feats, a.l_max))
        for c in todo:
            t0 = time.time()
            try:
                S, U, logs, chunk = run_chunked(world, c)
            except Exception as exc:  # noqa: BLE001 - one failed condition must not cost the card its other ones
                print(f"[eval_j1] FAILED {arm}:{seed} {c.name}: {type(exc).__name__}: {str(exc)[:160]}", flush=True)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                continue
            rec = save(out, c, S, U, logs, chunk, time.time() - t0)
            print(f"[eval_j1] {arm}:{seed} {c.name} lifted {rec['lifted']}/20 held {rec['held']}/20 "
                  f"gpu {rec['gpu_s']} s chunk {chunk}", flush=True)
        del world
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
