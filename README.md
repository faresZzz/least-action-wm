# least-action-wm

> Least-action planning in a mechanical JEPA world model.

**Status: work in progress (last update 26 November 2026).** In our runs so far, the LeHami-based models we
trained do not yet plan the task studied here, while their LeWM twins do. This is a negative result of our own
setup, reported with the checks made so far and what we would try next. Write-up:
[`reports/negative_result.md`](reports/negative_result.md).

## Motivation

Does mechanical structure in a world model (a symplectic latent core) help a gradient planner
reach a goal from images with little effort, compared with an unstructured twin? The study is exploratory: every claim is measured
against a structure-free twin, and the true-physics optimum is the reference.

The LeHami paper ([arXiv 2610.15267](https://arxiv.org/abs/2610.15267)) shows that its model can be used for
planning on an actuated pendulum, above the no-action floor, and states that planning does not beat LeWM yet
(Section 4.5, Table 6). We look at a different planning task, a swing-up with a weak motor, built so that the
planner has to pump energy over a long horizon before it can reach the goal.

An earlier, separate study with its own code base lives in the `structured-latent-dynamics` repository.

Built on:
- LeHami, symplectic latent dynamics for world models ([github.com/rominay/LeHami](https://github.com/rominay/LeHami), Apache-2.0)
- stable-worldmodel ([arXiv 2605.21800](https://arxiv.org/abs/2605.21800), [code](https://github.com/galilai-group/stable-worldmodel))
- LeWorldModel ([github.com/lucas-maes/le-wm](https://github.com/lucas-maes/le-wm))

## Architecture

```
src/least_action_wm/
  envs/       pendulum (friction term supported, but γ = 0 in every run reported here), differentiable PyTorch oracle
  data/       weak-motor pendulum dataset
  models/     encode/rollout adapter for the learned models and the oracle
  planning/   cost J(u), gradient planner, CEM, GRASP
  optimum/    true-physics optimum (CasADi)
  metrics/    success, effort, pumping, physical Gramian, sensitivity fidelity
  run/        closed-loop episodes, evaluation grids, training launcher
patches/      Apple-silicon fix for LeHami (MPS autograd + contiguity)
scripts/      setup_third_party.sh: pinned clones + patch
JOURNAL.md    dated changes to the protocol (French)
docs/         notes on the rented-GPU launcher (modal.md)
```

## Usage

Python 3.12 and `uv`. Upstream code is cloned at pinned commits into `third_party/` (ignored by git).

```bash
bash scripts/setup_third_party.sh
uv sync --extra dev
source .venv/bin/activate
export PYTORCH_ENABLE_MPS_FALLBACK=1
pytest -q                      # fast tests
pytest -q -m slow              # long tests
```

Pinned commits: LeHami `f76f65f`, stable-worldmodel `21446f1`, le-wm `8edfeb3`.

## Results so far

Every number below comes from models we trained ourselves, on one task. None of them is a statement about the
numbers reported in the LeHami paper.

- **Reproduction.** Our pipeline matches the paper: 12 of 12 decisive cells fall within two standard deviations of
  the paper's printed values (the rule written before the run); recomputed from the paper's raw seeds, 11 of 12 do
  (10 of 12 with the population standard deviation). The missing cell is LeWM's 25-NN velocity R², −0.1043 against
  −0.1028 ± 0.0005.
- **Closed loop.** On a weak-motor pendulum swing-up from images, with gradient planning over 81 frames, the LeWM
  witness holds the pendulum in 15 of 20 episodes on average, its twin in 6.8, and our LeHami model in 0. "Holds"
  means 10 consecutive frames in the goal box, i.e. 0.9 s; with 11 frames (a full second) the witness drops to
  13.8 of 20 and LeHami stays at 0.
- **Three variants.** Three LeHami variants pass a cheap pre-check on a laptop, 9 models out of 9, and none of them
  plans yet (at most 20 of 2 400 episodes, against 141 and 144 for their LeWM twins).
- **Where it seems to break (mostly one training seed, indicative).** The encoder for the varied-data variant; the
  predictor's first steps for the original; and, for the kinetic-energy variants, an imagined cost that rates their
  own plan above the true optimal plan (ratio 45). Our checks so far do not point to the amount of data near the top
  or to the gradient search. A LeWM twin trained on the varied data shows the same preference, so this is not
  specific to the symplectic core.
- **Three attempts that changed nothing.** Training on 40 unrolled steps instead of 8 (3 seeds; long-horizon drift
  got worse, with a confound stated in the report), a pessimistic ensemble of 3 seeds, and adding episodes played
  by the model's own planner to the training set.

Details, limits and how to reproduce: [`reports/negative_result.md`](reports/negative_result.md).

## What we think, and what we would try next

We do not read this as a statement about LeHami in general. The task is one we built, the models are ones we
trained, and many choices were never varied (one system, one model size, one training recipe, a fixed
Savitzky–Golay stencil for the momentum). The most likely explanations are on our side. Candidate next steps, none
started:

- training data that goes through the swing-up itself (for example trajectories of the true optimum), since the
  played episodes never visit the region where the model is wrong;
- a jointly learned momentum embedding instead of the fixed stencil, which the LeHami paper names as a path to
  closing its own planning gap (Appendix D.4.3);
- planning backward from the goal, which the paper also suggests (Section 4.5).

## Limitations

Exploratory study on one task and one system; the diagnosis mostly uses one training seed. Reading rules were
written before their numbers and are logged with them in `JOURNAL.md` and `reports/diagnostic_cause/regles.md`,
with two exceptions: two extra controls (steps 6a and 7a) were added after raw readings were known, and the report
marks the readings that rest on them as indicative.

## AI use statement

AI coding assistants were used throughout this project: for much of the code and the tests, for independent
reviews, and for drafting and checking text. I chose the questions, made the decisions recorded in the journal,
and take full responsibility for the scientific claims and all written content.

## License

MIT, see `LICENSE`. Third-party code keeps its own license.
