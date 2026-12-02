# least-action-wm

> Least-action planning in a mechanical JEPA world model.

**Status: negative result (26 November 2026).** The symplectic world model does not plan the task; the cause
is diagnosed model by model. Write-up: [`reports/negative_result.md`](reports/negative_result.md).

## Motivation

Does mechanical structure in a world model (a symplectic latent core) help a gradient planner
reach a goal from images with little effort, compared with an unstructured twin? The study is exploratory: every claim is measured
against a structure-free twin, and the true-physics optimum is the reference.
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
JOURNAL.md    dated changes to the protocol
docs/         project page (index.html, figures; vendor: KaTeX MIT, d3 ISC)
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

Project page: serve `docs/` (e.g. `python3 -m http.server -d docs`) and open `index.html`.

## Results

- The pipeline reproduces LeHami: 12 of 12 decisive cells fall within two standard deviations of the paper's printed
  values (the rule written before the run); recomputed from the paper's raw seeds, 11 of 12 do (10 of 12 with the
  population standard deviation). The missing cell is LeWM's 25-NN velocity R², −0.1043 against −0.1028 ± 0.0005.
- In closed loop on a weak-motor pendulum swing-up from images, the LeWM models plan (the witness holds 15 of 20 episodes on average)
  and LeHami holds 0 of 20. "Holds" means 10 consecutive frames in the goal box, i.e. 0.9 s; with 11 frames
  (a full second) the witness drops to 13.8 of 20 and LeHami stays at 0.
- Three LeHami variants pass a cheap pre-check on the Mac, 9 models out of 9, and none of them plans (at most 20
  of 2 400 episodes, against 141 to 144 for the LeWM twins).
- Diagnosis: the encoder for the varied-data variant, the predictor's first step for the original, and for the
  kinetic-energy variants an imagined cost that prefers their own plan to the true optimal plan (ratio 45). The data
  and the gradient search are ruled out. A LeWM twin trained on the varied data shows the same preference.
- A first fix, training on 40 unrolled steps instead of 8 (3 seeds), made long-horizon drift worse and planned
  nothing.

Details, limits and how to reproduce: [`reports/negative_result.md`](reports/negative_result.md).

## Limitations

Exploratory study on one task; the diagnosis mostly uses one training seed. Every reading rule was written before
its numbers and is logged with them in `JOURNAL.md` and `reports/diagnostic_cause/regles.md`.

## License

MIT, see `LICENSE`. Third-party code keeps its own license.
