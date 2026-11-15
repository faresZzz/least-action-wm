# least-action-wm

> Least-action planning in a mechanical JEPA world model (SLD cycle 2).

**Status: setup only. No result yet.** The protocol is written before any code; nothing here
claims that the system works.

## Motivation

Does mechanical structure in a world model (a symplectic latent core) help a gradient planner
reach a goal from images with little effort, compared with an unstructured twin? The study is exploratory: every claim is measured
against a structure-free twin, and the true-physics optimum is the reference.
Cycle 1 lives in the `structured-latent-dynamics` repository.

Built on:
- LeHami, symplectic latent dynamics for world models ([github.com/rominay/LeHami](https://github.com/rominay/LeHami), Apache-2.0)
- stable-worldmodel ([arXiv 2605.21800](https://arxiv.org/abs/2605.21800), [code](https://github.com/galilai-group/stable-worldmodel))
- LeWorldModel ([github.com/lucas-maes/le-wm](https://github.com/lucas-maes/le-wm))

## Architecture

```
src/least_action_wm/
  envs/       pendulum with friction, differentiable PyTorch oracle
  data/       weak-motor pendulum dataset
  models/     encode/rollout adapter for the learned models and the oracle
  planning/   cost J(u), gradient planner, CEM, GRASP
  optimum/    true-physics optimum (CasADi)
  metrics/    success, effort, pumping, physical Gramian, sensitivity fidelity
  run/        closed-loop episodes, evaluation grids, training launcher
patches/      Apple-silicon fix for LeHami (MPS autograd + contiguity)
scripts/      setup_third_party.sh: pinned clones + patch
JOURNAL.md    dated changes to the protocol
docs/         project page (sld.html, figures; vendor: KaTeX MIT, d3 ISC)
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

Project page: serve `docs/` (e.g. `python3 -m http.server -d docs`) and open `sld.html`.

## Results

None yet.

## Limitations

Exploratory study; the protocol and its open points are logged in `JOURNAL.md`.

## License

MIT, see `LICENSE`. Third-party code keeps its own license.
