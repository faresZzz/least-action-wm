# Passing a cheap gate is not enough: our LeHami-based models do not yet plan a weak-pendulum swing-up

*least-action-wm, work in progress, negative result so far (26 November 2026). Exploratory study, one task, models
trained by us, mostly one seed for the diagnosis. Nothing here is a statement about the numbers of the LeHami paper.*

## The question

Does a world model whose latent dynamics have the form of mechanics (a symplectic, Hamiltonian core) plan better over
a long horizon than an unstructured twin trained on the same images? The test task is built so that planning must look
far ahead: a 1 kg, 1 m pendulum without friction (γ = 0 in every run), observed only through images, whose motor gives at most 0.41 times the
torque of its weight. It cannot go up in one push: it has to pump energy by swinging, then hold the top for 10 consecutive frames
(0.9 s at 0.1 s per frame).
Each model plans from images toward the top; a planner (gradient descent, CEM, LeHami's CEM, GRASP) picks the torques
by minimising the distance between the predicted latent and the goal latent.

What the LeHami paper reports on planning ([arXiv 2610.15267](https://arxiv.org/abs/2610.15267), Section 4.5 and
Table 6): on its actuated pendulum, with CEM and goals taken from recorded episodes at horizon 30, LeHami plans above
the no-action floor and does not beat LeWM yet. Our task is different: goals at the top, a motor too weak to go up in
one push, and horizons of 42 and 81 frames.

Models (all trained by us, same data unless stated):
- **LeHami** `a0q`: symplectic latent dynamics ([LeHami](https://github.com/rominay/LeHami)).
- **LeWM twins** `b0s` (same data, unstructured predictor) and `b3f` (second witness, 3-frame encoder window)
  ([LeWorldModel](https://github.com/lucas-maes/le-wm)).
- **Variants of LeHami** (batch "J1-bis"): `K`, with a mechanical kinetic energy K = ½‖Lp‖²; `V`, trained on nine
  pendulums of varied length and mass; `VK`, both. `B` is the LeWM twin trained on the varied set.

Each measure below had its reading rule committed before its numbers were computed, and was checked in both
directions: a control where it must pass, and a deliberately broken version where it must fail. A measure whose
control did not behave was not read. Two exceptions: at steps 6a and 7a of the diagnosis, an extra control was added
after raw readings were known; both are marked below.

## What was found

**1. The pipeline reproduces LeHami (J0).** 12 of 12 decisive cells fall within two standard deviations of the paper's
printed values, the rule written before the run; recomputed from the paper's three raw seeds, 11 of 12 do (10 with the
population standard deviation: LeWM's 25-NN velocity R² is −0.1043 against −0.1028 ± 0.0005);
from its latent state, LeHami reads the velocity (probe R² 0.988, paper 0.987), through a momentum computed over
four frames by a fixed Savitzky–Golay stencil; LeWM's single-frame latent does not.

**2. In closed loop, LeWM plans and our LeHami model does not yet (J1).** With gradient planning over 81 frames, the LeWM witness
holds the pendulum in 15 of 20 episodes and the LeWM twin in 6.8; LeHami holds it in 0, everywhere at the base budget.
("Held" is 10 consecutive frames in the goal box, 0.9 s. Requiring 11 frames, a full second, the witness drops to
13.8 of 20 and LeHami stays at 0: the conclusion does not depend on this choice.)
Along the optimal plan, our LeHami model's predicted response to a torque does not follow the true physics (median
cosine between −0.10 and +0.03 depending on the seed; LeWM 0.98 to 1.00).

**3. A cheap gate on the Mac does not predict planning (J1-bis).** We defined a free pre-check (one-step error, stretch
of rollouts, ranking ratio R of the optimal plan against the null plan) and trained three LeHami variants that all pass
it, 9 models out of 9. None of them plans yet: over 2 400 closed-loop episodes each, V keeps the pendulum up in 0, K in
20, VK in 5, against 141 for the LeWM twin on the same varied data and 144 for the LeWM twin of K.

**4. Where each model seems to break.** Diagnosis on seed 0, indicative:

| model | what breaks | evidence |
| --- | --- | --- |
| V | the encoder folds the top and the bottom together | no cost function separates them (R_true ≥ 0.84 with every score, 3 seeds) |
| a0q (J1) | the predictor is wrong from the first steps | free rollout leaves the truth at frame 7, its LeWM twin at 42.5 (median) |
| K | it prefers its own plan to the optimal one | its imagined cost rates its plan 45 times better than the optimal plan; 19 starts of 20 |
| VK | same preference, and the wrong slope | ratio 6.1, 20 of 20; torque sensitivities along the optimal plan: cosine −0.02 |

What our checks so far do not support, each by its own measure: rare data near the top (the top zone is about 5 % of
the images, 5.6 % and 4.9 % on the two sets, and K's one-step error there is close to the LeWM witness's, 0.010
against 0.008); the gradient search (K's slope follows the physics on just over half
the starts, median cosine 0.81, twin 0.99, yet it still prefers its own plan); a better-weighted cost near the goal
(it brings R under the gate, 0.30 for K, 0.19 for VK, but K and VK still hold 0 of 20 in closed loop); and the
counterfactual correction of [arXiv 2611.24778](https://arxiv.org/abs/2611.24778), which needs a model error that
persists from one decision to the next (here, reusing it would increase the error by 40 to 115 %; this reading
uses a control added at step 6a after the raw numbers were known).

## What it means

- **The gate is necessary, not sufficient.** R compares the optimal plan with the null plan. It says nothing about the
  plans the optimiser actually visits between the two.
- **The failure is not specific to the symplectic core.** The LeWM twin trained on the varied set (B) shows the same
  preference for its own plan (ratio 54) and plans almost as badly.
- **A proposed reading, not yet measured.** The LeWM twin that does plan drifts as much as K after 42 frames (0.54
  against 0.50, in units of the cost's top-bottom gap). The difference is where the error sits: under the optimal plan
  the twin's error is 2.7 times its error under the null plan, K's is 52 times and B's 40 times. K is almost exact at
  rest and wrong when the torque pumps energy. A planner then finds the plans on which the model errs in its own favour.

## A first fix that did not work: training on longer rollouts

Both LeHami and its LeWM twin are trained on 8 unrolled steps and asked to plan over 42 frames. We retrained K on
40 unrolled steps (arm KL, 3 seeds), with its predictions written before training. None of the three seeds plans:

| | drift at 42 frames | error ratio, optimal / null plan | prefers its own plan | episodes held (42 / 81 frames) |
| --- | --- | --- | --- | --- |
| K | 0.50 | 52 | 19 starts of 20 | 0 / 0 |
| KL, 3 seeds | 1.15 to 1.54 | 19 to 70 | 20 of 20, every seed | 0 / 0, every seed |

Longer training rollouts made the long-horizon prediction worse, not better. One confound remains: with 46-frame clips
there are half as many training clips, so KL took half as many optimisation steps as K, and its one-step error is 3 to
4 times larger.

## Two more checks: is the planner exploiting model error, and does on-policy data fix it?

**Pessimistic ensemble.** We planned with the three seeds of K together, penalising their disagreement on the
goal cost (mean + beta x std, each seed rescaled by its own "hanging at rest" cost). If the planner exploits errors that
differ between seeds, the seeds should disagree on the gradient's plans and agree on the optimal plan u*. The opposite
holds: disagreement is 20 times smaller on the gradient's plans than on u* (ratio 0.054, threshold 2). All three seeds
make the same error: they rate u* poorly (718, on a scale where hanging at rest is about 2,600) and their own plans well
(32), while the true physics says the reverse (0.012 against 0.56). The penalty cannot see a shared error, and the
preference for u* stays at 0.05 for the three values of beta tried (0, 1 and 3).

**Data loop.** K's planner was played in the true pendulum from 60 new starts (120 episodes, at both horizons), cut
into 240 episodes of 80 frames that were added to the training set only (validation and test unchanged). The three seeds were retrained
with K's settings. Nothing improves: 0 of 20 starts held at both horizons for every seed. Each seed rates u* 51 to 91
times worse than its own first plan (K: about 22), prefers its plan on all 20 starts, and rates well a plan that leaves
the pendulum hanging. The played episodes never go through the swing-up of u*, which is where the model is wrong, so
they do not correct it. The LeWM twin plans on the same original data, so the amount of data alone does not explain
the gap between the two models in our setup.

## What it does not establish

One task, one system, one model size, one training recipe, all trained by us: the most likely explanations are on our
side, and none of this is a general statement about symplectic world models or about LeHami. The diagnosis (steps 5
to 7) uses one training seed. The planner does go where the model is wrong, but the error is shared across seeds and
is not repaired by on-policy data; whether data through the swing-up itself would repair it was not tested. The page
and the journal keep every number with its rule.

The preference reading for K and VK (they rate their own plan above u*) rests on a weak control. The first negative
control (a shifted plan) failed (0.55, not below 0.5), so the reading was blocked. A second control (the null plan)
was then written, after the raw numbers were known; it passes (0.15) but only shows that the measure can reject a
plan that does not move at all. Treat the preference as indicative, not established (`reports/diagnostic_cause/regles.md`,
step 7a; commits 9d0e329 and b2c5541).

## What we would try next

Candidate next steps, none started: training data that goes through the swing-up itself (for example trajectories of
the true optimum); a jointly learned momentum embedding instead of the fixed Savitzky–Golay stencil, which the LeHami
paper names as a path to closing its own planning gap (Appendix D.4.3); planning backward from the goal, which the
paper also suggests (Section 4.5); and repeating the diagnosis on more than one training seed.

## Reproduce

Raw outputs are not in git; the verdict-bearing files are archived with their hashes, see `evidence/README.md`.
Rules and readings: `reports/diagnostic_cause/regles.md` (steps 1 to 9), `JOURNAL.md` (19 to 26 November).
Scripts: `scripts/diagnostic_cause.py`, `scripts/diagnostic_pente.py`, `scripts/eval_sigma_but.py`,
`scripts/diagnostic_echec.py`, `scripts/ensemble_pessimisme.py`, `scripts/boucle_donnees.py`; closed-loop tables `reports/j1bis_analyse/tables.md`. Project page: `docs/index.html`
(French).
