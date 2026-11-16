"""The protocol's "same 8 supervised rollout steps" for a0q, b0s and b3f, read from LeHami's own configs.

`num_preds` is not the number of rollout steps: it sets the clip length T = history_size + num_preds. The rollout
length is computed in each model's `_forward` (`models/lehami/builders.py`): LeHami unrolls from the anchor of its
4-frame causal momentum stencil and needs 2 frames after its last target; LeWM unrolls after its history_size
context frames. Checked both ways (rule 31): a0q with num_preds read as 8 would unroll only 2 steps.
"""
from pathlib import Path

import yaml
from lehami.derivative import ANCHOR_OFFSET, CENTERED_HALFWIDTH

EXP = Path(__file__).parents[1] / "third_party/LeHami/lehami/training/configs/experiment"
ARMS = {"a0q": "phase2_lehami_sg_sep_conv_w1_swingup_exp079_a0q.yaml",
        "b0s": "phase0_lewm_ms_conv_w1_swingup_exp072_b0s.yaml",
        "b3f": "phase0_lewm_ms_conv_w3_free_swingup_exp099_b3f.yaml"}


def unrolled_steps(cfg, hamiltonian):
    T = cfg["history_size"] + cfg["num_preds"]
    T_eff = T - cfg["model"].get("enc_window", 1) + 1  # a temporal encoder eats W - 1 lead-in frames
    if hamiltonian:
        return T_eff - 1 - CENTERED_HALFWIDTH - ANCHOR_OFFSET
    return T_eff - cfg["history_size"]


def test_the_three_arms_supervise_eight_rollout_steps():
    cfgs = {k: yaml.safe_load((EXP / f).read_text()) for k, f in ARMS.items()}
    assert [unrolled_steps(c, k.startswith("a")) for k, c in cfgs.items()] == [8, 8, 8]
    assert cfgs["a0q"]["num_preds"] == 13 and cfgs["b0s"]["num_preds"] == 8  # the numbers that looked like a gap
    wrong = dict(cfgs["a0q"], num_preds=8)  # broken on purpose: a0q aligned on b0s's num_preds
    assert unrolled_steps(wrong, True) != 8
