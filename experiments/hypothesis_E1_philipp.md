# E1: Does answer feedback preserve thin-road geometry across loop steps?

**Status:** First hypothesis draft for team review  
**Date:** 2026-10-22

## Research question

Does the refiner preserve and improve sub-token road geometry mainly through full-resolution answer feedback, or can its recurrent state retain enough information to achieve the same improvement?

This experiment tests where useful geometric information is carried between loop steps. It is distinct from E0, which asks whether looping helps overall, and from H1, which concerns global tokens.

## Rationale

Rural roads have a typical width of approximately 14 pixels, below the 16-pixel token width. About 51% of the rural road skeleton lies on these narrow roads, where H0 recall is at most 0.26 (KL-019).

The refiner receives image features on a 1/16-resolution grid. In the current setup, the initial prediction, y0, is also a 64 × 64 map upsampled to full resolution. The readout can produce finer spatial structure at step 1, but subsequent steps must retain and use that structure through either:

- **Answer feedback:** PixelUnshuffle(16) exposes the 256 answer pixels within each token.
- **Recurrent memory:** the carried state z, with 192 channels.

The current design highlights PixelUnshuffle as an important architectural choice, but its contribution on the feedback input has not yet been isolated (KL-053).

## Hypothesis

Full-resolution answer feedback contributes substantially to the improvement in thin-road geometry after the first loop step.

Replacing PixelUnshuffle with 16 × 16 average pooling of tanh(y/4), followed by Linear(1, 192), should reduce the K=1-to-K=4 improvement in narrow-road skeleton recall and clDice. The effect on token-scale IoU should be smaller because average pooling retains each token's mean answer value but removes its within-token spatial arrangement.

The two arms should perform similarly at K=1 because both initially receive the relatively smooth y0.

We also predict an interaction with the reset-state ablation. Resetting z while retaining y should hurt the average-pooling arm more than the PixelUnshuffle arm: once fine-grained answer feedback is removed, the model should depend more heavily on z to preserve sub-token geometry.

## Preliminary numerical expectations

These ranges are subjective expectations to be recorded before evaluation. They are not measured effects, confidence intervals, or power estimates.

| Comparison | Expected change |
|---|---|
| Main arm, K=1 to K=4: IoU | +0.01 to +0.04 |
| Main arm, K=1 to K=4: clDice | +0.01 to +0.05 |
| Main arm, K=1 to K=4: narrow-road skeleton recall | +0.02 to +0.10 |
| Average-pooling arm: reduction in narrow-road recall gain relative to the main arm | Approximately 30–70% |
| Difference between arms at K=1: IoU | Absolute difference below 0.01 |
| Difference between arms in K=1-to-K=4 token-scale IoU gain | Absolute difference below 0.01 |
| Main arm: clDice loss under reset-state ablation at K=4 | 0.005 to 0.02 |
| Average-pooling arm: clDice loss under reset-state ablation at K=4 | 0.01 to 0.04 |

For orientation, narrow-road skeleton recall may be around 0.20–0.26 at K=1 and 0.28–0.38 at K=4. These are broad endpoint expectations, not bounds whose extremes should be subtracted to derive the paired gain.

For the average-pooling arm, a broad working expectation is a narrow-road recall gain of approximately 0.00–0.05. The relative reduction is the more important prediction; these preliminary ranges are not intended as jointly exact constraints.

Confidence in the full hypothesis is modest: roughly 35–45% as a subjective pre-evaluation judgment. Average pooling still preserves token-level coverage information, and the recurrent state may have enough capacity to retain the missing geometry. A null result is therefore plausible.

## Experimental design

Compare two arms:

1. **Main arm:** the existing PixelUnshuffle answer tokenizer.
2. **Average-pooling arm:** replace only the answer tokenizer with 16 × 16 average pooling followed by Linear(1, 192).

Keep the training recipe and paired seeds identical. The replacement removes approximately 49,000 parameters from a model with about 1.59 million parameters, so parameter count remains a small confound.

Because `cli/submission/refiner.py` is frozen (D004, KL-012), implement the variant in a separate copy of the submission package, loaded through the same `sys.modules` redirection used for control B. Rerun `scripts/gpu_checks.py` to check prefix bit-exactness.

Evaluate both arms using `scripts/run_eval.py` at K = 0, 1, 2, 4, 6, and 8, plus the reset-state ablation. Treat K=1 to K=4 as the primary comparison; the other loop depths characterize the trajectory.

Add a CPU analysis script for skeleton recall by ground-truth road-width bin, including a primary bin below 16 pixels. Fix the width estimation and skeleton-matching rules before evaluation.

Three seeds per arm are preferred. With the main seed-11 run already available, this requires five additional training runs: approximately 3 GPU-hours at 0.6 GPU-hours per run.

## Analysis and interpretation

The primary contrast is the difference between arms in narrow-road recall gain:

**D = (recall_main,K4 − recall_main,K1)
      − (recall_pool,K4 − recall_pool,K1).**

The predicted sign is positive.

The second contrast is the reset-state interaction: the clDice loss should be larger in the average-pooling arm than in the main arm.

Use paired tile bootstrap intervals for evaluation-set uncertainty and report variability across training seeds separately. At this scale, seed spread may be approximately 0.003–0.01 in IoU. A single training seed cannot reliably resolve effects below about 0.01, and a tile bootstrap does not replace replication across seeds.

The hypothesis is supported if the main arm has a larger narrow-road recall gain, with uncertainty supporting a positive difference, and the reset-state interaction has the predicted sign.

It is weakened if the arms show similar gains and similar reset-state sensitivity. A precise null would argue against the claim that full-resolution feedback is the dominant channel; an imprecise null would remain inconclusive. An opposite-sign result would contradict the proposed mechanism.

Mixed outcomes should be reported directly. For example, an IoU difference without a narrow-road recall or clDice difference would not establish the proposed geometric mechanism.

## Caveat before registration

Recheck the y0 assumption when the staff baseline becomes available on November 2. A sharper, full-resolution initial prediction could make the tokenizer matter at K=1 and would weaken the current prediction of near-equivalent first-step performance.

Review and finalize this draft under the course AI policy, then commit the hypothesis before the evaluation it governs, as required by D009.
