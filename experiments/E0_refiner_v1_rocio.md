# E0 — Control B: one step with matched total reach

**Author:** rrquiroz  
**Originally written:** 2026-10-20, before Control B's training job was submitted  
**Status:** Control B preregistration; later status updates are identified separately

## Scope

Control B is the only E0 preregistration.

The main-run curve is a retrospective observation, documented in `experiments/E0_refiner_v1_midway.md`. Controls A and 2c are covered under E2/E3. Control C remains exploratory.

This file tests whether a one-step model can match the main model's four-step quality when both have the same maximum total logit reach.

## Order of events

Control B had not been trained when this prediction was written. The prediction therefore preceded both its training and its evaluation.

Under `DECISIONS.md` D009, preregistration gates evaluation rather than training. This prediction was to be committed and pushed before Control B was evaluated.

The reasoning below uses the already-observed main-run K-curve. It is a prediction of Control B's outcome, not a prediction of the main run.

## What Control B isolates

Control A is trained for one step with a per-step cap of 4:

`refiner_v1_k1_s11`

It cannot move a pixel's logit by more than 4. The main model evaluated at K=4 can move a logit by up to 16 across its four steps.

A main-versus-A gap therefore mixes two explanations:

- Repeated refinement may help.
- The main model may simply have more total output reach.

Control B uses the same one-step training recipe as Control A but raises the per-step cap to 16. It matches the main model's maximum four-step reach in a single step.

This controls maximum reach, not the training curriculum or the path taken through intermediate predictions.

## Prediction

**A(4, main) − A(1, B):**

- **Point estimate:** approximately −0.002.
- **Subjective prediction range:** −0.015 to +0.010.

Quality A is higher-is-better:

**A = 0.5 × IoU + 0.3 × clDice + 0.2 × boundary IoU**

as defined in `cli/metrics.py`.

A negative contrast means Control B's one-step result is better than the main model's four-step result.

The prediction range expresses subjective uncertainty. It is not a statistical confidence interval.

## Reasoning

The main model gained approximately 0.034 from K=0 to K=1. It then peaked at K=2 and declined at later evaluated steps:

- A(2) = 0.5008.
- A(8) = 0.4926.

The difference is approximately 0.008.

This suggests that a model trained specifically to make one large correction, with a cap of 16, could match or slightly outperform the main model at K=4.

However, the main curve does not establish what Control B will do. The main model was trained with a multi-step curriculum, whereas Control B is trained only for K=1.

At the time of writing, Control A had not been evaluated. Its result is important because it shows whether one-step training helps or hurts while holding the per-step cap at 4.

The prediction range is deliberately broad because these training effects remain uncertain.

## Confidence

**Low to medium.**

Confidence would increase after measuring Control A's A(1), because that comparison helps separate the effect of one-step training from the effect of increasing the cap.

## Interpretation

A Control B result close to the main model would be consistent with the claim that a large part of the main-versus-A gap comes from output reach rather than repeated refinement.

A main-minus-B contrast clearly above the predicted range would count against the expectation that one large step can match four smaller steps. A contrast below the range would indicate a larger one-step advantage than expected.

If the paired 95% bootstrap interval contains zero, report the comparison as inconclusive at the available resolution. That outcome does not establish exact equivalence.

Control A also matters for interpreting the mechanism. If its measured A(1) is far below the main model's A(4), that would weaken the assumption that one-step training does not itself reduce quality. Any recovery by Control B would then be more plausibly associated with its larger cap, although one seed cannot fully separate these effects.

## Implementation and provenance

The following status notes describe the setup as it stood on 2026-10-20.

- **GPU certification passed.** Checks confirmed prefix bit-exactness at cap 16 and verified that one step can move a pixel's logit by more than 4. The artifact is `$TEAM/runs/gpu_checks_capb/result.json`, job 8171153; all checks passed.
- **The frozen submission is unchanged.** The variant runs through `cli/submission_rrquiroz/`, a copy of the frozen refiner with `cap` exposed as a constructor argument and persistent buffer. Its default is 4.0 for bit-exact parity.
- **Staff prediction code is used unchanged.** `scripts/run_predict_capb.py` loads the variant through a `sys.modules` redirect.
- **The default source hash is misleading for this variant.** `predict.py` hashes the literal `cli/submission/` directory rather than the redirected module (KL-070). Use `report.json["submission_capb_source_sha256"]` from `scripts/run_eval_capb.py`, not `run.json["submission_source_sha256"]`.
- **Control B was not yet trained at original writing.** Training was not gated, but evaluation was.

## Later status updates

These updates are not part of the original prediction.

**2026-10-22:** Control B had finished training at:

`$TEAM/runs/refiner_v1_capb_s11`

Configuration: cap 16.0, `step_weights [1.0]`, seed 11. Training took approximately 0.19 GPU-hours. It was still unevaluated at that update.

**Subsequent disclosure recorded in E3:** Control B's evaluation artifact completed on 2026-10-23 at 10:16. Its evaluation was later rerun from a clean tree at `1b2f2c1`, with bit-identical numbers.

Those measured numbers were not included in the material used to prepare this revision. The result section below therefore remains unfilled.

## Result

**To be completed from the measured comparison artifact. Do not modify the original prediction in response to the outcome.**

Record:

- Measured A(4, main), from a clean main-run evaluation.
- Measured A(1, B).
- Main-minus-B contrast and paired 95% bootstrap interval.
- Paths and provenance of the evaluation and comparison artifacts.
- Whether the result was consistent with the predicted point estimate and range.
- What the original reasoning missed, if the outcome differed.
- The role of Control A's measured result in interpreting the comparison.

**Measured outcome:** TODO — empirical values required.
