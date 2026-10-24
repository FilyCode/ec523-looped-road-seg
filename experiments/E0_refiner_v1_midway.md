# E0 — Refiner v1: retrospective main-run record

**Originally written:** 2026-10-20  
**Status:** Corrected retrospective record; not a preregistration

## Scope and status

This file no longer preregisters the main run or Controls A, 2c, or C.

The main-run K-curve was evaluated before this file was committed. Its numerical values are therefore retrospective observations, not predictions.

Control B is the only E0 preregistration and is documented separately in `experiments/E0_refiner_v1_rocio.md`.

Controls A and 2c belong under E2/E3 and should be evaluated and interpreted there. Control C is not part of the registered tests; any evaluation of it should be labelled exploratory.

The registered set is E1, E2, E3, and Control B, subject to the timing disclosures recorded in those files.

## Order of events and disclosure

The main run and Controls A, 2c, and C were trained before the original draft was written:

- Main run: job 8149369.
- Control A: job 8149370.
- Control 2c: job 8171438.
- Control C: job 8171751.

The original draft incorrectly stated that no evaluation artifact existed when this file was committed.

In fact, the main-run artifact at:

`$TEAM/runs/eval_refiner_v1_s11_dev/report.json`

was written on 2026-10-20 at 01:06, approximately 30 hours before this file's commit on 2026-10-21 at 07:54.

Following KL-077, the main-run curve must therefore be described as already observed. It cannot be converted into a prediction by filling the original TODO fields after evaluation.

At the time of that original commit, no evaluation artifact was identified for Controls A, 2c, or C. Their status is separate from the main run's timing issue.

The corresponding statement in `DECISIONS.md` D009's rationale also needs correction. D009 gates evaluation rather than training, but the main-run evaluation had already occurred.

## What the existing main-run numbers suggest

Quality A is higher-is-better:

**A = 0.5 × IoU + 0.3 × clDice + 0.2 × boundary IoU.**

The existing evaluation reports the following values:

| Measurement | Value | Status |
|---|---:|---|
| A(0) | 0.4646 | Known baseline |
| A(1) | Approximately 0.4986 | Implied by the reported K=0-to-K=1 gain of approximately 0.034; verify against the artifact |
| A(2) | 0.5008 | Previously reported main-run value |
| A(4) | 0.4986 | Previously reported main-run value |
| A(8) | 0.4926 | Previously reported main-run value |
| A(4) − A(0) | +0.0340 | Derived from the reported values |
| A(4) − A(1) | Approximately 0.000 | Derived using the approximate K=1 value |

These numbers suggest that most of the improvement occurs at the first step. The curve peaks early, and K=4 appears to match rather than improve on K=1.

That pattern does not support a broad claim that more loop steps necessarily improve quality. It remains possible that later steps help particular road types or stressed regions without increasing the aggregate score; those narrower claims belong in E1/E2.

Do not cite A(1) = 0.4986 as an exact measured value until it has been checked against the evaluation artifact.

## Evaluation provenance

The existing main-run dev evaluation requires a clean rerun before it is used for final comparisons.

As disclosed in E3, the evaluation records `git_dirty: true` at `81e1e46`. That commit is no longer reachable from a branch after the `rocio` branch was rebuilt.

This concerns the evaluation's provenance, not the identity of the main checkpoint. The checkpoint was trained from `feat/refiner-v1` at `51c1d34`, which is on `main`; its training-tree limitations are documented separately in KL-076.

Preserve the existing numbers as disclosed observations, but use a clean, auditable reevaluation for the final comparison artifacts.

## Exploratory expectations for the staff ablations

The following are subjective working estimates, not registered predictions or measured outcomes.

| Ablation | Exploratory expectation | Reasoning |
|---|---|---|
| Reset state | A(4) approximately 0.010 below the unablated main run | Removing carried memory may reduce accumulated context, while answer feedback remains available |
| No mask feedback | A(4) approximately 0.015 below the unablated main run | Later steps cannot directly condition their corrections on the evolving answer |

Under the intended implementation, K=1 should remain unchanged because these ablations target information carried between steps. Verify that behavior rather than assuming it.

These estimates are not confidence intervals. They should not be presented as predictions committed before the main-run evaluation.

## What would count against an iterative-feedback benefit?

An approximately zero K=4-over-K=1 gain, with a paired interval spanning zero, would provide no clear evidence that later steps improve aggregate quality.

If the retrained no-feedback control also performs comparably, the case for a meaningful iterative answer-feedback benefit would be weaker.

Neither result would establish an exact null effect. A paired tile bootstrap measures uncertainty across evaluation tiles, not variability across training seeds, and neighboring tiles may be spatially correlated.

The claim should therefore remain specific: distinguish improvement over the baseline, improvement from later loop steps, and dependence on answer feedback.

## Known caveats

- **Weak initial head:** H0 dev A is 0.4646, while H0' with the refiner loss reaches 0.4798. A claimed improvement should be compared with H0', not only with H0.
- **Control A's reach limit:** its per-step cap of 4 prevents it from flipping sufficiently confident pixels when |y0| > 4, regardless of training (KL-017).
- **Control C's training mismatch:** it does not receive the six-step batches seen by the main run in approximately 10% of batches (KL-071).
- **Training-tree provenance:** the main run and Control A started from a tree with uncommitted edits at `51c1d34` (KL-076).
- **One-seed control comparisons:** small differences can reflect training-seed variability rather than the architectural change.
- **Control C remains exploratory:** there is no registered prediction for it in this file.

## Related files

- `experiments/E0_refiner_v1_rocio.md`: Control B preregistration.
- E1: answer feedback versus recurrent memory.
- E2: local stress repair and false-positive cost.
- `experiments/E3_cap_x_steps_rocio.md`: cap-by-step interaction.
