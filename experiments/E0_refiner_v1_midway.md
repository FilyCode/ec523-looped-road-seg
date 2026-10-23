# E0 — Refiner v1 midway pre-registration

Written: 2026-10-20. Covers the main run and controls A, 2c and C.
Control B's prediction is a separate file, `experiments/E0_refiner_v1_rocio.md` (author: rrquiroz).

<!-- FLAG (not team text, remove when fixed): the paragraph below states that no evaluation
     artifact existed when this file was committed. That is contradicted by
     $TEAM/runs/eval_refiner_v1_s11_dev/report.json, written 2026-10-20 01:06 for the main-run EMA
     checkpoint (A(0) 0.4646 ... A(8) 0.4926, SCORE 49.713) -- about 30 hours before this file's
     commit on 2026-10-21 07:54. The same claim appears in DECISIONS.md D009's rationale.
     Consequence: the main run's K-curve is observed, not predictable, so the "Predicted numbers
     (main run)" section below cannot honestly be filled as a prediction. Controls A, 2c and C have
     no evaluation artifact and are unaffected. The team writes the corrected wording. -->

**Order of events (KL-077):** the main run, control A, control 2c and control C were all trained
(jobs 8149369, 8149370, 8171438, 8171751) before this file was written. Training produces no dev
number, and no evaluation artifact (`report.json`, `eval_k*.json`) existed for any of these
checkpoints at the time this file is committed. Per `DECISIONS.md` D009, the pre-registration gates
**evaluation**, not training: these predictions are written and pushed before any dev or holdout
evaluation of these checkpoints, including the two staff ablations.

## Hypothesis

<TODO, whole team: does looping help? e.g. "A(4) > A(1) > A(0) on dev, and both staff ablations
(reset-state, no-mask-feedback) lower A(4)." Known reference points: H0 dev A = 0.4646 (A(0) is
therefore already known, not a prediction); H0' (refiner loss) dev A = 0.4798 -- a real gain
should beat H0', not just H0.>

## Predicted numbers (main run)

<TODO, whole team: A(1), A(2), A(4), A(6), A(8), A(4)-A(1), A(4)-A(0), and the expected change
under --ablation reset-state and --ablation no-mask-feedback. See the FLAG above first: these
numbers already exist in an artifact, so they are reported, not predicted.>

## What would count against looping

<TODO, whole team: e.g. "the A(4)-A(1) bootstrap CI95 includes 0 -> the gain is a better second
head, not looping.">

## Known caveats (team-documented, not predictions)

- The first guess is a weak head: H0 dev A 0.4646, H0' 0.4798 -- a claimed gain should beat H0', not H0.
- Control A's per-step cap of 4 means it cannot flip confident pixels (|y0| > 4) regardless of
  training (plan Status, "Final review F1"; `KNOWN_LIMITATIONS.md` KL-017).
- Control C trains without the 6-step batches the main run sees in ~10% of batches (KL-071).
- Main and control A started from a tree with uncommitted edits at 51c1d34 (KL-076).

## Control A — matched one-step (K=1, cap 4)

<TODO, owner: whoever trained/owns this run. Prediction for A(4, main) - A(1, A).>

## Control 2c — retrained no-feedback

<TODO, owner: whoever trained/owns this run. Scored with --ablation no-mask-feedback (score is
null by design, KL-066); prediction is on the per-K quality numbers, not a leaderboard score.>

## Control C — 4 untied cores

<TODO, owner: whoever trained/owns this run. Prediction for A(4, main) - A(4, C): does sharing one
core cost anything? First GPU run of the offline `--variant untied` eval path (KL-074) -- note
that uncertainty explicitly in the prediction's confidence.>

## Control B — one step, persistent per-step cap 16

Moved to `experiments/E0_refiner_v1_rocio.md` (author: rrquiroz, written 2026-10-20 before Control
B's training job was submitted).
