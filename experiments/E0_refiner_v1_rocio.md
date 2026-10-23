# E0 (rrquiroz) — Control B pre-registration

Written: 2026-10-20, before Control B's training job was submitted. Author: rrquiroz.

My prediction file. The team's predictions for the main run and controls A, 2c and C are in
`experiments/E0_refiner_v1_midway.md`, whose "Known caveats" section also applies here.

**Order of events (KL-077):** Control B had not trained at all when this was written, so this
prediction precedes both its training and its evaluation. Per `DECISIONS.md` D009 the
pre-registration gates evaluation; this file is committed and pushed before Control B is evaluated.

## Control B — one step, persistent per-step cap 16

**What it isolates**: Control A (K=1, cap 4, `refiner_v1_k1_s11`) can never move a pixel's logit
by more than 4, while the main run's K=4 can move it by up to 16 (`KNOWN_LIMITATIONS.md` KL-017) --
so a main-vs-A gap alone cannot separate "iteration helps" from "the main run simply has 4x the
reach." Control B is the same one-step training recipe as Control A but with the per-step cap
raised to 16, matching the main run's total reach in a single step.

**Prediction**: A(4, main) − A(1, B) between **−0.015 and +0.010**, point estimate near **−0.002**
(quality `A` is higher-is-better, `0.5·IoU + 0.3·clDice + 0.2·boundary_iou`, `cli/metrics.py`; a
negative value means Control B's one-step result is slightly *better* than the main run's
four-step result). This is a subjective prediction range, not a statistical confidence interval.

**Reasoning**: The main run gained most of its score going from K=0 to K=1 (+0.034), then
*declined* from K=2 onward (K=2 0.5008 → K=8 0.4926, a drop of 0.008) -- this is the robust part
of the pattern. That makes it plausible a one-step model trained specifically for a single large
step (cap 16) could match or outperform the four-step main run, which is partly undercut by its
own later steps. But this evidence does not establish the outcome: the K-sweep comes from a
*differently trained* model (the main run's multi-step curriculum, not a K=1-only recipe), and
Control A -- which would show whether K=1-only training helps or hurts independent of the cap --
has not been evaluated yet. The range is deliberately wide for this reason.

**Confidence**: low-to-medium. Would rise once Control A's own `A(1)` is measured (it isolates
whether K=1-only training alone, holding cap fixed, already explains part of this prediction).

**What would count against it**: Control A's measured `A(1)` turning out far below the main run's
`A(4)` would undercut the assumption that training specifically for one step doesn't itself hurt
quality -- in which case Control B's result would need to be attributed mostly to the cap increase
rather than to one-step training generally. A result where the `A(4,main) − A(1,B)` bootstrap CI95
contains 0 is a legitimate "inconclusive" outcome, not a failure of the prediction.

**Status and caveats** (as of writing, 2026-10-20):
- Architecture already GPU-certified: prefix bit-exactness at cap=16, and a direct regression
  confirming a single step can move a pixel's logit by more than 4 (something a cap-4 model can
  never do) -- `$TEAM/runs/gpu_checks_capb/result.json`, job 8171153, all PASS.
- Runs through `cli/submission_rrquiroz/` (a copy of the frozen refiner with `cap` as a constructor
  arg / persistent buffer, default 4.0 for bit-exact parity; `cli/submission/` itself is never
  edited, preserving the D004 freeze) via a `sys.modules` redirect in `scripts/run_predict_capb.py`
  so the real staff `predict.py` evaluates it unmodified.
- Known gap (KL-070): `predict.py`'s own `run.json.submission_source_sha256` reads the literal
  `cli/submission/` directory, not `sys.modules` -- it will show the *main run's* code hash, not
  `submission_rrquiroz`'s. `scripts/run_eval_capb.py`'s `report.json["submission_capb_source_sha256"]`
  has the correct hash; use that field, not `run.json`'s.
- Not yet trained. Per `DECISIONS.md` D009, this prediction must be committed (and pushed) before
  Control B is *evaluated* -- training is not gated.

<!-- Status note (not part of the prediction; added 2026-10-22): Control B has since trained --
     $TEAM/runs/refiner_v1_capb_s11, cap 16.0, step_weights [1.0], seed 11, 0.19 GPU-h, finished.
     Still unevaluated. The bullet above is left as written: it was true on 2026-10-20. -->

## Result <!-- filled after evaluation; nothing above this line changes -->

<TODO, rrquiroz: outcome by the decision rule above, the number from the comparison artifact, and
what the reasoning missed if the prediction was wrong.>
