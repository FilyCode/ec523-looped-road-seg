# Candidate 3 summary: the reserved-fold hedge (5th submission)

Same format as `docs/EXPERIMENT_GUIDE.md`'s own per-test cards: what it is, what changed, why we tried
it, how we tested it, what came out, what we conclude, what to try next. Written 2026-12-06, after the
class leaderboard scored our shipped final below the midway submission (43.57 vs 45.32); updated 8 Dec
with seeds 12 and 13, matching the project's 3-seed standard. This is not report text (course AI policy):
use it to understand and check, then write.

## What it is

`cv5_w13_tversky_hole2_prog16_r0_e21_reserved`, seeds 11/12/13 — the exact same recipe as the shipped
final model (DINOv3-L/16 encoder, `d=192, depth=3, heads=6, n_global=4, window=8`, dw7 local mixing,
mixffn, RGB readout, smoothing, Tversky loss alpha 0.3/beta 0.7, hole loss lam=2/r=2, progress loss
"prog16" m=16 window=4), trained on `cv5_v1` CV folds 1-4 only (about 3362 of 4191 labelled tiles). Fold 0
(829 tiles, one of the well-balanced folds, urban share 0.420) is reserved: never seen by the refiner's
gradients, and its first-guess head during training/validation (`h0_cv5_v1_x0`) was itself trained
excluding fold 0, so there is no leakage through H0 either. Stop epoch 21 (vs. the shipped final's 33).

## What changed from the shipped final

| | Shipped final | Candidate 3 |
|---|---|---|
| Training data | 100% of labelled tiles (train+dev+holdout, D030) | folds 1-4 only (~80%) |
| First-guess head (production) | `baseline_h0_cv5_v1_all` (also all-data) | `baseline_h0_v1` (train-split only) |
| Stop epoch | 33 (D062) | 21 |
| GPU-hours | 7.0 | 4.1 |

Architecture, loss, schedule shape and encoder are identical. Nothing else differs.

## Why we tried it

The shipped final has no genuine held-out number: every labelled tile we have went into either its
training or the dev-based recipe search that chose Tversky, the stop epoch and every other component
(`docs/KNOWN_LIMITATIONS.md` KL-159, "winner's-curse bias of unknown size"). When the class leaderboard
showed the shipped final scoring *below* the midway submission despite being far ahead on every internal
number we have (dev 69.514 in-sample, CV 57.0-59.3 post-selection), there was no way to check beforehand
whether this was foreseeable. Candidate 3 exists to produce one honest number: how does this exact recipe
do on tiles it has truly never seen, with no leakage at any level (gradients or first guess).

## How we tested it

Reused the existing `cv5_v1` CV infrastructure rather than building a new split: `cv_round: 0` already
means "train on every fold except 0, validate on fold 0 with the x0-excluding head"
(`scripts/train_refiner.py:dev_validator`, verified by reading the code, not assumed). The only change
from the original `cv5_w9_..._r0` CV screening run (which trained the full 60-epoch schedule) was
`stop_epoch: 21`, to get deployable weights at that specific point (only the final epoch's weights are
saved per run, so an earlier epoch needs its own training pass).

- Trained via `scripts/qsub/train_refiner.qsub`: seed 11 (job 9121057, 14,237 s / 4.10 GPU-h), seed 12
  (job 9157064), seed 13 (job 9157065) - all three `TRAIN_DONE` at epoch 21/21.
- Scored on fold 0's own staff manifest (`splits/manifests/cv5_v1_fold0.json`, 829 tiles) with the
  fold-0-excluding baseline (`baseline_h0_cv5_v1_x0.safetensors`), via `scripts/run_eval.py`: seed 11 (job
  9123695), seed 12 (job 9161278), seed 13 (job 9161279).
- Packaged (seed 11 only so far) with `scripts/build_final_package.py` (production baseline
  `baseline_h0_v1`, since the x0-excluding head is a validation-only artifact, not meant for deployment)
  and verified `PACKAGE_OK` (job 9127452: 0 differing pixels at K 0/1/2/4/8 against both the staff
  evaluator and a fresh `run_predict` rerun, prefix consistency confirmed through `--all-rounds`).
- Long-K sweep K0-16 run for a loop-stability check, seed 11 only (job 9145378), guarded against scoring
  the wrong checkpoint (A at K 0,1,2,4,8 matched `eval_dev/report.json` to 1e-6 exactly).
- Domain balance of the training pool checked directly: folds 1-4 combined have urban share 0.4417,
  within 0.4 points of the full pool's 0.4374 - not a meaningful confound.
- Figures (3-seed mean + per-seed spread, vs. midway/candidate 1/the shipped final):
  `docs/figures/candidate3/a_by_k_candidate3.png`, `score_comparison_candidate3.png` (built by
  `scripts/candidate3_figures.py`).

## What came out

- **Fold 0 (genuine held-out), 3 seeds: SCORE 56.517 / 56.357 / 56.874, mean 56.58, SD ~0.26** (A4 0.5704
  / 0.5672 / 0.5736). The spread (0.52 points, seed 12 to seed 13) sits inside the project's own
  established noise band for a 3-seed arm (0.06-0.27 SD, `docs/EXPERIMENT_GUIDE.md` Part 0) - this is not
  a lucky single-seed result, three independent runs land within half a point of each other. This is the
  only number in the project, for any model, that is both (a) on data the specific scored model never
  trained on and (b) not the same tiles used to pick the recipe in the first place for *this* fold
  specifically.
- `eval_dev` (1112 tiles, partly in-sample: folds 1-4 include some originally-"dev" tiles), seed 11 only:
  SCORE 60.864 - not a clean generalization number, kept only because the package-verification check
  needs a matching reference run.
- Long-K (`eval_dev`, same partly-in-sample caveat, seed 11 only): peaks at K7 (A=0.6381), decays gently
  and monotonically to A=0.6304 by K16 (-0.0077) - no collapse, same shape as the shipped final's own
  long-K curve (peak K6 0.7027 -> K16 0.6958, -0.0069).
- `PACKAGE_OK` (seed 11), byte-identical `infer.py` to every other package built this session (sha256
  `792aa3e0...`), so nothing about how the loop runs differs from the shipped final - only which
  weights are loaded.
- Figures show candidate 3 alongside midway and candidate 1 (both already 3-seed, from before this
  session) with proper mean + per-seed-spread treatment; the shipped final appears as a single dashed
  line since it has no 3-seed version at all, on any data, anywhere in the project.

## What we conclude

The 3-seed mean (56.58) sits just under the shipped recipe's own 5-fold CV range (59.343 / 57.036 /
57.482 / 57.909 / 57.862, `docs/REPORT_FACTS.md` section 0.2), consistent with training on less data
(80% vs the ~80% each CV fold itself trains on, but for fewer epochs: 21 vs those runs' full 60-epoch
schedules) rather than anything qualitatively different. With three seeds landing within 0.52 points of
each other, this is now a result backed to the same standard the rest of the project holds itself to,
not a single-run estimate that might move substantially on a rerun. It is not comparable to the shipped final's 69.514 (in-sample)
or to the leaderboard's 43.57/45.32 (different data entirely, outside our access). It does not resolve
why the shipped final underperforms midway on the real leaderboard - that remains an open hypothesis
(KL-159 winner's-curse, compounded by D030's all-data training removing every internal check), not
something this candidate's own held-out number can confirm or rule out. What it does establish: this
recipe, trained conventionally rather than on every tile we have, generalizes to unseen-by-it data at a
level consistent with the project's own CV estimates - no hidden collapse, no surprise.

## What to try next

- Resubmit candidate 1 and/or candidate 3 - the only way to get a real external data point, since no
  internal number (including this one) has been shown to predict leaderboard standing.
- Package and `PACKAGE_OK`-verify seeds 12 and 13 too if either is going to be considered for actual
  resubmission rather than just the verification check seed 11 already passed.
- If time allows: ask a TA what the leaderboard's "correctness of loop (out of 12)" check actually
  measures per sub-item - the shared, byte-identical `infer.py` across every package we've built means a
  weights-only swap (candidate 1 or 3 instead of the shipped final) should not by itself change that
  number, which is worth confirming rather than assuming.
- A genuinely fresh held-out slice is not reconstructible now (every tile has already contributed to
  some decision); the closest further step would be pre-committing to never using fold 0's score again
  in any future candidate selection, so it stays a clean checkpoint going forward even though its
  history is not perfectly virgin.
