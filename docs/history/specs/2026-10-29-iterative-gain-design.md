Status: Archived 2026-11-02: superseded by docs/superpowers/specs/2026-10-31-data-h0-encoder-design.md and docs/superpowers/plans/2026-11-02-wave4.md (D022, D023).

# Iterative gain: a higher score with gains at every step (design, 2026-10-29)

Status: APPROVED (owner, 2026-10-29).

Owner rulings (2026-10-29):

- Base = k_final with the edge loss back (edge_w 30). The aim is improvement at least up to K4, then a much
  higher total score.
- No step counter: build without one, and ask staff.
- Ceiling checks and redesign runs start now on DINOv2; the winners rerun if the encoder changes on Nov 2.
- Deadline: December only. G3 (Nov 8) is a progress checkpoint, not a recipe freeze.

## 1. Intent

The owner's aim (2026-10-29): a much higher final score, and a loop that keeps improving after step 1. In order
of priority:

1. A clearly higher staff score than the current recipe (k_final, wave 2). The owner named 80% quality. Whether that
   is reachable is measured first (§4). It is not assumed.
2. No step may make the prediction worse: score(K8) ≥ score(K4) ≥ score(K2) ≥ score(K1).
3. Preferred shape: 40–60% of the total gain (K0 → K4) at K1, the rest in steps 2–4 and beyond.

Shape (2, 3) is a means, not the goal. A design that raises the K4 score without the preferred shape still beats
one with the shape and a lower score.

## 2. Where we are (measured; dev; `v2s_k_final_s11/eval_dev/eval_k*.json`, seed 11 only)

| K | quality | road IoU | clDice | boundary IoU | skeleton precision | skeleton recall |
|---|---|---|---|---|---|---|
| 0 (our H0 y0) | 0.465 | 0.549 | 0.584 | 0.074 | 0.79 | 0.46 |
| 1 | 0.502 | 0.581 | 0.643 | 0.090 | 0.82 | 0.53 |
| 2 | 0.509 | 0.583 | 0.664 | 0.090 | 0.85 | 0.54 |
| 4 | 0.511 | 0.584 | 0.674 | 0.084 | 0.87 | 0.55 |
| 8 | 0.506 | 0.579 | 0.671 | 0.077 | 0.87 | 0.55 |

- About 80% of the K0 → K4 gain arrives at K1. Boundary IoU peaks at K1–K2 and then falls. K8 is below K4.
- The model misses roads more than it invents them: skeleton precision 0.87, recall 0.55.
- The edge loss is what keeps later steps improving (measured, dev, 3 seeds each, quality K1/K2/K4/K8 from
  `v2s_<arm>_s<seed>/eval_dev/eval_k*.json`): kitchen and k_nogate (edge loss kept) rise to K8 on 3/3 seeds;
  k_noedge and k_final (edge loss removed in wave 2) fall at K8 on 3/3 seeds, and their boundary IoU falls after K2.
  Mean staff score: kitchen 50.39, k_nogate 50.40, k_final 50.52, a gap inside the placebo spread (KL-104). The
  wave-2 removal was right by the score rule and wrong for the curve.
- K8 is not trained directly (K = 4 at 90%, K = 6 at 10%, `$TEAM/runs/screen/cfg/k_final.json`); kitchen trains
  the same mix and still rises, so the K horizon is not the main cause.
- Prior attempts: `random_k` (screen arm randk, kmax 6) was dropped at s11 (−0.555, `docs/SCREEN_RESULTS.md`);
  fixedpoint failed; the progress loss is already in the recipe.
- Rules that bind every design (`cli/README.md`):
  - the refiner sees only frozen encoder features (ours: DINOv2-B/14, D002; one token per 16×16 pixel block),
    y0 (our H0) and its own y_t, never the RGB image;
  - the runner never passes the requested K;
  - `model.core` is the same module at every step;
  - the output must depend on the loop.
- Scored K values: K1, K2, K4 and stress K4 (weights 0.2 / 0.2 / 0.4 / 0.2). K8 is not scored. K8 ≥ K4 is the
  owner's robustness requirement.
- Readout: a rank-192 decode of ±4 ground-truth blocks gives A = 1.000 (KL-053, job 8140548), but that is only the
  decode side as a PCA upper bound; the feedback path is unmeasured, and the pinhole lattice (KL-094) is a readout
  artifact that grows with K. K-curve numbers are reported on both staff masks and fill16 (`REPORT_FACTS.md`).

## 3. Goals, non-goals, anti-goals

- Goals: a higher score than W3_REF / the wave-3 winner by the D021 rules; no K-curve regression up to K8; a
  measured ceiling, so the report can say how far the setup can go.
- Non-goals: K beyond 8; inference speed; changing the staff runner or the metric.
- Anti-goals:
  - a design that raises one seed and is inside the placebo spread (D021 pooled controls apply);
  - a design the staff loader cannot run, such as one that needs the requested K, separate cores per step, or a
    bypass of the loop;
  - a design that silently uses inputs the rules forbid.

## 4. Phase 0: ceiling probes (runs alongside wave 3; about 1–3 GPU-h)

Questions: is the limit the loop, the features, or overfitting? Is 80% possible?

| Probe | What | Reads as |
|---|---|---|
| P1 train-fit | Evaluate k_final s11 on its own training tiles, at K1, K2, K4 and K8, with the same metric | Train score far above dev means overfitting or a generalisation gap: regularisation and augmentation matter more than the loop. Train ≈ dev means underfitting or an information limit: go to P2. |
| P2 feature ceiling | One big one-shot head on the same frozen features + y0, no loop, trained to convergence (much more capacity than the refiner; architecture left to the builder) | The best single-pass score the features allow. Close to k_final means the features are the limit: only the encoder question (§6) can move the score much. Well above k_final means the loop or refiner is the bottleneck. |
| P3 oracle feedback | Feed the ground truth as y_t at step t, then run 1–4 more steps | Whether the model keeps a correct answer (it should stay near A = 1) or drifts. Drift points to the K8 drop. |

P2 is a measuring instrument, not a submission: it would break the loop rule.

## 5. Phase 2: three redesigns (after wave-3 r1 on Friday and Phase 0)

The base for all three is B = k_final + edge loss (edge_w 30), owner ruling. It equals the wave-2 run k_nogate,
which already has seeds 11–13 (staff score 50.61 / 50.20 / 50.38) and rises to K8 on 3/3 seeds. Two new placebos
on B (seeds 11–13) give the pooled controls (n = 9). Wave-3 additions that pass D021 are stacked onto B in wave 4,
not here. Each is one arm, trained on
seeds 11–13 and judged by the D021 pooled-control rules, plus the K-curve criteria in §5.4. The four wave-3
research arms (w3_znoise, w3_resid, w3_skeltok, w3_ktrain/karch) report first. If one of them already fixes the
flat curve, it becomes the base and the matching redesign below is dropped.

### 5.1 R-mono: no-regression training (training only, small)

- First candidate (cheapest): the base with the edge loss back (edge_w 30). Then, only if K8 still falls: K up to 8
  in training (note: randk with kmax 6 alone failed in the screen).
- Add a hinge term Σ_t max(0, L_t − L_{t−1} + margin) over the unrolled steps, with L_t the per-step loss
  (BCE + Lovász hinge + soft clDice, weights [1, 1, 0.5], `losses.step_loss`). The term punishes any step that gets worse.
- Expected: removes the K8 drop. May flatten the curve rather than add later gains.

### 5.2 R-roles: coarse-to-fine step roles (small model change + losses)

- No step counter (owner ruling). The role is not an input: one shared core is trained so that the loss on
  unrolled step t emphasises that step's role, and the model has to read its stage from y_t and z. If staff allow a
  counter (§6 c), a counter variant is a later arm.
- Per-step loss emphasis:
  - step 1: area losses (BCE, Lovász), to find the roads;
  - steps 2–3: connectivity (soft clDice, skeleton recall);
  - steps 4 and later: boundary (edge loss, boundary-band BCE).
- Every step keeps a small full loss, so no step may break what an earlier one fixed.
- Targets the measured weak spots: missed thin roads (recall 0.55) and edges that get worse after K2.

### 5.3 R-denoise: denoising refiner (largest; SegRefiner-style)

- Training: build a corrupted mask y~ from the ground truth at a random level s ∈ (0, 1]. Corruptions mimic y0's
  measured errors: erased road segments, dilated or eroded edges, false blobs, logit noise; mixed with real y0 and
  model outputs. The model, given y~ and the step count, predicts the clean mask.
- No step counter (owner ruling): the model is not told the level. It reads the damage from y_t itself, as a
  blind denoiser, trained on a spread of levels. Training pairs each level with a target that is only partly
  cleaned, for example a mask one level less damaged. That way each step removes part of the damage, not all of
  it, and later steps keep refining.
- Then unrolled fine-tuning on real chains (K random in 1..8), so the chain from the real y0 is what gets trained.
- References: SegRefiner, https://arxiv.org/abs/2312.12425 (refinement as a diffusion process; already in
  `docs/IMPROVEMENT_IDEAS.md` §1); CascadePSP, https://arxiv.org/abs/2005.02551.
- Port cost: inference code unchanged (training-only change), unless a corruption-aware head is added (KL-100).

### 5.4 Judging (fixed before any eval, as D009)

- Score: the D021 rules against pooled controls (base + 2 placebos, n = 9). Pre-registered as a new wave-4
  amendment.
- K-curve, report only, no verdict:
  - monotone K1 ≤ K2 ≤ K4 ≤ K8 on 3/3 seeds;
  - share of the K0 → K4 gain at K1 (owner's preferred band 40–60%);
  - K8 − K4.
- A redesign that passes on score goes into wave 4 (combine, leave-one-out, holdout once vs v1, December).

## 6. Outside the current inputs (owner: ask staff now)

Our own encoder is already allowed (professor, in writing, 2026-10-16; D002); how such a submission is scored is
still open (`docs/TEAM_TODO.md`). The team asks staff (team writes the message):

- (a) how a submission with its own encoder is scored;
- (b) whether the refiner may use the full-resolution RGB, for example a small trainable edge branch;
- (c) whether a step count kept inside the state z is allowed (the runner never passes K; our own contract text,
  `CLAUDE.md` and `docs/GETTING_STARTED.md`, says "no step counter"). If P2 shows the features are the limit, this is
the main lever for road IoU and boundary IoU. Until staff answer, all work stays inside the rules.

## 7. Cost and order

| Step | When | GPU-h |
|---|---|---|
| Phase 0, P1 + P3 | now | about 1 |
| Phase 0, P2 | now | about 2–4 |
| Wave-3 r1 read | Fri Oct 30 morning | 0 |
| R-mono, R-roles, R-denoise: code, tests, smoke | Oct 30 – Nov 4 | small |
| 3 arms × 3 seeds + 2 placebos on B × 3 seeds | about Nov 4–8 | about 25–40 |
| Rerun of the winners if the encoder changes (Nov 2 decision) | after Nov 8 | about 10–20 |

This competes with wave-3 r2 (up to about 120 GPU-h) for the same 4–6 GPUs. The builder orders the queue as wave-3
r2 first, unless the owner says otherwise.

## 8. Left to the builder

- P2 head architecture and training length.
- Hinge margin; K distribution.
- Role boundaries; the corruption mix and level schedule.
- Exact loss weights.

Each choice is recorded in DECISIONS with its reference.

All arms must:

- pass the staff-loader checks (`run_eval.check_checkpoint`, strict load);
- keep the single shared core;
- add tests that pin the old behaviour when the new options are off.

## 9. Calls made by the author (owner may overrule)

- "80%" is read as an absolute staff score of about 80 (A ≈ 0.80); Phase 0 reports how far the setup can go
  towards it.
- P1 uses the out-of-fold y0 that training uses (`train.oof_y0`), not the full-Train H0 (whose K0 on train tiles is
  inflated); no augmentation and no stress copies.
- K-curve numbers are reported both on staff masks and on fill16 (KL-094 pinholes grow with K).
- R-mono's first arm is B itself. The extra hinge and K-to-8 arm is built only if B still falls at K8 on any seed.
- The wave-3 r1 results do not change B; they feed wave 4.

## 10. Owner rulings 2026-10-30

- Add `ig_augall` to this wave: d4 grid symmetries + re-encoded mirrors and rotations together + stress fraction
  0.4, on B, 3 seeds. Plan Task 4b.
- Final December model: once wave 4 freezes the recipe, retrain H0 and the refiner on Train + Dev (2522 + 1112 =
  3634 tiles, `splits/roadseg_v1.csv`). Check it once on holdout (557 tiles) against the Train-only model.
  Cross-validation is not used to add data; it gives estimates, not training data.
