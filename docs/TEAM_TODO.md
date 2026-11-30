# Team to-do (updated 26 Nov 2026)

> Status 29 Nov 2026: the recipe is frozen and the final model is trained and packaged (D061-D064); items below marked open that concern the final model, the offline package run and the stop epoch are done. Open: report, slides, leaderboard nomination, upload by the owner. Current state: PROJECT_STATE.md.

Tick a box and add your name when you finish something. Wave 4 is closed (plan
`docs/superpowers/plans/2026-11-02-wave4.md`, sections "Results" and "Wave close"); ideas with status per item:
`docs/IMPROVEMENT_IDEAS.md`; open limitations: `docs/KNOWN_LIMITATIONS.md`. Facts for the report:
`docs/REPORT_FACTS.md`; generated numbers: `docs/RESULTS_TABLES.md`. `TEAM=/projectnb/ec523kb/students/phitro/team_shared`.

## Where we are (9 Nov) -- SUPERSEDED, kept as history; current state: `PROJECT_STATE.md` (26 Nov)

- Current recipe (not final): DINOv2-B/14 features + looped refiner with the RGB readout (D031), colour/blur/noise
  changes on the pixels and feature-grid flips (D032), 30 epochs. Reference runs: `$TEAM/runs/v2s_w4_rgb_enrich_color_s1{1,2,3}`
  (dev 51.693 / 51.611 / 51.724). Cross-validation over all 4191 tiles: D033, `$TEAM/runs/cv5_table.json`.
- A 60-epoch cosine helps on held-out folds (+0.97 CV at epoch 45; +0.66 without fold 0, KL-128); the stop rule is
  open (KL-127, KL-129). No final all-data model yet (owner 2026-11-09).
- Encoder (9 Nov, superseded): no switch, DINOv2 stays (Rocio, D035). Since D046/D047 DINOv3-L/16 is the leading candidate; the staff-answer conditions (licence, D035 switch rule 2/3) are in `docs/STAFF_ANSWERS.md` (2026-11-20). Not shown better: pixel rotations/mirrors, extra copies per tile,
  window-4 attention, step counter, post-processing (plan Results).
- Wave-1 runs (main 3 seeds, controls A/B/2c/C, avgpool) and their folders: `docs/REPORT_FACTS.md` and
  `docs/RESULTS_TABLES.md`.

## 1. Next round (wave 5): research and task distribution

Before a final model, the team tests loop improvements, other architectures, encoder improvements, post-processing
and stress/adversarial robustness (owner 2026-11-09). Each track writes its findings into `docs/IMPROVEMENT_IDEAS.md`
and its runs into its own plan section.

- [ ] **Tzu-tong (Tony) (22 Nov, from Philipp): read `/projectnb/ec523kb/students/phitro/team_shared/messages/2026-11-22_philipp_to_tony.md`.**
  It updates the items below and ranks the hand-in tasks:
  - Part A, open items:
    1. Push the core-dropout code and run the prefix test on a cdrop checkpoint.
    2. Run cdrop10 seeds 12 and 13.
    3. Run the G2 check.
    4. Write the ranked loop-improvement list.
  - Part B, hand-in tasks:
    1. State-reset and mask-feedback ablations on the val_like e60s33 checkpoints (inference only).
    2. Stress scores per corruption family, K and domain.
    3. Failure gallery.
    4. One loop arm (cdrop30 on prog16, or step-skip) if a GPU is free.
    5. Optional: state noise working with the RGB readout.
    6. Clean environment rebuild (KL-027).
- [ ] **Tzu-tong (Tony): stress tests.** Score the current recipe checkpoints (`v2s_w4_rgb_enrich_color_s1{1,2,3}`,
  `refiner_ema.safetensors`) under the staff stress corruptions (shadow, occlusion, blur; `cli/make_stress.py`) and
  further perturbations (JPEG, gamma, noise, rotation, scale), per domain (urban/rural) and per K. Question: where
  does the loop break, and does K>1 help or hurt under corruption? Run through `scripts/run_eval.py`; one qsub per
  sweep (`docs/GETTING_STARTED.md` §6).
- [ ] **Tzu-tong (Tony): research on loop improvements.** Literature and best practice for looped/recurrent
  refiners: step-wise loss weighting and deep supervision, adaptive halting (ACT/PonderNet style), state
  normalisation, stochastic depth over steps, training K vs test K, feedback of the mask (our K-curve and
  step diagnostics: `docs/RESULTS_TABLES.md`). Output: a short ranked list of candidates with citations and an
  estimated cost per test, as a new theme in `docs/IMPROVEMENT_IDEAS.md`.
- [ ] **Tzu-tong:** G2 setup check from your own clone: `qsub scripts/qsub/g2_smoke.qsub`; pass = log ends with
  `G2_OK` (`docs/GETTING_STARTED.md` §6).
- [ ] **Rocio:** encoder improvements (own track; last result D035) and the first-guess head H0 (T7).
- [ ] **Rocio (23-24 Nov, from Philipp): read `team_shared/messages/2026-11-23_philipp_to_rocio.md`.**
  Final model decided: DINOv3-L + prog16, hole loss still open. Three things (A/B/C) plus two 24 Nov
  prerequisites (items 5/6):
  - A1. **Done (D052):** all-data DINOv3-L H0 plus baseline.
  - A2. **Done 2026-11-24:** `$TEAM/weights/dinov3_l16_1024/` now has everything (encoder + sha256 +
    source.json, all 15 CV heads, the all-data head + baseline, both val_like fold heads, the val_like
    bundled baseline). Also copied `dinov3_b16_1024/` (same personal-path problem, different side-arm).
    **Licence file: done (checked 26 Nov)** -- `LICENSE.md` is in the directory (rrquiroz, 25 Nov); no
    `LICENSE_TODO.txt` is left.
  - A3. **Done 2026-11-25 (D054), surprising result:** `w6_hole2` (hole loss alone) on DINOv3-L, 3
    seeds -- mean **53.842**, a wash vs D047 (-0.097, negative on 2/3 seeds), **contradicting the
    registered prediction and the DINOv2-derived intuition** that the hole loss (the larger DINOv2-alone
    lever, +0.402) would drive most of D053's gain. Since D053 (hole+lr5e4 combined) was +0.231 on 3/3
    seeds while hole-alone is a wash, **LR 5e-4 -- not the hole loss -- appears to be the lever actually
    doing the work on DINOv3-L**, the reverse ranking from DINOv2. Three-cell comparison: D047 (53.939)
    ~ D054 (53.842) < D053 (54.170). **Practical recommendation unchanged** (D053's full recipe is still
    the best measured cell) but the *reason* it works is now in question -- an LR-5e-4-alone cell would
    resolve it (not run, not part of the requested comparison). Full writeup `DECISIONS.md` D054.
    Flagged separately to Philipp: the PR #45 CV arms (`w8_cv_prog16[_hole2]`) don't include `lr: 5e-4`,
    so the CV as currently set up won't pick a stop epoch for D053's actual best cell. **Done (PR #47):** arm `w8_cv_prog16_lr5e4_hole2` (`scripts/screen.py`) carries lr 5e-4.
  - A3b. **Done 2026-11-25 (D057):** long K-sweep (K0-16) on D053's own checkpoints (no retrain, jobs
    8940008/011/014) -- same gentle-decay pattern D048 found for D047, no collapse through K12 or K16 on
    any seed (peak-to-K16 delta mean -0.0065 vs D047's -0.0058). Closes the "does the actual best recipe
    hold up past K8" gap. Full writeup `DECISIONS.md` D057.
  - A4. Disk cleanup: already done earlier (see the 21 Nov hand-off item 4 below).
  - B (val_like rural-road-removal diagnostic): not done, deprioritized behind A3 -- flagged to Philipp
    as deliberately deferred, not forgotten.
- [x] **Rocio (25-26 Nov, from Philipp's freeze-plan message): D056's `std` head in the full loop (D058).**
  Caught a real bug before training anything: `H0HeadStd`'s original design broke state-dict
  compatibility with `H0Head`, and every loader in the tree hardcoded `H0Head(...)` -- would have silently
  run the wrong forward pass with no error at all. Fixed (forward-only subclass + `head_class` metadata
  selection), then trained the genuine Train-only id64 trio and D053's recipe on top, 3 seeds. **Fails
  Philipp's own freeze-plan bar** (paired diff > 2 SE, 3/3 seeds): vs D053, paired +0.532/-0.045/-0.253,
  only 1/3 seeds improve, mean +0.078 (SE ~0.235). Recall/false-road breakdown reported as requested
  (60.9% recall, 32.9% false-road -- same order of magnitude as production, not worse). **D053 stays the
  recipe; the 5 CV heads/all-data head are NOT being retrained as `std`** -- reported back before that
  prep work started. Full writeup `DECISIONS.md` D058.
  - C: **Done (D055).** Control number corrected to 52.317 (was 52.447); the DINOv2 three-way control
    `w6b_vl_prog16_hole2` does exist (mean 53.766, confirms the stacking failure isn't DINOv3-L-specific);
    Welch-SE yardstick applied (neither D050-D049 nor D051-D047 is resolvable at this SE); G-vs-H0
    confound noted (corr(A0,G)=-0.79 over 8 arms, so "G lower on 3/3" isn't independent evidence against
    val_like); KL-148 logged as CPU-type-dependent per the team's own diagnosis, not re-verified here.
  - **24 Nov, also done:** item 5 (DINOv3-L dev/holdout stress1001 cache, 1112+557 tiles, new
    `scripts/qsub/build_cache_stress_extra_splits.qsub`); item 6 (`side_v3l.WEIGHTS_DIR` ->
    `$TEAM/weights/dinov3_l16_1024`, commit `3af9230`/`832e556` -- also fixed the same bug in
    `scripts/w3_arms.py`, the actual cause of the `test_w3_arms.py` PermissionErrors). Status reply sent:
    `team_shared/messages/2026-11-24_rocio_to_philipp.md`.
- [x] **Rocio (26 Nov): D059, the LR-5e-4-alone decomposition cell (report-only, requested by Philipp).**
  Mean score **54.010**, squarely inside the predicted range [53.85, 54.15]. Against D047: +0.071 (2/3
  seeds, not clean). Against D053: **-0.160** (1/3 seeds). **Completes the decomposition: D053 is a
  genuine synergy, not either lever alone** -- D054's hole-alone (-0.097) + this entry's LR-alone (+0.071)
  sum to -0.026, nowhere near D053's actual +0.231. Reverses my own working hypothesis after D054 ("LR is
  doing the work") -- neither lever is independently sufficient; they interact positively only together.
  No change to the practical recommendation (D053 + Tversky, now the frozen recipe). Full writeup
  `DECISIONS.md` D059.
- [x] **Rocio (26-27 Nov, from Philipp): the matched K=1 control (D060) on the frozen recipe (D053 +
  Tversky), for the report's "looping helps" claim.** Two clean results, 3/3 seeds each: (1) this
  control's own A(1) (0.5313) matches the frozen recipe's own A(1) under multi-step training (0.5299,
  +0.0014) -- multi-step training doesn't change single-step capability; (2) frozen A(4) (0.5483) minus
  this control's A(1) is **+0.0171**, positive and consistent -- looping adds real value beyond what
  single-step training alone achieves. **Bonus finding:** this control's quality *collapses* past K=1
  (A(8) down to 0.23-0.40, below the untouched baseline on one seed) -- ten to thirty times steeper than
  the shipped recipe's own gentle post-peak decay (D048/D057). The shipped model's K-stability is
  specifically earned by multi-step training (prog16's depth-16 exposure), not a free architectural
  property. Full writeup `DECISIONS.md` D060. Control B (cap 16) not started, per D006's own "A first"
  sequencing -- A's result doesn't obviously require it.
- [x] **Rocio (26 Nov): KL-155.** `train_h0_cv_v3l.qsub`/`train_h0_cv_all_v3l.qsub` still checked output
  under the old personal weights dir, stale since the 24 Nov `WEIGHTS_DIR` move. Fixed.
- [ ] **Rocio: open a PR for `feat/refiner-rrquiroz`** (Philipp's request, 26 Nov evening) -- he wants to
  review the `head_class` loader change (touches `train_refiner.py` and both encoder loaders) before it
  reaches `main`. Not done -- no `gh`/network access from this session; needs the user's own terminal.
- [ ] **Rocio (21 Nov, from Philipp): read `/projectnb/ec523kb/students/phitro/team_shared/messages/2026-11-21_philipp_to_rocio.md`.**
  It asks for four things:
  1. **Done 2026-11-23 (D051):** DINOv3-L + val_like H0 + prog16 at the final schedule, 3 seeds -- **does not
     beat prog16 alone.** Mean score 53.961 vs D047's 53.939 (paired +0.816/-0.494/-0.255, only 1/3 seeds
     improve, mean delta inside the 0.976 own-spread noise); loop gain G=A4-A1 **lower on every seed**
     (0.0080 mean vs D047's 0.0189). Second measurement on this track (D050, D051) where val_like H0 adds no
     value once a DINOv3-L-side recall fix is already present -- consistent, not a one-off. **Practical
     reading: the evidence favours DINOv3-L + prog16 without val_like H0 (D047, 53.939) over the three-way
     "likely final model."** Does not decide the recipe (your call); full writeup `DECISIONS.md` D051.
     **Correction (D055, 24 Nov):** the matching DINOv2 three-way control DOES exist
     (`v2s_w6b_vl_prog16_hole2_s1{1,2,3}`, mean 53.766 vs D049's 53.809) -- val_like+prog16 fails to stack
     on DINOv2 too, so this is not a DINOv3-L-specific effect. D051's "never run" framing was wrong.
  2. **Done 2026-11-24 (D053):** DINOv3-L + `w6_lr5e4_hole2` (LR 5e-4 + interior-hole loss, on the prog16
     base), 3 seeds. Mean score **54.170** -- beats D047 (prog16 alone, 53.939) on **3/3 seeds** (paired
     +0.094/+0.219/+0.381, mean +0.231), loop gain unchanged (0.0193 vs D047's 0.0189, not the
     val_like-style loop-gain hit). **New best clean (non-val_like) result on this track.** Full writeup
     `DECISIONS.md` D053. Not run: whether it stacks further on top of val_like H0 (lower priority, see
     item 1's own result above).
  3. **Done 2026-11-24:** copied `baseline_h0_v1.safetensors` + `h0_val_like_fold{0,1}.safetensors` to
     `team_shared/weights/dinov3_l16_1024/` (checksums verified against source, read permissions
     confirmed for the team).
  4. **Done 2026-11-24:** removed exactly the 89 paths in
     `team_shared/messages/2026-11-21_rocio_cleanup_list.txt` (all `rrquiroz`-owned, each verified
     present and correctly owned before deletion; heavy per-pixel `probabilities`/`stress_data`
     subdirs only -- every `run.json`/`report.json`/`eval_k*.json` summary file left untouched).
     Freed 116.3 GB; project quota usage now 2096.21/3000 GB (~70%), down from ~96% full.
  Part B of that file has the research ideas for the encoder and first-guess head.
- [x] **Rocio: the H0 first-guess head for DINOv3-L (D052, 2026-11-23).** KL-135's all-data H0 head
  (D045) existed only for DINOv2. Rebuilt the full `cv5_v1` CV scheme (15 heads + the all-data head,
  jobs 8900374/8901763) on DINOv3-L -- same design as D033/D045, no new code except one real fix
  (`scripts/train_h0.py:all_data_head`'s baseline bundling hardcoded DINOv2's own preprocess string via
  `dinov2.save_baseline`, same bug class D050 found; fixed before running). Both encoders now have a
  complete plain-scheme all-data artifact. **Still open:** final encoder/recipe decision (D047+D051
  favour DINOv3-L + prog16 without val_like H0); whether val_like needs its own all-data head built too
  if it ends up wanted after all (not built on either encoder yet). Full writeup `DECISIONS.md` D052,
  `docs/KNOWN_LIMITATIONS.md` KL-135, `docs/H0_ENCODER_TASKS.md` §4.
- [x] **Rocio:** `scripts/w3_arms.py` reads `/projectnb/ec523kb/students/rrquiroz/weights/dinov3_b16_1024/source.json`
  at import time; other accounts get PermissionError, so `tests/test_w3_arms.py` and `tests/test_train_h0_shard.py`
  stop the full suite for everyone else (job 8543481). **Already fixed** (commit 35e899c, before this
  checkbox was last updated): `ARMS` is a `_LazyArms` dict that only builds the `v3`/`v3l` entries on
  first `__getitem__` access, so plain import never touches the personal weights dir. Checkbox was stale;
  verified 2026-11-24 (git log + `tests/test_w3_arms.py` passing in the full gate).
- [ ] **Philipp:** review follow-ups from wave 4: KL-127 (which 1-SE rule), KL-128 (fold 0: refiner below its first
  guess on rural tiles, per-tile check), KL-129 (dev loss rise, per-tile loss split, ~20 min GPU), the schedule
  test (epochs 30, stop at 15/22 vs the 60-epoch run, ~3 GPU-h; anomaly findings F2), post-processing of the K4
  holes (about 111 enclosed holes per tile, KL-094).
- [x] **Rocio: merge `main` into `feat/refiner-rrquiroz`** (owner 2026-11-11). **Done:** `main` is an
  ancestor of the current branch tip (commit 1458967, "Merge origin/main: PR #33/#35/#36/#37/#38"; `git
  merge-base --is-ancestor origin/main HEAD` confirms). Checkbox was stale; verified 2026-11-24.
- [x] **Rocio: write the D037 short-screen results into D037 (2026-11-24).** Confirmed against all 18
  `v2s_w5s_*` `eval_dev/report.json` files directly (not just Philipp's own numbers, which match exactly):
  controls C = 50.640, sd 0.161 (n=9); deltagate 50.351 (-0.289 vs control, fails the -0.25 bar, also the
  wrong sign vs its own +0.10 prediction); randk8 50.760 (+0.120, passes, but the opposite sign from its
  own -0.30 prediction); cldice2 50.640 (0.000, passes, closest match to its own prediction of the three).
  Loop gain G=A4-A1: only cldice2 clears D039's bar (+0.0030 vs pooled control, above 2SE, 3/3 seeds
  sign-consistent) -- the one candidate proposed for a full-length run. deltagate fails both bars (G
  -0.0040 vs control, consistent with its aggregate-score failure); randk8 passes the removable bar but
  shows no loop-gain effect (+0.0001, inside control noise) -- not proposed despite clearing the first
  bar. Full table and per-prediction scoring: `DECISIONS.md` D037. Your `rs_w5diag` job 8566901 stopped
  with "rgb_readout needs features with 768 encoder + 768 RGB channels" (the diagnostic script does not
  feed RGB features; KL-114) -- unrelated to this write-up, still its own open item if not yet fixed.
- [x] Tony: evaluation of `v2s_w4_rgb_enrich_color_s13` from your account reproduces the reference score
  exactly (51.724, job 8566799). The eval path works for you.
- [ ] **Philipp (running, 11 Nov):** hole counts per K with and without hole filling on all dev tiles and fold-0
  strata (job 8575007); per-tile fold-0 K4-K0 (KL-128) and per-tile dev-loss split (KL-129) scripts; schedule
  test arms `w4_rgb_enrich_color_e30s15/_e30s22` (decides KL-127, owner 2026-11-11); window-4 re-test on the
  current recipe (`w4_rgb_enrich_color_window4`, 3 seeds); `RECIPE` stays k_final for now:
  the staff command cannot feed RGB features to the RGB recipe yet (KL-131); the hand-in path needs a decision.
- [x] **Philipp (11 Nov):** window-4 re-test on the current recipe: 51.712 / 51.548 / 52.272 vs 51.693 / 51.611 /
  51.724 (seeds 11/12/13); the +0.17 mean comes from seed 13 alone, so noise; not adopted. Fold-0 per-tile check
  (KL-128) and dev-loss split (KL-129: the dev loss rise is Lovasz overconfidence, not worse masks) are in the register.
- [x] **Philipp (12-13 Nov):** wave-5 screens. At 30 epochs vs the reference (51.676, 3 seeds): per-image clDice
  -0.30 and Lovasz-last -0.32 (loop gain up, score down), both together -0.25 (loop gain about 1.5x); stay-put with K up
  to 8 +0.13 (every seed better, not confirmed); hard-pixel penalty -0.03; ASAM +0.07 (1.9x training cost, no loop
  gain). RGB detail module -1.24 at 10 epochs (KL-138). Stop rule: epoch 33 of 60 (D040).
- [ ] **Philipp (16-17 Nov), professor's request "quality should rise with K":** K 0-16 curves with
  `scripts/eval_long_k.py` (report guard: A at K 0/1/2/4/8 must match eval_dev). Current recipe peaks at K3-4 (0.521)
  and falls to 0.494 at K16 while pinholes grow. Loop-shaping screen (10 epochs): the long progress loss (up to 16
  steps, gradients through the last 4) is best (+0.15, passes D039, K8-K4 drop cut 60%); late stability check,
  shrinking step size and convex readout do not help. At 30 epochs the long progress loss scores +0.18
  (51.854; seeds -0.16 / +0.32 / +0.37), loop gain +0.0032 over the reference, K8-K4 -0.0001 vs -0.0078.
  Final-schedule check (60 epochs, stop 33; jobs 8711057, 8711058): reference `w4_rgb_enrich_color_e60s33` 52.634 /
  52.326 / 52.380 (mean 52.447 (corrected in D055: 52.317), s11 = epoch-33 checkpoint of `v2s_w4_rgb_enrich_color_e60_s11`; K8-K4 -0.0074);
  long progress loss `w5g_prog16` 52.754 / 52.322 / 52.706 (mean 52.594, +0.15; K8-K4 +0.0017, rising);
  with stay-put `w5g_prog16_stay` 52.513 / 52.673 / 52.493 (+0.11; K8-K4 -0.0008). Sources:
  `.superpowers/findings/2026-11-16/looped-k-curve-investigator.md`.
- [ ] **Owner (23 Nov): recipe direction DINOv3-L + prog16 (hole loss open); waiting on Rocio's all-data DINOv3-L head.** (All-data head done, D052, 24 Nov; hole loss is in the D053 cell, see `PROJECT_STATE.md`.)
  New cell `v2s_w6b_vl_prog16` (DINOv2 + val_like H0 + prog16, jobs 8899331-33) is training.
- [ ] **Owner (18 Nov): final recipe not decided yet**, more tests may come first. Leading candidate: current recipe +
  long progress loss on the final schedule (above). **Superseded 26 Nov by D053 (DINOv3-L + prog16 + hole loss + lr 5e-4, 54.170).** Hand-in path ready (KL-131 closed, PR #30).
- [x] **Rocio (owner 18 Nov): DINOv3-L/16 on the current recipe.** Likely final encoder, but test more first, incl.
  downsampling or other adjustments (cost: 53 GB cache, on-the-fly encoding at L size in the current recipe). Compare
  with the DINOv2 final-schedule numbers above (52.447 reference, corrected in D055 to 52.317; 52.594 with the long progress loss). Decision after.
  **Done 2026-11-19 (D046, jobs 8772248-50 train / 8791830-32 eval):** DINOv3-L/16 on the actual final recipe
  (`w4_rgb_enrich_color_e60s33`), not just a plain control -- 3-seed mean score **53.279** (53.121/53.459/53.256)
  vs the DINOv2 reference **52.447** (corrected in D055: 52.317, so +0.961): **+0.832 as first computed, 3/3 seeds, own spread 0.339**. Found and fixed one real gap along
  the way: `roadseg/train.py:frozen_encode` wasn't honouring the T8 encoder redirect (never caught before --
  no prior v3l config set `enrich`). Does not clear D035's switch-rule conditions (2)/(3) (licence/multi-layer
  features still genuinely unasked -- see `docs/STAFF_ANSWERS.md`, "other teams use it" is not a staff answer)
  and does not decide the final recipe by itself. Not yet tested: `w5g_prog16` on DINOv3-L (vs 52.594), resolution/
  downsampling adjustments -- cheap follow-ups, out of scope for this pass by design. Full writeup: `DECISIONS.md` D046.
  **`w5g_prog16` on DINOv3-L/16 done (D047, 2026-11-20, jobs 8810863-65 train / 8820883-85 eval):** 3-seed mean
  score **53.939** (53.647/53.980/54.190) -- **best dev score on record for this project.** vs the DINOv2
  `w5g_prog16` reference (52.594): **+1.345**; vs D046's plain-recipe DINOv3-L base (53.279): **+0.660, 3/3
  seeds, own spread 0.543**. Notably, the long-progress-loss gain is **about 4.5x larger on DINOv3-L than on
  DINOv2** (+0.660 here vs +0.147 on DINOv2) -- exceeded the registered prediction (53.43, range [53.0, 53.9]),
  checked directly for a wiring bug given that (every seed's checkpoint/baseline/`v2_options`/`progress` config
  match exactly, no mismatch found). K-curve shows A(6)/A(8) flat-to-rising relative to A(4) (s13: 0.5489 ->
  0.5513), the opposite of every other recipe's falling K8-K4 pattern on record, including D046's own run on
  the same encoder -- the richer DINOv3-L features combined with 16-step progress supervision appear to let
  the loop keep improving past K4 rather than decay. Does not itself adopt `w5g_prog16` as the final recipe
  (owner decision) or clear D035's switch-rule conditions (2)/(3). Worth a longer K-sweep
  (`scripts/eval_long_k.py`) given the rising-not-falling K8 pattern before concluding where the ceiling sits.
  Full writeup: `DECISIONS.md` D047.
  **Long K-sweep done (D048, 2026-11-21, jobs 8833440-42):** ran K=0..16 on D047's seeds -- each seed actually
  peaks at a different K (3, 5, 7-8) then decays like every recipe on record (pinholes growing 3-4x peak to
  K16). The "rising K8" look was a sampling artifact of the 5-point curve, not unbounded improvement; prog16
  genuinely shifts the peak later/higher and slows the decay, a real but more modest property. Found and fixed
  a second encoder-redirect gap (`scripts/eval_long_k.py`). Full writeup: `DECISIONS.md` D048.
  **The paired val_like comparison requested by the research-wave audit (PR #33), done (D049/D050,
  2026-11-21):** D049 (DINOv2 + val_like, final schedule): 53.809, confirms the schedule gap D044 itself
  flagged. D050 (DINOv3-L + val_like, final schedule): 53.759 -- **fails the audit's own switch criterion**
  (only 1/3 seeds beat the paired D049 control; loop gain lower on 3/3 seeds). Found and fixed a third
  encoder-redirect gap along the way (`train_h0_val_like_fold.py`'s baseline bundling hardcoded DINOv2's
  PREPROCESS string -- caught via a loud, safe crash, not a wrong number). Full writeups: `DECISIONS.md`
  D049, D050.
  **val_like + prog16 together, done (D051, 2026-11-23):** see hand-off item 1 above -- does not beat prog16
  alone either. Full writeup: `DECISIONS.md` D051.
- [x] **Rocio (from Philipp, 12 Nov):** H0 and encoder track: your tasks, ranked, with commands, bars and what not to retry
  are in `docs/H0_ENCODER_TASKS.md` section 2 (H0: first J1, the per-origin empties of the 5 CV heads, then Val-like
  imagery and colour augmentation) and section 3 (encoder harness owner; Tony runs the encoder arms). Read the D038 lesson first. Why: the
  first guess misses all road on 202 dev road tiles and the refiner does not recover them (road IoU about 0.005 in every arm).
  **J1 done (2026-11-13, job 8606240):** reused the K0 masks already on disk from `cv5_w4_rgb_enrich_color_r{0..4}`
  (no new GPU inference -- K0 is head-only). Fold 0 reproduces the expected 2/39 dev / 4/21 holdout / 1/107 train
  rural-road-empty counts exactly. Pooled over all 5 folds, rural road-bearing empty-K0 share: dev 6.9% (30/436),
  holdout 5.0% (12/242), train 2.0% (18/880) -- confirms H1's premise (dev-rural empties drop from the Train-only
  head's 43.3%, KL-018, to single digits once the head sees other-region imagery) before any new training.
  Script `scripts/h0_recall_by_origin.py`, artifact `$TEAM/probes/rrquiroz_h0_recall/h0_cv5_empty_by_origin.json`.
  **H1 step B done through the H0 train (2026-11-13, jobs via `scripts/count_val_components_without_dev.py`
  and `scripts/train_h0_val_like.py`, job 8608232):** only 86 of 557 holdout tiles are dev-component-free
  (the other 1349 sit in the 76 mixed dev-holdout components, KL-118); trained H0 on Train + those 86.
  Recall on the 198 fully-missed dev road tiles: 78.3% now get some road (mean IoU 0.127, up from 0).
  False-road cost: 81 of 224 correctly-empty dev tiles (36%) now draw some false road. Real gain, real
  cost, from a +3.4% training-data change.
  **D038-lesson-clean refiner retrain done (D042, 2026-11-13, jobs 8615066-68 train / 8615523-25 eval):**
  mean A(4) 0.5184 vs standing DINOv2 main 0.4986 (**+0.0198, 3/3 seeds, own spread 0.0036**) -- bigger
  than the DINOv3-L encoder result (+0.0099), with plain `refiner_v1` (no RGB/enrichment). Score (~51.79)
  rivals `w4_rgb_enrich_color` (~51.68) with none of its additions.
  **Leave-one-region-out check done (2026-11-14, job 8619252):** held out CV5 fold 0 entirely from H0
  training; recall on that region's own dev tiles was 96.7% (vs 79.3% over all dev), false-road cost
  comparable -- the gain holds as strong or stronger with zero training exposure to the region, the
  opposite of what leakage predicts. **Resolved toward generalization, not leakage.** Full writeup:
  `DECISIONS.md` D042.
  **H2 colour-jitter H0 done (D043, 2026-11-14, job 8687469):** Train-only colour-shifted copy (not real
  Val tiles), so the D036 bar applies -- dev_A_mean 0.4666, does **not** clear 0.4778. Recall 22.6% / 
  false-road cost 15.2% (vs H1's 78.3% / 36%): a real but much smaller effect, confirming colour alone
  explains only a minor part of H1's gain. Not pursuing further. Full writeup: `DECISIONS.md` D043.
  **Combined with the team's best recipe (D044, 2026-11-18, jobs 8732819-21 train / 8749452-54 eval):**
  retrained `w4_rgb_enrich_color` (30-epoch base, not yet the final schedule) with D042's val_like H0
  heads instead of production -- mean score **53.191** (53.102/53.173/53.299) vs the recipe alone
  (51.676) and D042 alone (~51.79): **+1.515 / +1.40, 3/3 seeds**, exceeding the registered prediction.
  The H0-level fix and the recipe's architecture/enrichment gain compound rather than trade off --
  **best dev score on this track at the time.** Full writeup: `DECISIONS.md` D044.
- [x] **Rocio (owner decision 13 Nov): all-data first-guess head for the final model (KL-135).** The shipped H0 is
  Train-only (`baseline_h0_v1`) and no script trains one on all labelled tiles. Build an all-data H0 (same head), check it
  against the Train-only head on held-out folds, and ship the refiner with the head it is tested with (D038 lesson).
  Needed before the final all-data run (D040). Details: `docs/H0_ENCODER_TASKS.md` section 4.
  **Done 2026-11-18 (D045, job 8756239):** the refiner-training side needed nothing new (`cv_round: "final"`
  already consumes the 15 existing CV heads correctly, D033) -- the one missing piece was the all-data head
  itself (tag `cv5_v1_all`, seed 35, bundled `baseline_h0_cv5_v1_all.safetensors`). Descriptive-only numbers
  (not held-out, this head's own training set includes dev): dev_A 0.7013, recall on the 198 missed tiles
  89.4%, false-road cost 62/224. **Still open:** the actual final-model training run itself, gated on the
  team's recipe/schedule decision (D046, long progress loss). Full writeup: `DECISIONS.md` D045.
- [ ] **Tzu-tong (Tony): encoder experiments** with Rocio's A/B harness (D035): resolution 1344 / 1792 px pooled to
  64 x 64, mid-layer features, DINOv2-L with registers, DINOv3-L. Tasks, rules, licence notes, run pattern and bars:
  `docs/H0_ENCODER_TASKS.md` section 3. Needs first: the `w3_arms.py` import fix (Rocio item above).
- [ ] **Team:** other architectures: pick candidates in the research round, one owner each.
- **Rule for loop experiments (D039, owner 2026-11-11):** an experiment meant to improve the loop must be "not
  worse" on the total score AND beat the controls on the per-seed loop gain A4-A1. Say in the arm comment that
  it is a loop arm before it runs.
- [ ] Owner: DINOv3 licence and Hugging Face token only if Rocio's track needs DINOv3 again.

## 2. Report (team)

- [ ] Fill the Result sections of E0b/E3 (Rocio) and E1/E2 (Philipp) from the generated tables.
- [ ] Update the experiment headers (E1/E2 still say "draft for team review"; E0/E3 dates vs first commit
  2138b35; E3 revised in 569d0da), see KL-077.
- [ ] Say whether Outline H1 (global tokens ablation) was replaced by E1.
- [ ] Contribution log (who did what), required in the final report.
- [ ] Spatial-block bootstrap on the surviving contrasts (KL-004; Rocio's cluster bootstrap, PR #23).
- [ ] Clean env rebuild and re-freeze (`DECISIONS.md` D005; owner and date open, `PROJECT_STATE.md` O4).

## 6. Final package (model 5 Dec, presentation and report 10 Dec), carried from the archived hypotheses plan

- [ ] Fresh offline run of the exact staff command with the same weights at all K.
- [ ] Run manifest linking every reported number to seed, checkpoint and job; parameter table; method diagram.
- [ ] Report and slides in the course templates (team), with limitations, contributions and AI/code-use disclosure.
- [ ] Leaderboard submissions (policy from staff); nominate one checkpoint.
- [ ] Final model: recipe and stop rule from wave 5, trained on all labelled data (arm pattern
  `w4_rgb_enrich_color_e60s33`, `scripts/qsub/train_refiner.qsub`), one holdout comparison vs the midway model (D003/D034).
- [x] Rocio decides on `refiner_v1_capb_s11/eval_dev_dirty_8259077` (15 GB). **Decided and done
  2026-11-24:** deleted as part of the team-wide disk cleanup (Philipp's hand-off item 4,
  `team_shared/messages/2026-11-21_rocio_cleanup_list.txt` line 32) -- this dirty-checkpoint eval was
  superseded by the clean `refiner_v1_capb_s11/eval_dev` run, nothing still reads it.
- [ ] Remove finished worktrees under `/projectnb/ec523kb/students/phitro/worktrees/`.

## Backlog after the hand-in (wave-15 review, 29 Nov; optional)

- [ ] Add a test that `--encoder-weights` beats a bundled `encoder.safetensors` in `handin/final/encoder.py` (critic F3). Both sources are hash-checked and give identical output; do it at the next edit of `encoder.py`.
- [ ] Optional: stress regions at K 0/4/8 (inference only, about 1 h on one L40S) to see whether the occlusion fill converges (anomaly F5b). Only if the report wants a K8 claim.
- [ ] Optional: hand-tag the road-free dev tiles where the K4 prediction has road, as unlabelled road vs false positive (about 15 min, by a person; anomaly F6). Only if the report wants to say the loop completes roads the labels missed.
