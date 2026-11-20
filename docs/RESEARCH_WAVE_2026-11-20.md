# Research wave 20 Nov 2026: audit and test plans

Seven research-only seats, each with an expert persona. They read the repo at `c4dcfa6` and the run
artifacts, and searched the literature. Nobody changed code or touched Rocio's or Tony's runs.

- **Full reports** (evidence, file:line, citations):
  `/projectnb/liu-scc/philipp/architect-setup-overlapping-claude-copilot-useage/.superpowers/findings/2026-11-20/research-wave/`
  (`audit-senior-ml-engineer`, `research-optimization-training`, `research-loss-road-domain`,
  `research-looped-models`, `research-h0-encoder-advisor`, `research-stats-evaluation`,
  `research-handin-readiness`).
- **Verification labels:**
  - **[verified]**: re-derived by the controller on 20 Nov from `eval_dev/report.json` / `run.json` / code.
  - **[seat]**: from one seat's report and not re-derived; check it before quoting it in the report.

Today is 20 Nov. Model done by 5 Dec; presentation 10 Dec (see item 2).

---

## 1. The ten things that matter most

1. **The final hand-in package does not exist yet, and its path still points at the midway model.**
   - `handin/midway/infer.py:121` builds `MIDWAY` with no RGB wrap [verified].
   - `scripts/build_midway_package.py:64` refuses any weights other than the midway sha [verified].
   - The package downloads DINOv2 unless `weights/encoder.safetensors` is bundled [verified,
     `infer.py:95-114`], and the handout says no downloads at staff run time.
   - KL-131 is closed only for `scripts/run_predict.py`.
   - Packaging does not need the final weights, so it can start now.
2. **Timeline (owner, 20 Nov).** The outline gates G3/G4 are team-internal and soft.
   - The presentation is on **10 Dec**; the report is possibly due the same day (unconfirmed). The handout
     window is 14–18 Dec, date TBC.
   - Basic tests finish by **end of November**.
   - The model is fully done by **5 Dec** at the latest. A final run after that is fine if needed.
   - After that: diagnostics and the offline reproduction, in parallel with the write-up.
3. **The professor's criterion (score rises with K) is our best evidence for the long progress loss (prog16).**
   - Final schedule, dev, A8−A4 [verified]:
     - prog16: +0.0015 / +0.0020 / +0.0016 (all three seeds go up from K4 to K8);
     - control (e60s33 s12/s13): −0.0066 / −0.0090.
   - The level gain (+0.15 score) is inside noise; the shape change is not.
   - Nobody has measured the candidate beyond K8 → task P-1.
4. **The final-schedule control mixes two kinds of measurement** [verified].
   - Seed 11 "52.634" is the epoch-33 in-training evaluation of the 60-epoch run (the dev argmax of
     that run). Seeds 12/13 are real stopped runs scored by `eval_dev` (52.326, 52.380).
   - Real runs only: control 52.353 (n=2), prog16 52.594 (n=3).
   - Fix: train `e60s33_s11` as a proper run (3.4 GPU-h).
5. **The basic training settings were never varied.**
   - lr 3e-4, wd 0.05, EMA 0.999, batch 8, warmup 500 and clip 1.0 are identical in 624 of 630 run
     configs [verified]; the other 6 are H0 heads.
   - The one schedule change ever made (30 → 60 epochs, stop 33) gave about +0.7, more than any loss change.
6. **The statistics are weaker than our rules assume** [seat: stats].
   - Seed sd is about 0.18 points per run.
   - D039 rule 1 lets a truly −0.25 arm pass 48 % of the time; it screens for disasters, it is not a
     non-inferiority test.
   - The smallest effect detectable at n=3 is about 0.8 points.
   - Detecting +0.15 needs about 20 seeds per arm; +0.3 needs about 7–8.
   - Pairing by seed buys almost nothing (seed correlation across arms ≈ 0–0.4).
   - Consequence: adopt changes by mechanism plus large or shape effects, not by +0.1–0.2 score deltas.
7. **The holdout is not clean** [seat: audit, stats; DECISIONS D030/D034/D042].
   - CV folds contain holdout tiles, and D042 trained H0 on 86 holdout tiles.
   - No tile is untouched by every component of the val_like recipe.
   - The "holdout comparison final vs midway" in TEAM_TODO/TASK_OVERVIEW is therefore not possible as
     written: report CV as "selection-time" plus the staff test score.
8. **H0 recall and the encoder fix different failures; test them as a stack** [seat: H0/encoder].
   - DINOv3-L Train-only misses 207 of 829 dev road tiles (DINOv2: 198).
   - val_like misses 47, but raises false road on rural no-road tiles from 22 to 96 of 225.
   - In one seed of the plain refiner, the loop then erases many of the small recovered detections.
   - DINOv3-L already runs at native 1024 px with the same 64×64 grid; no downsampling is needed
     (+3.5 % GPU-h).
9. **Tony's core dropout** [verified]:
   - p=0.3: +0.18 (per seed +0.49 / +0.18 / −0.13), inside noise;
   - p=0.5: −0.52 on every seed;
   - p=0.1: one seed only;
   - none fixes the K8 tail.
   - His code is not on origin (commits `0309cb21`, `b7afa768` unreachable) [seat: looped], so nobody
     can check that dropout is off at inference.
10. **Required diagnostics exist only for the old v1 refiner.** Reset-state, no-feedback, the one-step
    control and the untied control have never been run on the current recipe [seat: handin, R6–R8].

---

## 2. Audit: wrong, inefficient, overlooked

| # | Finding | Kind | Fix | Owner |
|---|---|---|---|---|
| A1 | Dev scored by about 464 checkpoints; absolute dev scores are optimistic (best-of-60 null lift ≈ +0.24) | risk | Report CV as selection-time; quote deltas, not absolutes | Philipp (report facts) |
| A2 | Final-schedule control mixes an in-run eval with stopped runs (item 4) | error | Train `e60s33_s11` as a stopped run | Philipp |
| A3 | lr/wd/EMA/batch/warmup/clip never varied (item 5) | overlooked | Section 3, P-3/P-4 | Philipp / Tony |
| A4 | wd 0.05 also decays LayerNorm, biases and global tokens (single param group, `train.py:863`, KL-044) | overlooked | `wd_exclude` key, P-3 | Philipp |
| A5 | Shipped weights are the EMA at 0.42× peak LR (60-epoch cosine cut at 33, no anneal) | overlooked | Cooldown test P-4 | Philipp |
| A6 | All-data final: 523 steps/epoch vs 315 (Train) / 420 (CV). EMA 0.999 then averages about 1.9 epochs instead of 3.2 | silent transfer error | Use `ema_decay 0.9994` for the all-data run; keep stop as epochs (33/60) | Philipp |
| A7 | Refiner trains in fp32, no TF32/bf16; eval re-runs the encoder 6× per screen (≈0.16 GPU-h) | inefficiency | TF32 microbenchmark first (spec in the optimisation report, P5) | Philipp, optional |
| A8 | Per-epoch validation is 32 % of the 60-epoch run's GPU time | inefficiency | Never set `val_every` in sweeps with a fixed stop | all |
| A9 | Colour enrichment costs +54 % GPU per run; its gain at 30 epochs was +0.09 (D032 "removable") | inefficiency / premise changed | Optional: RGB-only e60s33 × 3 (≈10 GPU-h) | spare capacity |
| A10 | `eval_long_k.py` keeps only pooled counts: no per-tile data, so no confidence interval on the K-curve; reports store no per-tile metrics | gap | Per-tile counts script (P-1) | Philipp |
| A11 | Core-dropout code unreachable from origin; prefix consistency unverified | rule risk | Tony pushes the branch and runs the prefix test (T-1) | Tony |
| A12 | `w5l_ls02` and `w5l_ceil6` are coded but were never trained (docs imply they were) | doc error | Drop or run them (P-6) | Philipp |
| A13 | Doc contradictions: "hand-in path ready", "holdout comparison", PROJECT_STATE 18 days stale, CONTRIBUTIONS stops at midway, 198 vs 202 empty-K0 count (198 re-derived by the H0 seat) | doc drift | One docs pass | Philipp |
| A14 | Decisions whose premise changed: D040 (stop chosen without prog16/val_like/DINOv3), D029 (post-processing on an old error profile), D026 (10-epoch screen cost 0.6 → 0.76–1.2 GPU-h; small effects do not transfer) | process | Rerun the D040 CV only if a peak-moving change is adopted (≈31 GPU-h) | Philipp |

No train/eval-mode bug was found (no BatchNorm, EMA used for eval, masks consistent, seed 523 refused)
[seat: audit].

---

## 3. Plans for Philipp

GPU-h come from measured `run.json` costs: final-schedule run ≈ 3.4–3.9 per seed; 30 epochs ≈ 2.5–3.2;
10 epochs ≈ 1.2.

**P-0 Hand-in package (now, no GPU)**
- Generalise `build_midway_package.py` into a final builder: any checkpoint sha, `RECIPE` plus RGB wrap
  in `infer.py`, encoder weights bundled, SHA256SUMS.
- Test: an offline run with network disabled, all K, bit-equal to `run_predict.py` on 10 tiles.

**P-1 K-curve evidence for the candidate (≈3 GPU-h)**
- `eval_long_k.py --ks 0..32` on `w5g_prog16` s11–13, the e60s33 control and `w5g_prog16_stay`.
- Add a new script that saves per-tile counts so each A_{K+1}−A_K gets a tile-bootstrap CI.
- Also report per-K mask-flip fraction and mean |p_K − p_{K−1}| (fixed-point residual).
- Pass: no step drop below −0.0005 up to K16, and A32−A16 ≥ −0.002.
- This decides whether P-2 is needed. Expected (from the 30-epoch shape): a peak around K8–12, then a
  slow decline.

**P-2 Progress m=32 (only if P-1 shows a decline before K16; ≈15–18 GPU-h)**
- Config only: `progress {m: 32, window: 4}`, alpha 0.5 and 0.7.
- 3 seeds at the final schedule against `w5g_prog16`.

**P-3 Weight decay with exclusion (≈7–21 GPU-h)**
- New key `wd_exclude` (norms, biases and tokens in a no-decay group; default off is bit-identical).
- Arms: wd 0.2 and wd 0.5, on the `w5g_prog16` base at the final schedule.
- Why: dev val_loss rises from epoch 10 while A peaks at epoch 33, which reads as overfitting, so
  regularisation is the lever. Optimizer swaps (Muon, SOAP, Lion, Schedule-Free) rank low for the same
  reason.
- First pass: 2 seeds of wd 0.2. Extend to 3 seeds only if the mean is ≥ C+0.15.

**P-4 LR, EMA and cooldown (≈7 GPU-h each)**
- Arms: lr 2e-4, lr 5e-4, EMA 0.9995; and a WSD-style linear cooldown to 0 over the last ≈5 epochs
  before 33.
- Cheap first look: fork 3 epochs of linear decay from an existing e60s33 `resume.pt` (≈0.3 GPU-h per
  seed; needs a resume-with-new-schedule path in `train.py`).
- Caveat: a peak-moving change reopens D040, which costs a ≈31 GPU-h CV rerun.

**P-5 Boundary-band loss for BIoU (CPU probes first)**
- Why: BIoU (weight 0.2) is the weakest term (K4 0.082).
  - The cldice_img arms raised BIoU to 0.10 and IoU slightly but lost clDice (net −0.3).
  - A band-IoU surrogate plus boundary-weighted BCE might get the BIoU gain without the clDice cost.
- First run the CPU probes J1 (BIoU ceiling against shifted GT) and J2 (hole counts of the cldice_img
  arms). Specs are in the loss report.
- Then a 10-epoch screen, 3 arms × 3 seeds (≈12 GPU-h).
- New keys `band_w` and `bce_edge_beta`, default off.

**P-6 Cheap config-only leftovers (≈8 GPU-h each, low priority)**
- Lovász weight 2.
- The never-run `w5l_ceil6`.
- Orientation dose: `orient_w 1.0`, or `dir_w 0.5`, which was never screened. The aux loss only sees
  the (1−alpha) half of the gradient, so its effective weight is 0.25.

**Fixes before the final run (free)**
- Grad-norm logging (pre-clip norm in the 50-step log).
- `ema_decay 0.9994` for the all-data run.
- Rerun `e60s33_s11`.

**Not worth it** [seat]
- Hole fixing for score: holes add clDice by dilution, so the net effect at K4 is +0.0013; it matters
  only for the K>4 curve.
- Cheaper SAM variants (ASAM full cost gave only +0.07).
- Jacobian / contraction regularisers.
- Presence heads.
- Persistent-homology losses.

---

## 4. Suggestions for Rocio (encoder, H0, KL-135) — ideas only, her call

**Update 20 Nov, later: DINOv3-L results at the final schedule** [verified; eval dirs
`$TEAM/runs/eval_w4_rgb_enrich_color_e60s33_v3l_s1{1,2,3}/report.json`; Train-only H0; DINOv2 numbers
from `v2s_w4_rgb_enrich_color_e60s33_s1{2,3}/eval_dev`]

| Metric | DINOv3-L s11 / s12 / s13 (mean) | DINOv2 s12 / s13 (mean) | Paired by seed |
|---|---|---|---|
| Score | 53.121 / 53.459 / 53.256 (53.279) | 52.326 / 52.380 (52.353) | s12 +1.13, s13 +0.88 |
| Loop gain G = A4−A1 | 0.0107 / 0.0153 / 0.0139 (0.0133) | 0.0146 / 0.0163 (0.0155) | slightly lower |
| A8−A4 | −0.0080 / −0.0064 / −0.0019 | −0.0066 / −0.0090 | still mostly falling |

- The +0.9 level gain is above the n=3 detectable effect (about 0.8) and holds on both paired seeds.
- The loop gain does not improve, and the K>4 decline remains: that is prog16's job.
- So the strongest candidate is now DINOv3-L + val_like H0 + prog16. That makes item (1) below, the
  v3l × val_like cell, the key run, and the staff question about the DINOv3 licence and bundling urgent.
- **Missing cell, request to Rocio (owner's choice, 20 Nov): DINOv3-L + prog16.**
  - Her v3l runs differ from our reference only in encoder and baseline file [verified run.json diff].
    So they use the normal progress loss `{m: 6}`, not prog16 `{m: 16, window: 4}`.
  - prog16 is what turns K8−K4 positive on DINOv2 (3/3 seeds).
  - Please run the v3l e60s33 config with `"progress": {"alpha": 0.5, "m": 16, "window": 4}`
    (= `W5K_PROG16` in `scripts/screen.py`), 3 seeds, about 11 GPU-h.
  - Ideally run it also inside the v3l × val_like cell, since that is the likely final model.

1. **Missing cell: DINOv3-L × val_like H0.**
   - The running v3l job (`..._e60s33_v3l_s11..13`) uses Train-only H0: its config has no
     `fold_heads`.
   - Train val_like heads (full + OOF fold heads) on the v3l cache, with `ROADSEG_ENCODER_MODULE=...side_v3l`
     and a new baseline tag (never overwrite `baseline_h0_v1`).
   - Stage-1 gate (minutes): K0 dev A, rural missed (kill if > 60), false-road count.
   - Then 3 seeds e60s33 (≈11.5 GPU-h).
2. **The matching DINOv2 control: D044 (val_like) at the final schedule, 3 seeds (≈10 GPU-h).**
   Without it the v3l comparison has no paired control, and it is the likely shipped recipe minus prog16.
3. **What the loop does to recovered tiles.**
   - Repeat the K0 → K4 erase table on the current recipe with `scripts/per_tile_delta.py`.
   - On plain v1, 94 of 395 recovered rural tiles are empty at K4; 68 of them started with < 2000 px.
   - If more than half die on the current recipe too, recall inside the loop (Philipp's lane) is the next
     lever, not H0.
4. **All-data H0 (KL-135).**
   - Learning curve with 0/22/43/86 extra Val tiles (4 heads × ≈20 min): is it on a plateau?
   - Report rural empties per CV region for the chosen encoder.
5. **DINOv3-L "adjustments".**
   - No input or channel downsampling: same grid, +3.5 % cost, and downsampling would hurt 12–14 px roads.
   - Keep the last layer; registers are already dropped.
   - The SAT-493M weights are only worth trying if (1) is positive. They need their own mean/std, and our
     tile GSD is unknown.
6. **Encoder decision rule.**
   - Switch only if 3/3 seeds beat the paired DINOv2 cell and loop gain is not lower: a switch has
     hand-in costs (bundled 1.2 GB weights, licence copy, "Built with DINOv3" line, new H0, port check).
   - Aim to decide by end of November. If staff do not allow DINOv3, default to DINOv2.

**Order:** step 1 runs (1) and (2) in parallel (≈22 GPU-h); step 2 is the winner + prog16 (≈12 GPU-h);
step 3 is the all-data H0 and final run. That is about 34 GPU-h in total, against about 80 for a full
factorial. The stats seat agrees: ordered gatekeeping (H0 → encoder → prog16), then 3 fresh seeds on
the chosen stack.

## 5. Suggestions for Tony (core dropout, stress, loop list)

1. **Push the core-dropout branch to origin and run the prefix test on a cdrop checkpoint.**
   - In eval mode, K=2 must be bit-equal to the first 2 steps of K=4, on two runs.
   - In train mode they must differ, which proves the switch is live.
   - Until then the results cannot be cited.
2. Finish the cdrop10 seeds s12/s13 to close the dose curve, or drop p=0.1 in the write-up.
3. Next arms, only with spare GPU:
   - cdrop30 on top of `w5g_prog16` at the final schedule (does +0.18 add to prog16?);
   - **step-skip**: stochastic depth over loop steps (replace a step by identity with p rising to
     0.2 for deep steps; training only);
   - dropout on the no-grad prefix only.
4. **The highest-value help for the hand-in.** These have no owner on the current recipe, and Tony's
   stress-test lane fits:
   - required diagnostics on the final recipe: staff `--ablation reset-state` and `no-mask-feedback`,
     the one-step control and per-stress-family scores by K;
   - the clean environment rebuild (D005/O4);
   - his own G2 pipeline check (still open).
5. Optional low-cost sweep (config only): lr 2e-4 / 5e-4 or EMA 0.9995 at the final schedule, if
   Philipp does not take P-4.

## 6. Statistics and decision rules (proposal; changing D039 needs the owner)

- Treat D039 rule 1 as a disaster screen only.
- To adopt a change, require a mechanism story plus one of:
  - a large level effect (≥ 0.5, 3/3 seeds), or
  - a shape effect on the K-curve that holds on 3/3 seeds (like prog16's A8−A4).
- Small level gains (< 0.3) are documented as "not worse", never as "improves".
- Final claims:
  - CV estimate labelled selection-time;
  - the K-curve with tile-bootstrap CIs to K32;
  - deltas against same-schedule controls;
  - no absolute dev score without the caveat that dev was reused about 464 times.
- Recipe selection: ordered gatekeeping (section 4), then 3 fresh seeds (s14–s16, never 523) of the
  chosen stack against its control (≈21 GPU-h). That is the one number worth buying.

## 7. Questions for staff (send now, one email; full wording in the hand-in report §4)

1. Final: do you run our inference script (as at midway) or your `predict.py` with our baseline? Is RGB
   via our adapter confirmed for that path?
2. Is K=0 our own y0? What are K=0/1/2/4 compared with?
3. DINOv3 (Meta licence, gated): allowed? May we bundle encoder weights, and what is the size limit?
4. Time and memory limits at staff run time; is a two-phase encode-then-refine run fine?
5. Are all test tiles 1024×1024?
6. Leaderboard: submission limits, public/private split, when the nominated checkpoint locks.
7. Deadlines, page limit, templates, presentation format.
8. Must the one-step and untied controls be retrained on the final architecture, or are v1 controls
   (disclosed) acceptable?
9. Contribution log and AI-disclosure format.
10. Confirm that training the final model on train+val (incl. our holdout) is fine and that the CV score
    may be our final estimate.

## 8. Already tried — do not repeat

- **Empty tiles:** negtopk, wipe, stay_k8, cldice_img; post-processing (label-free gain ≤ +0.012).
- **Loss variants:** lovasz03 / lovasz_last; skeleton recall; edge loss; connectivity.
- **Loop stabilisers:** damp, late fixed point, convex readout, z-noise, step count.
- **Regularisers and readout:** ASAM (+0.07 at 1.9× cost); RGB detail module (−1.24).
- **Data and features:** colour aug for the bluish shift (D043); DINOv2 last-4 layers (+0.004).
- **Schedules:** 30 vs 60 epochs and stop epochs (D040).

Details are in each seat's "already tried" section.

## 9. Rough GPU budget (if all high-priority items run)

| Item | GPU-h |
|---|---|
| P-1 long-K + CIs | 3 |
| e60s33_s11 control rerun | 3.4 |
| Rocio cells c + d | 22 |
| Winner + prog16 | 12 |
| 3 fresh confirmation seeds | 21 |
| P-3 / P-4 first passes | 14–28 |
| All-data final run + diagnostics | ≈8 |
| **Total** | **≈85–100** |
