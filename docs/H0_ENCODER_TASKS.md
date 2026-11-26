# First guess H0 and encoder: tasks for Rocio and Tony (12 Nov 2026)

Owner call (2026-11-12): H0 and the encoder are the two biggest open levers. Philipp does not build them.
**Rocio** takes H0 and the encoder track (as before). **Tony** (Tzu-tong) takes the encoder experiments in
section 3, using Rocio's encoder A/B harness. This file gives you what to try, why, how, how to judge, and what
not to retry.

Sources (research reports, not committed; all numbers below carry their source):
`H0R` = `.superpowers/findings/2026-11-12/h0-recall-investigator.md`,
`ENC` = `.superpowers/findings/2026-11-12/encoder-options-investigator.md`,
`RDO` = `.superpowers/findings/2026-11-12/readout-options-investigator.md`
(all in the config repo `/projectnb/liu-scc/philipp/architect-setup-overlapping-claude-copilot-useage/`).
Anything marked **UNVERIFIED** is an estimate or from memory in the report. `TEAM=/projectnb/ec523kb/students/phitro/team_shared`.

## 0. Words used here

| Word | Meaning |
|---|---|
| H0 | The small first-guess head on top of the frozen encoder. It makes the first mask y0 (K=0). About 1.0M parameters. |
| Token | One 16 px x 16 px cell of the tile. The encoder gives one feature vector per token (64 x 64 tokens per 1024 px tile). |
| Empty first guess | H0 draws no road at all on the tile (no pixel with p >= 0.5). |
| Missed tile | A tile with road in the ground truth and an empty first guess. |
| A | Staff quality score: 0.5 IoU + 0.3 clDice + 0.2 Boundary IoU (0 to 1). "Score" = 100 x A. |
| Dev / holdout / train origin | Which official split a tile comes from. CV mixes them across folds. |
| OOF | Out of fold: the first guess for a tile comes from a head that never trained on that tile's fold. |

## 1. Why these two levers (the evidence in 5 lines)

1. On dev, H0 draws no road on 198 of 829 road-bearing tiles (189 of 436 rural, 43.3%), against 1.9% on Train rural
   (KL-018; 198 re-derived by H0R F1 from `$TEAM/runs/refiner_v1_s11/eval_dev/pred_k0/probabilities`).
2. The refiner does not recover them: on 202 dev road tiles with an empty first guess its road IoU at K4 is about
   0.005 in every wave-5 arm (job 8596176, `$TEAM/probes/w5_philipp/w5e_guards.json`, cell b; KL-133). The loop does not
   create road from nothing, so this loss is H0 recall. (202 is the w5e count, 198 is the KL-018 count: the two K0
   masks are not identical, cause not traced, H0R brief errors.)
3. Cause: mostly a **coverage shift**. Dev-rural road tiles have a bluish colour cluster that Train rural never has:
   mean (blue - red) per tile is 0.011 on Train rural road tiles and 0.044 on dev (0% of Train tiles above 0.04, 49.5%
   of dev above 0.04); the miss rate is 68.1% above 0.04 and 19.1% below (H0R F4, mean-RGB proxy).
4. Direct test, already on disk: on CV fold 0, with H0 trained on the other four folds (these include Val tiles),
   rural road tiles with an empty first guess are dev-origin 2 of 39 (5.1%), holdout-origin 4 of 21 (19%), train-origin
   1 of 107 (0.9%) (re-run of `probes/h0-recall/cv0_miss_by_origin.py` in the findings folder on
   `$TEAM/probes/w5_philipp/per_tile_delta_e30.json`; H0R F5). One fold, small n.
5. The encoder is the other lever because the dev score is limited by detection of faint rural roads, not by the
   token grid: Train A4 is 0.66 to 0.72 against dev 0.51 (REPORT_FACTS P1, via ENC). Caution: the 0.81 "ceiling"
   (`$TEAM/probes/ceil_token_full.txt`, n 1112) is the limit of a **one-value-per-token** mask, so it caps y0 / H0 only,
   not the refiner (the refiner writes 256 values per token; linear-decode ceiling A 0.9987, job 8140548; ENC, RDO F1).

Honest limits: the encoder may not be the bottleneck at all (ENC closing). Every effect measured for an encoder
change on our data is small (D035: +0.0041 and -0.0079 against a noise bar of 0.0120).

## 2. H0 tasks for Rocio (ranked)

Rules for all H0 work (from the handout and staff answers):

| Rule | Source |
|---|---|
| Own encoder and own H0 are allowed; H0 parameters are reported, not judged. | TA 2026-11-01, `docs/STAFF_ANSWERS.md` |
| The mask threshold is always 0.5; no per-domain threshold, no TTA. Inside H0 any calibration is free, because the refiner gets H0 **logits**. | `handout/project_a.tex` L219, L387; H0R Q1 |
| No independent trainable CNN segmentation bypass. Do not give H0 a full-resolution RGB conv decoder without asking staff first. RGB into H0 would also inherit the colour shift (H0R inference). | `handout/project_a.tex` L171 |
| Caps (proposed): 5M core, 10M total trainable. H0 is 1.03M. | STAFF_ANSWERS |
| Experiment heads never overwrite `ae.BASELINE_FILE` or `ae.h0_file("fold0"/"fold1"/"mix")`: other jobs read them. Never call `ae.save_baseline` in an experiment (it writes the shared file). | D036 |

Common evaluation for every H0 task (from H0R Q3/Q4):

| Metric | What | Bar |
|---|---|---|
| (a) Recall on missed tiles | Share of the 202 (or 198) road-bearing, empty-K0 dev tiles that become non-empty, plus their road IoU at K0 | Report; no bar yet |
| (b) K0 dev A, overall and rural, seeds 11 / 12 / 13 | D036 baseline mean 0.4666, own spread 0.0112, bar 0.4778 (job 8537404; `$TEAM/runs/analysis_2026-11-09_rrquiroz_w2_h0/`) | Mean must beat 0.4778 on 3 seeds. **Valid only for a train-only head.** A head that trained on Val tiles has no held-out dev: use (e) instead. |
| (c) False-road cost | Number of the 224 correctly-empty dev tiles (no GT road) that become non-empty (KL-098 count) | Report |
| (d) Downstream | Refiner retrained on the new head, see "D038 lesson" | D039 rule |
| (e) CV per origin | Share of rural road tiles with an empty K0 per origin (dev / holdout / train), all 5 CV folds | Compare with 5.1 / 19 / 0.9% (fold 0) |

**D038 lesson (read first).** D038 gave -0.42 (mean 50.851 vs pool C = 51.272, worse). Do not read it as "a better H0
hurts the refiner". Its evaluation K0 stayed the OLD production head (K0 0.4646 on all 3 seeds) while its training
first guess came from the new clDice-mix fold heads (OOF A 0.5738 / 0.5846): the refiner trained on a much better y0
than it was ever given at test (H0R "What NOT to retry"; D038 text on `origin/feat/refiner-rrquiroz`). The clean test:
**retrain the refiner on the new head's out-of-fold first guesses and evaluate with the same new head as the
test-time first guess**. Optional control: new head OOF at train, old head at test; it should reproduce about -0.4.
Mechanics: config key `fold_heads` is the head-file tag prefix (`roadseg/train.py` line 51; `ae.h0_file(prefix + k)`),
as in D038's `scripts/make_w3_gridd4_mixh0_config.py` (Rocio's branch); evaluate with `BASELINE=<baseline file>` in
`scripts/qsub/run_eval.qsub`. Build the baseline file with `dinov2.save_baseline(path, encoder, head, meta)` (as
`ae.save_baseline` does) to a **new path**.

### H1. Put Val-like imagery into H0 training (rank 1)

- **What.** Train H0 on tiles that include Val-origin imagery, region-disjoint from what you score.
- **Why.** Items 3 and 4 of section 1. Expected (H0R R1): dev-rural empties from 43% to single digits. Medium-high
  confidence that coverage is the main lever; the Train-like colour tercile still misses 20.5%, so colour is not the
  whole story (cause UNVERIFIED).
- **How, step A (evidence, no new training).** Job J1 (H0R): load each CV5 fold's head, run K0 on its fold, write per
  tile `{id, origin split, domain, gt_road_px, max p on road, mask empty}`.
  - Heads exist: `$TEAM/weights/dinov2_b14_896/h0_cv5_v1_x{0,1,2,3,4}.safetensors` (trained without fold k; run record
    `$TEAM/runs/h0_cv5_v1_dinov2_b14_896/run.json`, `metrics.heads.<tag>.oof`). Fold-k tiles are in
    `splits/manifests/cv5_v1_fold{0..4}.json`.
  - Existing code: `scripts/oof_first_guess.py --manifest M --out DIR --scheme cv5_v1` materialises a `pred_k0/masks`
    tree (scheme choices include `cv5_v1`); `scripts/per_tile_delta.py` already writes `first_guess_empty` and `gt_road_px`
    per tile (needs an eval dir with K0 and K4 masks). A small new script is the cleanest path. Origin per tile: column
    `split` of `splits/roadseg_v1.csv`. A model for the script: `probes/h0-recall/cv0_miss_by_origin.py` in the findings folder.
  - Job spec: 1 GPU (L40S), about 15 min (H0R estimate, UNVERIFIED); artifact `$TEAM/probes/<yours>/h0_cv5_empty_by_origin.json`.
    Check: per-origin counts add up to the road-bearing rural tile count of all 5 folds; fold 0 must reproduce 2/39,
    4/21, 1/107.
- **How, step B (a dev-comparable arm).** Train H0 on Train plus those Val tiles whose abutment components contain
  no dev tile. Components: `splits/abutment_v1.json`. KL-118: 76 components (1349 tiles) mix dev and holdout, so never
  split them across the train / score line. How many Val components contain no dev tile is **not measured**: count
  them first. Fit recipe: `roadseg/train_h0.py:fit` (`rows=` picks training tiles without a feature copy); head
  file for experiments only.
- **How, step C (ship-time).** See section 4: the final model needs an all-data head.
- **How to judge.** (e) first, then (a), (c). For step B, (a) and (c) on dev, and retrain the refiner (D038 lesson).
  Because dev is no longer held out for step B, the D036 bar (b) does not apply; say so in the write-up.
- **Cost.** Minutes of GPU per head on cached features (H0R); no new code except split selection. A refiner
  retrain is about 2.5 GPU-h per 30-epoch seed on the current recipe (HANDBOOK 5.5, `run.json` of `v2s_w4_rgb_enrich_color_s1{1,2,3}`).
- **Do not retry / risks.** The dev scoreboard changes meaning (no longer train-only). Fold neighbours may share
  acquisition with scored tiles, so the gain may be same-source leakage, not generalisation to a new region (H0R
  closing objection). One fold, n = 39 dev-origin tiles.

### H2. Colour augmentation of the H0 training images, re-encoded (rank 2)

- **What.** Random colour jitter spanning the Val range (blue - red up to +0.17 on tile means), or Reinhard colour
  transfer of Train tiles to Val statistics; 1 to 2 copies per Train tile; re-encode; train H0 on originals + copies.
- **Why.** The only arm that tests the shift cause **without touching Val labels** (H0R R3). The refiner's colour
  augmentation already helps rural and stress (HANDBOOK 10.2, D032). Never use test-set colour statistics at inference.
- **How.** Pixel augmentations: `roadseg/enrich.py` (existing colour enrichment; read it first). Cache builder:
  `scripts/build_cache.py --variant <name>` via `qsub -v VARIANT=<name> scripts/qsub/build_cache.qsub` (existing
  variants are `aug_hflip` etc.; a new colour variant is new code; keep it a separate cache key, never overwrite the
  clean cache). Then fit H0 with `roadseg/train_h0.py:fit` on original + copy features.
- **How to judge.** Train-only head, so the D036 bar applies: K0 dev A mean over seeds 11/12/13 > 0.4778, plus (a), (c).
  Report rural separately.
- **Cost.** One copy of the 2522 Train tiles is about 15.6 GB (26 GB / 4191 x 2522, derived from the HANDBOOK's
  "last-layer cache about 26 GB"; H0R), plus a few GPU-hours (H0R estimate, UNVERIFIED). Disk: `/projectnb` has
  about 269 GB free (ENC, `df` on 12 Nov); `$TEAM/features` is 102 GB. Delete the copy when done.
- **Risk.** Wave 4 "extra copies per tile" gave no gain for the refiner (different thing, but a warning).

### H3. clDice-mix H0: measure what it does on the missed tiles (rank 3)

- **What.** Keep `loss="mix"` as the loss under H1 and H2, but first find out what it does on the 202 tiles.
- **Why.** D036: mix is the only variant that clears its bar: K0 dev A 0.4800 vs base 0.4666 (+0.0133), 3/3 seeds
  paired positive, spread 0.0005 (jobs 8537404, 8538518-21). But the w2 JSONs hold aggregates only (rural K0 A base
  0.3538, mix 0.3742, seed 11); empty-tile recall for mix is **not on disk** (H0R R6).
- **How.** Job J2: load the saved `mix` head (`ae.h0_file("mix")` =
  `$TEAM/weights/dinov2_b14_896/h0_mix.safetensors`; exists) and write the same per-tile output as J1 on the 1112 dev
  tiles. Then the D038 clean test (matched test-time head).
- **How to judge.** (a), (c), then (d). Cost: minutes (J2), 2.5 GPU-h per refiner seed.
- **Do not retry.** The D038 design (new head at train, old head at test).

### H4. Per-tile feature standardisation inside H0 (rank 4)

- **What.** InstanceNorm / GroupNorm(1) on the 768-channel token grid before the first conv, or subtract the tile
  mean token. File: `roadseg/encoders/dinov2.py` `H0Head` (lines 29 to 42).
- **Why.** Removes a tile-level style offset, the usual fix for appearance shift (IBN-Net, ECCV 2018; cited from memory
  in H0R, not fetched). DINOv2 tokens already have a per-token LayerNorm, so the gain is **UNVERIFIED**.
- **How.** About 10 lines in `H0Head` plus a variant entry in `scripts/train_h0_w2.py` (Rocio's branch;
  `VARIANTS`, `fit_kwargs`) and `qsub -v VARIANT=<name> scripts/qsub/w2_h0.qsub` (3 seeds, `h_rt` 4 h, 8 cores x 8G, L40S).
  It writes `$TEAM/runs/analysis_<date>_<you>_w2_h0/w2_<variant>_s<seed>.json`. Add the per-tile empties dump (missing today).
- **How to judge.** Train-only head: bar 0.4778 (K0 dev A), plus (a), (c).
- **Cost.** 3 seeds x about 20 min on cached features (H0R estimate, UNVERIFIED). Risk: loses the tile-level road
  prior, more false road on the 224 correctly-empty tiles.
- **Implemented and measured 2026-11-25 (Rocio, D056):** `H0HeadStd` (`roadseg/encoders/dinov2.py`),
  InstanceNorm2d (affine=False) ahead of `H0Head`'s own first conv; `"std"` variant wired into
  `scripts/train_h0_w2.py` (`VARIANTS`, `fit_kwargs`). Also fixed a pre-existing encoder-redirect gap in
  that script (it imported `roadseg.active_encoder` directly, bypassing T8's `ROADSEG_ENCODER_MODULE`) --
  same bug class as D046/D048/D050/D052, caught before running this on DINOv3-L specifically.
  **Result (DINOv3-L, 3 seeds, jobs 8937806/8937807): a real win, no longer UNVERIFIED.** `std` beats
  `base` by +0.0099 mean K0 dev A (+0.0096/+0.0114/+0.0087), positive on 3/3 seeds, each seed's delta
  clearing `base`'s own 0.0019 spread by 4x+. **Not yet validated as a production change** -- this is K0
  only (no refiner training), and the task's own flagged risk (more false road on correctly-empty tiles)
  was not measured. Before shipping: the recall/false-road breakdown, and a full refiner-training run to
  confirm the K0 gain survives into K4/K8. Full writeup `DECISIONS.md` D056. Not yet run on DINOv2 (H4's
  original scope) -- DINOv3-L tested first as the team's current leading encoder.
- **Full-loop validation 2026-11-25/26 (Rocio, D058): fails, closed.** Trained the genuine Train-only id64
  trio (`full`/`fold0`/`fold1`) with `H0HeadStd`, bundled as `baseline_h0_std.safetensors`
  (`scripts/train_h0_std.py`), then D053's recipe on top (`fold_heads: std_fold`, 3 seeds). Caught a real
  bug first: `H0HeadStd`'s original design broke state-dict compatibility with `H0Head`, and every loader
  in the tree hardcoded `H0Head(...)` construction -- would have silently run the wrong forward pass with
  no error. Fixed (forward-only subclass, `head_class` metadata selection) before training anything.
  Recall/false-road breakdown: 60.9% recall on the 207 missed tiles (mean IoU 0.029), 76/231 (32.9%)
  false-road on correctly-empty tiles -- same order of magnitude as the production head's own numbers, not
  worse by a qualitative margin. **But the full-loop score fails Philipp's own freeze-plan bar** (paired
  diff > 2 SE, 3/3 seeds): vs D053, paired +0.532/-0.045/-0.253, only 1/3 seeds improve, mean +0.078 (SE
  ~0.235) -- nowhere near significant. **D053 (Train-only H0, no further normalisation) stays the recipe
  for the 5-fold CV; the CV heads are not being retrained as `std`.** Full writeup `DECISIONS.md` D058.

### H5. Recall-weighted loss, only inside a combined arm (rank 5)

- **What.** BCE `pos_weight` 3 to 5, or focal / Tversky (alpha < beta), on top of `mix`.
- **Why / against.** Most missed rural tiles are confidently "no road", not near the threshold: max p over GT road
  pixels, quantiles 10/25/50/75/90 = 0.001 / 0.003 / 0.015 / 0.072 / 0.253 (H0R F2). A bias fix cannot recover most.
  Oversampling by road-area band gave -0.0007 (D036).
- **How to judge.** Always report (c). Test only combined with H1 or H2, not alone. Cost: minutes.

### H6. Multi-layer features for H0 only (rank 6, expensive)

Same idea as Tony's E2 (section 3). Last-4 concat gave +0.0041 (D035, below the bar). It needs a new cache of about 4 x
26 GB (H0R), the biggest cost on this list. Do it only after Tony's mid-layer result.

### What NOT to retry for H0 (all measured; D036 jobs 8537404, 8538518-21, `$TEAM/runs/analysis_2026-11-09_rrquiroz_w2_h0/`)

| Idea | Result | Source |
|---|---|---|
| Bigger head (3 conv, 256 ch) | +0.0019, fails | D036 |
| d4 grid flips on cached features | +0.0037, 3/3 paired positive but under the 0.0112 bar; at most a small add-on | D036 |
| Oversample by road-area band | -0.0007, fails | D036 |
| Hard-example replay and "noise that erases road squares" for the refiner | refiner IoU about 0.005 on these tiles in every arm | `w5e_guards.json`, KL-133 |
| Moving the threshold | pooled road IoU 0.028 even at p >= 0.02; 95.15% of GT road pixels on missed tiles at p < 0.01 | KL-018 |
| "Sub-token width" or "tile border" as the cause | ruled out | KL-018 |
| DINOv3-B/16 at 1024 | -0.0079, 3/3 seeds | D035 |
| Full-resolution RGB decoder in H0 | breaks the no-bypass rule unless staff agree | handout L171 |

## 3. Encoder tasks for Tony

**Method: Rocio's encoder A/B harness (D035).** Files: `scripts/w3_arms.py` (arm registry `ARMS`; class `Arm(name,
vit_name, img_size, weights, mode, n_layers)`), `scripts/train_h0_shard.py` (`--arm --seed --out`, 5 epochs, shard),
`scripts/build_w3_shard.py`, `splits/shard_w3_v1.json` (697 Train + 300 dev tiles), `roadseg/encoders/common.py`
(`build`, `encode_any`, `encode_multilayer`), `scripts/qsub/w3_arm.qsub`. The harness encodes the shard in memory with
the arm's own encoder, trains a fresh 5-epoch H0, and scores K0 on the 300 dev tiles. It does **not** touch
`roadseg/active_encoder.py` (other jobs' caches key off it).

Run pattern (copy the qsub and change `OUT` first: the file hard-codes
`$TEAM/runs/analysis_2026-11-07_rrquiroz_w3`, and it **skips existing results**):

```bash
cd /projectnb/ec523kb/students/$USER/ec523-looped-road-seg      # your own clone, not Philipp's
cp scripts/qsub/w3_arm.qsub scripts/qsub/w3_arm_tony.qsub        # edit OUT=$TEAM/runs/analysis_<date>_tony_enc
qsub -v ARM=<arm> scripts/qsub/w3_arm_tony.qsub                   # L40S x1, 8 cores x 8G, h_rt 8 h, seeds 11 12 13
```

Rules, licences, and traps:

| Item | Fact | Source |
|---|---|---|
| Encoders from anywhere are allowed; the staff baseline encoder is optional | professor 2026-10-16, D002 | STAFF_ANSWERS |
| We hand in the encoder or a download script; it must run on a 48 GB GPU | TA 2026-11-01 | STAFF_ANSWERS |
| No ensembles, no TTA, one core call per step. "Any approved internal tiling must be deterministic, declared, counted in compute." A fixed higher-resolution encode inside the encoder is not TTA, but **declare it** | handout L381, L384; ENC | CLAUDE.md |
| Never asked staff yet: multi-layer features, LoRA / fine-tuning, DINOv3 licence | STAFF_ANSWERS "Not asked yet" | KL-125 |
| DINOv3: gated on Hugging Face (login + accept). Licence "DINOv3 License": redistribution allowed with the agreement copy and "Built with DINOv3", publication must acknowledge, no military use; silent on course submissions. Staff cannot run a download script without a token, so we would hand in the weights file | ENC (Meta page read) | D035 condition 3 |
| DINOv2 weights licence | Apache-2.0 per the investigator's memory; **UNVERIFIED**, check before shipping | ENC |
| Weights file per resolution: `build()` creates the model with `img_size` and loads with `strict=True`, so fetch the file at the same size: `WEIGHTS_ROOT=<your dir> python scripts/fetch_encoder.py --vit-name <timm name> --img-size <R> --name <dir>`. The default `WEIGHTS_ROOT` is `/projectnb/ec523kb/students/rrquiroz/weights` (not writable for you). | `scripts/fetch_encoder.py` | |
| `scripts/w3_arms.py` reads `/projectnb/ec523kb/students/rrquiroz/weights/dinov3_b16_1024/source.json` at import, so another account gets PermissionError. It is already a Rocio item in `docs/TEAM_TODO.md` (read it lazily). Until it is fixed, your arms cannot import the module. | TEAM_TODO, job 8543481 | |
| `encode_any` hard-codes ImageNet mean/std. DINOv3 SAT-493M needs its own (mean (0.430, 0.411, 0.296), std (0.213, 0.156, 0.143), read at github.com/facebookresearch/dinov3). Silent mis-normalisation is the trap. | ENC | |
| Cache rule: one cache at a time. Clean-4191 caches: B 26.4 GB, L 35.2 GB, g 52.8 GB, B last-4 concat 105.6 GB; the stress set adds 60%. | `probes/encoder-options/params.out`, ENC | |

Common evaluation (ENC "Cheap test design"):

| Item | Value |
|---|---|
| Primary | K0 dev A, 3 seeds (11/12/13), D035 bar: control mean 0.4517 + control spread 0.0120 = **0.4637** (artifacts `$TEAM/runs/analysis_2026-11-07_rrquiroz_w3/w3_ctl_s1{1,2,3}.json`, job 8512042). Reuse these; your ctl must reproduce them. |
| Secondary (declare before running) | K0 A on dev-rural; skeleton recall; empties on the missed tiles (H0 task (a)) |
| Power warning | The 300-tile, 3-seed screen cannot see effects below about 0.012. Literature gains are 0.4 to 2 mIoU on natural images (about 0.004 to 0.02 A). Add seeds 14, 15 for any candidate near the bar; pair by tile for a bootstrap CI. |
| Prediction | Write a prediction per arm **before** you look (D009; CLAUDE.md). |
| Confirmation for a pass | Full H0 plus the reference refiner 10-epoch screen against pooled controls n 9 (D021; `w4_rgb` C 51.572 sd 0.092 in D031). H0-only gains carry over only about half (KL-025: H0' reproduces about half of the refiner gain). |
| Switching | A pass means one new cache, delete the old one, retrain H0 and the refiner (about 1 GPU-day, D002 via ENC). Owner call KL-125: this wave ships DINOv2 regardless. |

### E1. Higher-resolution encode, pooled back to 64 x 64 tokens (rank 1)

- **What.** Encode at 1344 px (96 x 96 tokens) and 1792 px (128 x 128), then average-pool to 64 x 64. C = 768 and the
  grid are unchanged, so the refiner needs no change.
- **Why.** Roads are about 12 to 14 px wide (rural width p50 14 px), under one DINOv2 patch at 896 px; the 1024-to-896
  resize already shrinks the tile by 12.5%. Our evidence: none (resolution was never tested; D002 chose 896
  without a measured reason). Literature: DINOv2's dense protocol uses larger input (with TTA); one few-shot benchmark
  says DINOv2 improves with resolution (search snippet only, **UNVERIFIED**). Counter-evidence: DINOv2 trained to
  518 px at most (LPOSS snippet; ENC), so 1792 is far outside it.
- **Plain warning.** The tile is 1024 px, so 1344 and 1792 are **upsampled** images: no new pixel information, only
  finer patches.
- **Pool factor (report correction).** 1792/14 = 128 gives an exact 2 x 2 pool. 1344/14 = 96, so the pool to 64 is 1.5 x
  (`adaptive_avg_pool2d` with overlapping windows). ENC calls both "2 x 2".
- **How.** New `pool_to` field on `Arm` (about 1 day incl. tests, ENC): in `roadseg/encoders/common.py` a `pool` mode
  (resize to R, forward, `adaptive_avg_pool2d` to 64); arms `r1344p`, `r1792p` in `scripts/w3_arms.py`.
  The `rgb.shape[-1]//16 != img_size//14` check in `roadseg/encoders/dinov2.py` (line 55) and the `PREPROCESS` string
  (cache key) must change before any cache ships. Fetch weights with `--img-size 1344` and `--img-size 1792`.
  Skip shift-and-stitch (a 128-grid output): the refiner stride 16 is hard-wired (`cli/submission/v2.py`), so a finer
  grid is not a config change (ENC).
- **How to judge.** Common evaluation. Plus rural A and the missed-tile recall.
- **Cost.** FLOPs about 3.6x (1344) and about 10x (1792) of 896, hand estimate, **UNVERIFIED**; cache size unchanged
  (26.4 GB). Est. 1 to 2 GPU-h per arm (UNVERIFIED). Build time per tile at 896 is 0.086 s (MEMORY_TABLE, resolution
  of that probe unknown, KL-061); the training-time on-the-fly enrichment re-encodes every batch (KL-115), so at
  10x cost it would dominate: such an arm ships a cached encode or drops the enrichment (ENC).
- **Risk.** Pooling averages away the sharp sub-token signal; the gain may stay under 0.012.

### E2. Mid-depth layers instead of last-4 (rank 2)

- **What.** Layers such as {3, 6, 9, 12} (DPT-style), or a fixed equal-weight sum of the 4 normed layers (C stays 768).
  The last-4 concat tested in D035 uses nearly redundant late layers.
- **Why.** Earlier layers keep more local edge and texture detail. Ours: E-ml (last 4) +0.0041, spread 0.0228, 2 of 3
  seeds up, best single seed 0.4699 (D035). The "DPT ViT-B layer choice {2,5,8,11}" is recalled from memory
  (**UNVERIFIED**).
- **How.** `encode_multilayer` takes `n_layers` (last n); add an `indices` list (`forward_intermediates` accepts one),
  about 0.5 day. Arms `ml_3_6_9_12` and `mix` (fixed sum, 768 ch). Memory: 3072 channels need about 25 GB host RAM for the shard
  (`w3_arm.qsub` comment), so keep `mem_per_core=8G` x 8 cores.
- **How to judge.** Common evaluation, but use **5 seeds** or report rural A as well (3 seeds cannot resolve below 0.012).
- **Cost.** One forward per tile (same as ctl). A shipped 4-layer cache is 105.6 GB; pick fixed weights in the A/B, then
  cache a weighted sum (26.4 GB).

### E3. Bigger or register DINOv2 (rank 3): L/14 with registers first, g/14 only if L moves

- **What.** Arms `L` (`vit_large_patch14_dinov2`), `B_reg4` (`vit_base_patch14_reg4_dinov2`), `L_reg4`
  (`vit_large_patch14_reg4_dinov2`). All names exist in the team env's timm (`probes/encoder-options/params.out`:
  B 88.7M / 768 ch, L 307.2M / 1024 ch, g 1140.7M / 1536 ch, all a 64 x 64 grid at 896). Whether pretrained weight tags
  exist offline for the reg4 names is **not checked**: run `timm.list_pretrained` first.
- **Why.** Registers remove high-norm artifact tokens (ADE20k 46.6 to 47.9 for ViT-L, registers paper Table 2a). B to L
  gains are small on linear probes (ADE +0.4, Cityscapes +0.9, VOC -0.4); g +1.7 / +1.9 (DINOv2 Table 10, via ENC). No aerial or road numbers.
- **How.** Arm entries only (under 0.5 day): `Arm("L", "vit_large_patch14_dinov2.lvd142m", 896, <weights>, "last")`
  and so on; fetch with `scripts/fetch_encoder.py` (above).
- **How to judge.** Common evaluation. Memory: L fp16 weights 0.61 GB, g 2.28 GB, fits 48 GB. The RGB recipe's training peak is already
  30.05 GiB of a 32 GiB aim (KL-114); on-the-fly L adds about 0.6 GB plus activations (UNVERIFIED).
- **Cost.** FLOPs about 3.5x (L) and about 12x (g) of B (by parameter ratio, UNVERIFIED); cache 35.2 / 52.8 GB; the
  refiner input projection grows from 0.15M to 0.2M (L) or 0.3M (g) parameters, inside the caps.

### E4. DINOv3-L/16, web and SAT-493M weights, at 1024 px (rank 4)

- **What.** Arms `v3L_web`, `v3L_sat` (`vit_large_patch16_dinov3`; 303.1M, 1024 ch, 64 x 64 grid at 1024 px, native tile size, no resize).
- **Why.** SAT-493M was pretrained on 0.6 m Maxar RGB (HF card); our tile ground resolution is **not documented**,
  so the match is UNVERIFIED. Ours: DINOv3-B/16 at 1024 was worse (-0.0079, 3/3 seeds, D035). Literature (DINOv3 Table 19, partly garbled
  in the fetch): SAT weights are not uniformly better than web weights (LoveDA Sat-L 54.4 vs Web-7B 56.2; iSAID Sat-L 62.9 vs
  Web-7B 71.4; different model sizes). No web-L vs SAT-L pair was read.
- **How.** `Arm` needs `mean` / `std` fields (about 0.5 day). Fetching needs a Hugging Face token (owner action, see
  `docs/TEAM_TODO.md`: "DINOv3 licence and Hugging Face token only if Rocio's track needs DINOv3 again").
  Rocio's weights directory is not readable by other accounts (permission denied for the investigator).
- **How to judge.** Common evaluation, and D035 conditions (2) and (3): staff Q3 asked, licence allows hand-in.
- **Rank reason.** Below E1 to E3 because the B result was negative and hand-in has licence friction.

### E5. Encoder adaptation: LoRA or last-N-block unfreeze (rank 5, ask staff first)

- **What.** First a cheap test on the shard: last-2-block unfreeze plus H0 vs ctl, 5 epochs, 3 seeds. Do **not** build
  the out-of-fold encoder machinery before it passes.
- **Why against.** SAM-Road fine-tunes the whole encoder (in-domain, no frozen ablation). Earth-Adapter Table 1 (DINOv2-L,
  cross-domain): frozen 51.8, full fine-tune 21.3, LoRA 24.3, Rein 53.1, Earth-Adapter 56.2. We already have a district
  shift (KL-004) and a train/dev gap (A4 0.66 to 0.72 vs 0.51), so adaptation on 2522 tiles may widen it.
- **Rules.** Not asked (Q3). A tuned encoder is legal only if K0 stays H0(E(x)) with the tuned E (ENC reading; needs staff).
  Parameters: LoRA r8 on qkv+proj x 12 blocks about 0.44M (hand arithmetic, UNVERIFIED); a last block is 7.1M and would nearly use the
  10M total (refiner 1.75M + H0 1.03M).
- **Cost.** New trainer (2 to 3 days) plus k-fold encoders so Train features are not over-clean (2 to 5x cost); the
  on-the-fly enrichment path cannot use a tuned encoder at all. Risk high. HANDBOOK 10.4: ask staff first.

### Not recommended (reasons in ENC)

Frozen feature upsamplers (AnyUp, JAFAR: a second pretrained network, rule unclear; they cannot invent sub-patch
information); SAM concat (two networks, ensemble-adjacent; only an A/B arm `dino+sam` if all else fails); C-RADIOv3
(lowest evidence, custom loader, run only if E1 to E4 all fail); Scale-MAE, SatMAE, RemoteCLIP, SatlasPretrain, Prithvi,
SkySense (no 16 px aerial RGB ViT-B, licences or training labels unclear, UNVERIFIED for Prithvi and SkySense: not read).

### What NOT to retry for the encoder

| Idea | Result | Source |
|---|---|---|
| DINOv3-B/16 web at 1024 | -0.0079, negative on 3/3 seeds | D035, KL-125 |
| DINOv2-B last-4 concat (layers 9 to 12) | +0.0041, fails the bar (control 0.4517 + spread 0.0120 = 0.4637) | D035 |
| Test-time multi-scale or flip prediction averaging, encoder ensembles | banned | handout L381, CLAUDE.md |
| Sliding windows for context | not needed; tile borders measured not the cause (13.5% of missed vs 12.0% of found road within 32 px of an edge) | KL-018 |
| A 128 x 128 refiner token grid | stride 16 is hard-wired; 4x window-attention tokens with 30.05 GiB already used | `cli/submission/v2.py`, KL-114; RDO item 7 |

## 4. First check for the final model (owner: Philipp)

Confirm which H0 the final all-data run uses. It must be trained on **all labelled data**, or the missed-road tiles
stay missed on test. Facts read in this tree (5f25a7a):

| Fact | Where |
|---|---|
| The only shipped baseline head is `baseline_h0_v1.safetensors`: E + a Train-only H0 (seed 1). The midway hand-in `h0.safetensors` is taken from it. | `roadseg/active_encoder.py:21`; `docs/MIDWAY_HANDIN.md` line 23 |
| With a Train-only head about 43% of dev rural road tiles are missed (KL-018); with a head trained on 4 CV folds including Val tiles 5.1% of dev-origin ones (H0R F5) | KL-018; section 1 |
| The final refiner trains on y0 from the heads `(j,)` (`cv_round="final"`), each trained without one fold | `roadseg/data.py:y0_head_folds` |
| `cv_head_sets` makes only heads that exclude at least one fold (5 singles, 10 pairs). No script in this tree trains a head on **all** tiles. | `roadseg/data.py:87` |

To do: (1) decide which H0 file the hand-in loads at K=0 (candidates: a new all-data head, or the 4-fold head
`baseline_h0_cv5_v1_x{k}`); (2) train it, under a new tag, never over `baseline_h0_v1`; (3) make the refiner's
training y0 match (D038 lesson); (4) KL-131 (hand-in path for the RGB recipe) is the same hand-in decision. An all-data
head has no out-of-fold score, so its estimate is the CV number (STAFF_ANSWERS 2026-11-02).

**Done 2026-11-18 (Rocio, D045, job 8756239):** (1) decided the genuine all-data head, not the 4-fold
stand-in. (2) `scripts/train_h0.py --fold-scheme cv5_v1 --all-data` trains it -- tag `cv5_v1_all`, seed
35, bundled as `baseline_h0_cv5_v1_all.safetensors` (new file, `baseline_h0_v1` untouched). (3) needed no
new code: `scripts/train_refiner.py`'s `cv_round: "final"` already uses the 15 existing CV heads
(`h0_cv5_v1_x0`..`x4`+pairs, job 8473232) correctly over every fold -- confirmed by reading
`load_cv_heads`/`y0_head_folds`, not yet re-verified by an actual smoke run against the new baseline
(still to do, before the real final-model training job). (4) KL-131 (hand-in RGB path) closed separately,
2026-11-17, `main`. Descriptive-only numbers (not held-out): dev_A 0.7013, recall on the 198 missed tiles
89.4%, false-road cost 62/224 -- compare against the Train-only head's own 0.4646 / 0% on the same terms,
not against the CV estimate (DECISIONS.md D045 has the full caveat). **Still open:** the actual final-model
training run itself -- which recipe (current vs long-progress-loss), which schedule (D040's 60-epoch/
stop-33) -- is a separate, larger, owner-level decision this entry does not make.

**Extended to DINOv3-L 2026-11-23 (Rocio, D052, jobs 8900374/8901763):** D045's artifact above was
DINOv2-specific; once DINOv3-L became a real encoder candidate (D046-D051), the same gap existed there --
no `cv5_v1` CV heads or all-data head for that cache. Rebuilt the full scheme (not the cheaper `id64`
shortcut): 15 CV heads + `cv5_v1_all` (seed 35), bundled as `baseline_h0_cv5_v1_all.safetensors` under
`/projectnb/ec523kb/students/rrquiroz/weights/dinov3_l16_1024/` -- same tags/seeds/mechanism as D045,
`scripts/train_h0.py` needed no new code (already redirect-aware via `ROADSEG_ENCODER_MODULE`), except one
real fix: `all_data_head`'s baseline bundling called `dinov2.save_baseline` directly (hardcodes DINOv2's
own PREPROCESS string and patch=14), the same bug class D050 found in `train_h0_val_like_fold.py` -- fixed
the same way, before running (DECISIONS.md D052 has the full writeup). Descriptive-only numbers on
DINOv3-L: dev_A 0.7299, recall on the 207 missed tiles 92.8%, false-road cost 73/231. Both encoders now
have a complete plain-scheme all-data artifact; **still open:** which encoder/recipe ships (D047 + D051
currently favour DINOv3-L + prog16 *without* val_like H0), and whether val_like H0 needs its own all-data
head built too if the team wants it in the final package after all (not yet built on either encoder).

## 5. Open questions for the team

1. Does the hidden test set look like Val? H1 fixes dev and holdout; an unseen region may still be missed (H0R closing).
2. Is F5 coverage or same-source leakage (neighbouring Val tiles share acquisition)? J1 on all 5 folds helps; a leave-one-region-out
   check would settle it. Not measured.
3. Why does the Train-like colour tercile (blue - red <= 0.014) still miss 20.5%, about 10x the Train OOF rate? Unknown (H0R F4).
4. How many Val abutment components contain no dev tile (needed for H1 step B)? Not counted.
5. Ask staff (one email, owner): multi-layer features, LoRA / fine-tuning, DINOv3 licence (Q3), resolution-upsampled
   internal encoding, and RGB features into H0 (the TA's "image is a feature" answer is about the refiner; handout L171 bans a CNN bypass).
6. Which seeds and how many for screens near the bar? The 3-seed H0 screen resolves only about 0.012.
7. Per-tile "empty at K0" dump for every H0 variant is missing in `scripts/train_h0_w2.py`; who adds it (Rocio)?
8. Hand-in: an all-data H0 and an encoder file or download script on a 48 GB GPU; the encoder's compute time must be reasonable.

Where to write results: findings into `docs/IMPROVEMENT_IDEAS.md` theme E; runs into your own plan section.
Every number needs a committed script plus an output artifact (CLAUDE.md).
