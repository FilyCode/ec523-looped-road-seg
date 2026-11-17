# Improvement ideas for the refiner (after the midway)

## Status 2026-11-02: tested, running, planned, considering, dropped (themed)

Facts only; the team writes the report text. Scores: dev staff score, mean over seeds 11–13 unless "s11".
Each item is marked **Tested** (result and source), **Running**, **Planned**, **Considering** or **Dropped**.
"Running, not judged" = the number is a dev staff score read from a job log; no decision rule has been applied.
References: midway model strip 50.12; k_final 50.52; wave-3 pooled controls C = 50.557 (n 9); wave-4 reference
w3_gridd4 (k_final + random d4 flips of the feature grid) 51.279 (dev 51.356 / 51.378 / 51.104).
Sources: `SCREEN_RESULTS.md` (§1 wave 1, §3 wave 2, §4 wave 3; no wave-4 section yet), `REPORT_FACTS.md` §8e, the
wave-4 plan `superpowers/plans/2026-11-02-wave4.md` (tracks T0–T9, Results), `STAFF_ANSWERS.md` (RGB input, step
count in z and post-processing allowed, TA 2026-11-01). Work packages N1–N4, W1–W4:
`superpowers/specs/2026-10-31-data-h0-encoder-design.md` (content only; order and dates are in the wave-4 plan).

**A. Loop core (attention and local context)**
- Tested: depthwise 7×7 (dw7) and 1×15+15×1 strip mixers before attention: both confirmed (wave 1); strip is the
  midway model (`SCREEN_RESULTS.md` §1).
- Tested: mixffn, global16, axial: fail alone; mixffn earns its place inside the combined recipe (§3).
- Tested: window 8 → 4 (w3_window4): removable + gain, 51.00, +0.45 vs C, every seed above C (§4).
- Tested: bigger cores (depth6, d256, big): fail; big's core 5.55M is over the 5M target (§4).
- Tested: smaller cores: d96 and noglobal removable; depth1 s11 only (§4).
- Running, not judged (T0, w4_window4 = gridd4 + window 4, full length, dev score): s11 51.528, s12 51.334, s13 running.
  New placebos on gridd4 (full length): draw s11 51.358, s12 51.169; param s11 51.310 (job 8396519). The 3-seed
  controls (reference + 2 placebos) are not complete.

**B. State, feedback, update rule**
- Tested: gate (fails alone; removable from the recipe), cap16, detach, progress (fails alone; earns its place in
  the recipe), skeltok (fails), resid (s11 only) (§1, §3, §4).
- Running, not judged (T4): step counter in z (embedding of min(t, 8) added to the global tokens; TA 2026-11-01:
  allowed). Arm w4s_stepcount at 10 epochs is queued (job 8400674).
- Tested (P3, s11): a perfect first guess decays to A about 0.70 by K4: the loop partly overwrites a good y0
  (`REPORT_FACTS.md` §8e).
- Dropped (D023): iterative-gain Tasks 1b, 3 (R-roles), 4, 4b (R-denoise), 5, 6 and P2: not built (KL-106..109).
- Required diagnostics (state reset, y0 feedback, untied 4 cores, retrained no-feedback, one-step control):
  done on v1 only; Planned: re-run on the final model.

**C. Training objective and schedule**
- Tested (wave 2 leave-one-out): orientation loss and progress earn their place; y0 noise unclear; edge loss
  removable (dropping it +0.385).
- Tested: cldice03/07, skelrecall, conn, dirfield, randk, latew, fixedpoint, long60 (49.09), stress50, znoise:
  fail or s11 only.
- Planned (N4, T9): per-epoch dev curve on gridd4 s11 to fix the epoch count.
- Running (T3): 10-epoch "not worse" short screen, 3 seeds; its 10-epoch controls (job 8396654) have not run yet,
  so no arm below can be judged.

**D. Data and augmentation**
- Tested: random d4 flips/rotations of the feature grid (w3_gridd4): best arm of wave 3, 51.28, +0.72; flips only
  (gridflip) 51.02; re-encoded rotations (rotcache) 50.82: all confirmed (§4).
- Tested: re-encoded flips (flipcache), featmask, subsetroad: fail or s11 only. Stored re-cached flips were
  deleted (D023).
- Tested (P1/K0, s11): A4 0.65–0.72 on Train vs 0.51 on dev; the K0 gap is mostly rural (0.575 vs 0.356).
- Running, not judged (T6, on-the-fly enrichment: every change on every training image, random strength, real
  re-encoding; own experiment): arm w4s_enrich at 10 epochs 50.044 / 49.912 / 49.759 (s11/s12/s13, job 8398450).
  Cost: 0.73 s/step vs 0.74 s/step cached, peak 25.2 GiB (job 8396650).
- Tested (T7, region folds; built, not merged, branch `feat/w4-folds` 53bde44): abutment graph 6172 pairs (null 0),
  55 components, 0 straddling Train pairs (job 8397668). Region fold heads: oof A 0.5142 / 0.5172 (job 8397715).
  Planned: leak size N1 (job 8397714 pending), then regenerate the training first guess (KL-005).
- Considering: more balanced Train/Val split, k-fold over all labelled data, clustering of tiles for balanced
  folds, fine-tuning after training. Gated on staff for moves between Train and Val (wave-4 plan "Gated on staff").
- Tested in wave 4 (plan Results, 2026-11-07/08): several changed copies of each tile per epoch. Two copies
  (original + one changed copy; seed 11, 10 epochs, grid flips off): pixel mirror, pixel rotation, colour, or
  combinations were within one-seed noise of a plain duplicate; a feature-grid-mirrored copy beat the plain
  duplicate on 3 seeds (+0.61, SE 0.16), but that control had no geometry at all. On the recipe (30 epochs, two
  copies) and with four mixed copies (15 epochs) neither beat one copy with grid flips at matched steps (seed 11).
  Status: not shown better; not in the recipe. Research behind it (Hoffer 2020 batch augmentation, Fort 2021,
  TrivialAugment, AugMix): `.superpowers/findings/2026-11-06/ec523-multi-augmentation.md`. Untested from that
  research: one random op per view (TrivialAugment) and a consistency loss (AugMix), both aimed at the stress test.
  Owner spec 2026-11-06 for a final multi-view run (up to 10 views, >= 1 original, >= 2 geometry views, hard-example
  replay) is on hold with the final model (owner 2026-11-09). Code: config `copies` (roadseg/enrich.py,
  roadseg/train.py; list form per copy). Multi-GPU training: dropped (handout "No multi-GPU ... advantage in the
  main track"; owner 2026-11-06).
- Planned for the final training (owner 2026-11-06; was an idea 2026-11-02): hard-example replay: a quarter of each batch drawn from the tiles with the highest training loss in the previous epoch, aimed at rural tiles with an empty first guess (the 30 worst dev tiles are all rural, A_K4 = 0; KL-018). Risks: tiles with missing labels get replayed too; overfitting to a few tiles. Shuffling is already on (DataLoader shuffle per epoch); replay of the model's own states is already in the recipe (progress, y0_noise).

**E. First guess H0 and encoder**
- Tested (T7, W2, D036, 2026-11-09, Rocio's track): H0 with d4 grid-flip augmentation, clDice mix, a bigger
  head (3 conv, 256 ch), and KL-018 band-weighted oversampling, each against a freshly 3-seeded baseline
  (0.4666 mean, 0.0112 spread, bar 0.4778; closes KL-003/anomaly A6 for H0). clDice-mix **passes**
  (0.4800 mean, spread 0.0005, +0.0133, 3/3 seeds) -- the one-seed 0.4798 number was not a fluke. Bigger
  head (+0.0019), grid-flip (+0.0037, positive on 3/3 seeds but inside base's own noise) and oversampling
  (−0.0007, flat) all miss the bar. Optional FroFA feature jitter not run. **Reference refiner on the
  clDice-mix H0, 3 seeds (D038, 2026-11-10): worse, not removable** (50.851 mean vs the w3_gridd4 pool's
  51.272, -0.4212, confidently negative, all 3 seeds) -- a K0 win on its own first guess does not survive
  into the full loop here, and the drop is larger than P3's "washes out" pattern predicts. Suspected cause
  (KL-132, unconfirmed): eval's K0 baseline is fixed at quality 0.4646 for every run, but the mix fold
  heads that built training's y0 score oof_A ~0.58 -- the refiner trained against a better first guess
  than it is ever given at test, a mismatch this run did not control for. clDice-mix H0 does not ship as
  is; whether it would help with a matched eval-time head is open (KL-132).
- Tested (T8, W3, D035, 2026-11-08/09, Rocio's track): encoder A/B on a ~900-tile shard. DINOv2 last-4-layers
  +0.0041 (fails, 2/3 seeds) and DINOv3-B/16 at 1024 px −0.0079 (fails, 0/3 seeds) both miss the bar; the
  optional DINOv3-L/16 at 1024 px (web weights) +0.0163 **passes**, 3/3 seeds. This wave ships DINOv2 anyway
  (KL-125: logistics, not merit). Staff Q3 (DINOv3 licence, multi-layer features) is live for DINOv3-L.
- Tested (T8, D041, 2026-11-12, Rocio's track): full-length re-run of the DINOv3-L/16 result above (not just
  the shard screen) -- H0 dev_A 0.4883 (+0.0237 vs the standing 0.4646); reference refiner at 3 seeds, mean
  A(4) 0.5085 vs the standing 0.4986 (+0.0099, own spread 0.0037, 3/3 seeds positive). Confirms the shard-level
  direction at both stages; still ships DINOv2 this wave (KL-125 unchanged) and still needs staff Q3/licence.
- Tested (H1 step A / job J1, 2026-11-13, Rocio's track, `docs/H0_ENCODER_TASKS.md` §2): per-tile empty-K0
  breakdown by tile origin (train/dev/holdout) across all 5 CV5 fold heads, reusing the `pred_k0` masks
  already on disk from `cv5_w4_rgb_enrich_color_r{0..4}` (K0 is head-only, so no new GPU inference was
  needed). Fold 0 reproduces the expected 2/39 dev / 4/21 holdout / 1/107 train rural-road-empty counts
  exactly. Pooled over all 5 folds, rural road-bearing empty-K0 share: dev 6.9% (30/436), holdout 5.0%
  (12/242), train 2.0% (18/880) -- confirms the hypothesis behind H1 (dev-rural empties drop from the
  Train-only shipped head's 43.3%, KL-018, to single digits once the head sees other-region/Val-like
  imagery in training) before committing to any new training. Script `scripts/h0_recall_by_origin.py`;
  artifact `$TEAM/probes/rrquiroz_h0_recall/h0_cv5_empty_by_origin.json` (job 8606240). Next: H1 step B
  (train H0 on Train + Val tiles whose abutment components contain no dev tile, then the D038-lesson-clean
  refiner retrain).
- Tested (H1 step B "count first" + H0 train, 2026-11-13, Rocio's track, `docs/H0_ENCODER_TASKS.md` §2):
  only 86 of 557 holdout tiles are in abutment components with no dev tile (`scripts/
  count_val_components_without_dev.py`; the other 1349 of 1669 Val tiles sit in the 76 mixed dev-holdout
  components, KL-118, and must stay out of training). Trained H0 on Train + those 86 tiles (+3.4%,
  `scripts/train_h0_val_like.py`, job 8608232, not saved as `ae.BASELINE_FILE`, D036). Metric (a): of the
  198 dev road tiles the production head misses entirely, **78.3% now get some road predicted** (mean road
  IoU 0.127 on those recovered tiles, up from 0). Metric (c): of the 224 dev non-road tiles the production
  head correctly leaves empty, 81 (36%) now draw some false road. A real recall gain with a real but
  smaller false-positive cost, from a +3.4% training-data change. Since dev is no longer a clean Train-only
  holdout here, the D036 K0-dev-A bar does not apply (dev_A 0.4873 is descriptive only).
  **D038-lesson-clean refiner retrain (D042, 2026-11-13):** OOF fold heads (`val_like_fold0/1`) and a
  bundled baseline (`scripts/train_h0_val_like_fold.py`), reference refiner at 3 seeds. A(4) mean 0.5184
  vs the standing DINOv2 main run's 0.4986 (**+0.0198, 3/3 seeds, own spread 0.0036**) -- larger than the
  DINOv3-L/16 encoder swap (+0.0099, D041), with plain `refiner_v1` (no RGB readout, no enrichment).
  Mean score (~51.79) rivals the team's current best recipe `w4_rgb_enrich_color` (~51.68) despite none
  of its architecture additions. **Leave-one-region-out check (2026-11-14, job 8619252):** held out an
  entire CV5 region (fold 0, 429 Train + 17 of the 86 safe tiles excluded) from H0 training entirely,
  then measured recall specifically on that region's own 264 dev tiles. Recall there was **96.7%**
  (vs 79.3% over all dev), false-road cost comparable (44.2% vs 39.7%) -- the gain is as strong or
  stronger on the region with zero training exposure, the opposite of what same-source leakage predicts.
  **Resolves the open question toward generalization, not leakage** (one fold tested, n=30). Does not
  reopen any encoder decision (H0-level change, not encoder-level).
- Tested (H2, D043, 2026-11-14, Rocio's track, `docs/H0_ENCODER_TASKS.md` §2): colour-jitter H0 on Train
  originals + a blue-red-shifted copy (`roadseg/enrich.py:blue_red_shift`, delta 0.03, calibrated against
  an independent re-measurement -- `scripts/measure_bluered_shift.py` reproduces the external report's
  cited 0.011/0.044 Train/dev blue-red means almost exactly). Genuinely Train-only (no real Val pixels),
  so the D036 bar applies: dev_A_mean **0.4666, does not clear 0.4778**. Recall on the 198 missed tiles
  22.6% (vs H1's 78.3%); false-road cost 15.2% (vs H1's 36%) -- a real but much smaller effect than H1,
  confirming the colour statistic is a minor contributor, not the main driver of H1's gain. Not pursuing
  a second, larger-delta copy (wave-4 "extra copies" precedent plus this result's already-weak showing).
- Considering: LoRA fine-tuning of the encoder (not asked yet).
- Tested (tokeniser ceiling, n 1112): the 16 px token grid caps A at 0.81 even with a perfect answer.

**F. Edges and full resolution**
- Tested: icnr, convex, twostage, smooth5 readouts: fail; the 3×3 smoother earns its place in the recipe.
- Running, not judged (T5, RGB readout: shallow conv stem on the 1024² RGB tile, 16 channels, joined before the
  3×3 smoother): arm w4s_rgb at 10 epochs 50.610 / 50.686 / 50.549 (s11/s12/s13, job 8399231). Peak memory
  30.05 GiB (job 8397736; KL-114, KL-116). Boundary IoU is about 0.08–0.10 at K4.

**G. Post-processing**
- Tested (T1, job 8396573, gridd4 s11–13, 20 settings): no lever. Best T16_r0 +0.0115 vs raw (inside the
  pooled-control sd 0.197); gap closing −0.11 to −0.23. Verdict: ship raw masks.
- Tested: fill16 as a readout score (wave-3 table); full-set pinholes (KL-094, `RESULTS_TABLES.md` §5d).
- Tested (T1 gallery, 30 worst tiles of s11): all rural with A_K4 = 0, thin roads missed by y0 and K4 (KL-018
  pattern); at least one tile may have a label gap (unchecked).
- Dropped: test-time flip averaging, threshold tuning, seed ensembles (handout: one core call per step,
  threshold 0.5, one checkpoint).

**H. Evaluation and submission**
- In use: 3 seeds vs pooled placebo controls; paired tile bootstrap.
- Tested (T2): the k_final architecture is ported into `cli/submission/` (KL-100: 24f4994, merge 5054c83);
  bit-exact check job 8396638 pending.
- Planned: spatial-block bootstrap (KL-004); one holdout comparison midway vs final; handout required comparisons
  re-run on the final model.

## Background (25 Oct 2026; historical)

Historical: screening stopped by D023 (2026-10-31); the arm names below belong to the 38-arm one-change screen.
Literature references are kept for the report. The "Status 2026-11-02" section above is the current state.
Updated 25 Oct 2026. Technical options only; the team decides what to test and writes any report text.
The screen that tests most of these is `docs/history/specs/2026-10-25-v2-screen-design.md` (rules: D018) and
`docs/history/plans/2026-10-25-v2-screen.md`; results will be in `docs/SCREEN_RESULTS.md`.
Status 28 Oct: every arm has a seed-11 result, seeds 12/13 are running, and wave 2 (leave-one-out from the
`kitchen` combination, D018 amendment 2) is queued; verdicts only from `docs/SCREEN_RESULTS.md`.
Each idea names its screen arm in **bold**. Paper effects below are as reported by the paper, on its dataset and
metric, read by our research pass; none is measured on our model.

## Where the score is lost (main s11, K4, dev; `RESULTS_TABLES.md` §1)

A = 0.5·IoU + 0.3·clDice + 0.2·BoundaryIoU. Lost versus a perfect model: IoU 0.215, clDice 0.101, BoundaryIoU
0.185 of A. The maximum score is 100. Three measured weak points:
- later steps add nothing overall: A4 − A1 ≈ 0 on all 3 seeds (§5b);
- boundary IoU 0.073, lowered further by a 4 px hole lattice inside every 16 px block (KL-094, §5d);
- rural road-bearing tiles with an empty first guess stay empty (KL-018). The empty first guess covers 19.4% of
  dev-rural road pixels but about 1% on train-rural first guesses (research pass, not yet re-derived), so training
  rarely shows the case.

One objection to keep in mind: the frozen features are identical at every step, so the loop gets no new information
per step. "Later steps add nothing" may be a ceiling of the setup, not a tuning problem. The training-side arms
below test that.

## 1. Make later steps useful (the project's question)

| Idea | Mechanism | Evidence | Arm |
|---|---|---|---|
| Incremental-progress training | start from n steps run without gradients, train k more steps; the model cannot rely on knowing the step number | Bansal et al. 2022, https://arxiv.org/abs/2202.05826: recall + progressive loss gives accuracy that rises with added iterations (algorithmic tasks, not images) | **progress** |
| Gated memory (RAFT) | GRU-style gate on the carried state | Teed & Deng 2020, https://arxiv.org/abs/2003.12039, Table 2: ConvGRU update beats a plain conv update (Sintel, KITTI) | **gate** |
| Stop-gradient on the answer between steps | RAFT trains each step on its own correction | same paper | **detach** |
| Train on corrupted answers | feed partly wrong answers at later steps | SegRefiner, https://arxiv.org/abs/2312.12425, Table 5a: naive feedback ≈ one pass; a stochastic refine process improves | **subset** |
| Random number of steps, equal weights | the model must be good at any K | anytime-prediction idea | **randk** |
| Later-heavy step weights | 0.1/0.2/0.3/0.4 | Mosinska et al. 2018, https://arxiv.org/abs/1712.02190 (refinement loss over iterations) | **latew** |
| Fixed-point term | the ground truth fed as the answer must stay unchanged | DEQ idea, https://arxiv.org/abs/1909.01377 (abstract only) | **fixedpoint** |
| Larger per-step reach | cap 16 instead of 4 per step | our control B / cap16k4 | **cap16** |

## 2. Sharper edges and no pinholes (BoundaryIoU)

The metric is exact-pixel IoU of 3 px boundary bands: on a synthetic mask a 1 px shift costs 0.24 BoundaryIoU (our
research pass, synthetic data only).

| Idea | Mechanism | Evidence | Arm |
|---|---|---|---|
| Smooth the update | learned 3×3 conv on the full-resolution update, starts as identity | targets KL-094 | **smooth** |
| ICNR initialisation of the readout | all 256 sub-pixel outputs start equal, so no fixed offset pattern | Aitken et al. 2017, https://arxiv.org/abs/1707.02937 (checkerboard artefacts of sub-pixel convolution) | **icnr** |
| Convex upsampling | each fine pixel is a learned mix of 3×3 coarse neighbours | RAFT, Table 2: better than bilinear, "particularly near motion boundaries" | **convex** |
| Two-stage readout | decode to 1/4 resolution, convolve, then to full | UNetFormer multi-stride decoding, https://arxiv.org/abs/2109.08937 | **twostage** |
| Edge loss | L1 between Sobel gradients of prediction and ground truth | CascadePSP, https://arxiv.org/abs/2005.02551 | **edgeloss** |
| Full-resolution RGB / guided filter | edges from the photo | trainable guided filter, https://arxiv.org/abs/1803.05619; CascadePSP | not in the screen: the model sees only the frozen features; needs an adapter change (open question for staff) |

## 3. Road connections and direction (clDice)

| Idea | Mechanism | Evidence | Arm |
|---|---|---|---|
| Orientation head | training-only head predicts road direction in 10° bins | Batra et al. CVPR 2019, https://openaccess.thecvf.com/content_CVPR_2019/papers/Batra_Improved_Road_Connectivity_by_Joint_Learning_of_Orientation_and_Segmentation_CVPR_2019_paper.pdf: orientation head alone +5 to +6.4 APLS (SpaceNet); a junction-head control ≈ +0.1 | **orient** |
| Connectivity cube | training-only head predicts whether each pixel connects to its 8 neighbours | CoANet (IEEE TIP 2021), https://mftp.mmcheng.net/Papers/21TIP-CoANetRoad.pdf, Table III: DeepGlobe APLS 69.13 → 70.45 with the connectivity module alone | **conn** |
| Direction vector field | head predicts a 2-channel vector toward/along the road | Liang et al. Sensors 2021, https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8125584/: F1 0.709 → 0.758–0.762 (DeepGlobe, weak baseline) | wave 2 (close to **orient**) |
| Skeleton recall loss | penalise missed ground-truth skeleton pixels | Kirchhoff et al. ECCV 2024, https://arxiv.org/abs/2404.03010: Massachusetts Roads clDice +0.27 | **skelrecall** |
| clDice weight | 0.3 instead of 0.5 | Shit et al. CVPR 2021, https://arxiv.org/abs/2003.07311, Table 1 weight sweep | **cldice03** |
| Betti-matching loss | exact topology loss on patches | Stucki et al. ICML 2023, https://arxiv.org/abs/2211.15272 | not in the screen: needs a C++ package, CPU-heavy |
| Graph tracing (RoadTracer, Sat2Graph, RNGDet, SAM-Road) | predict a road graph | https://arxiv.org/abs/1802.03680, https://arxiv.org/abs/2007.09547, https://arxiv.org/abs/2202.07824, https://arxiv.org/abs/2403.16051 | not compatible: the scored output is a mask; only the direction encoding transfers (orient) |

## 4. Training data: noise and withholding

| Idea | Mechanism | Evidence | Arm |
|---|---|---|---|
| Corrupt the first guess | erase road squares, add false line segments | Batra 2019 (corrupted-GT refiner); targets KL-018 directly | **y0noise** |
| Mask feature tokens | hide random blocks of the cached features | MAE https://arxiv.org/abs/2111.06377, Cutout https://arxiv.org/abs/1708.04552 | **featmask** |
| Grid flip/rotate | flip the cached 64×64 feature grid with labels (approximate: patch content is not flipped) | no controlled road ablation found | **gridflip** |
| Proper flips | re-encode flipped/rotated training images | standard augmentation; DeepGlobe baseline used rotation (https://arxiv.org/abs/1805.06561) | **flipcache** |
| More stress images | 50% instead of 25% | KL-099: same families as the score | **stress50** |
| Label noise | correct shifted labels | Fobi et al. https://arxiv.org/abs/2005.13180 (buildings) | only if a hand check of the empty rural tiles shows bad labels |

## 5. Architecture

| Idea | Mechanism | Evidence | Arm |
|---|---|---|---|
| Conv in the MLP (Mix-FFN) | 3×3 depthwise conv mixes across windows | SegFormer, https://arxiv.org/abs/2105.15203, Table 1c: 77.3 → 80.5 mIoU (Cityscapes) | **mixffn** |
| Large depthwise kernel | 7×7 depthwise conv before attention | ConvNeXt https://arxiv.org/abs/2201.03545; RepLKNet https://arxiv.org/abs/2203.06717; VAN https://arxiv.org/abs/2202.09741 | **dw7** |
| Strip convolutions | 1×15 and 15×1 depthwise convs for long thin roads | CoANet strip module (Table III: SpaceNet APLS 58.69 → 63.93); strip pooling https://arxiv.org/abs/2003.13328 | **strip** |
| Axial attention | one block attends along full rows and columns | CCNet https://arxiv.org/abs/1811.11721; Axial-DeepLab https://arxiv.org/abs/2003.07853 | **axial** |
| More global tokens | 16 instead of 4 | Mask2Former-style queries, https://arxiv.org/abs/2112.01527 | **global16** |
| Deeper / wider core | depth 6; d 256 (within the 5M core cap) | no controlled source at this scale | **depth6**, **d256** |
| Multi-layer encoder features | concatenate DINOv2 intermediate layers | SegFormer Table 1d: all stages 45.4 vs last stage 43.1 mIoU (ADE20K) | wave 2: needs a re-cache |
| Everything at once / big model | over-engineering checks | — | **kitchen**, **big** |

## 6. Simplifications (does the part earn its place?)

**nostate** (no memory between steps), **noglobal** (no global tokens; also Outline H1), **depth1**, **d96**,
**window4**, **nocldice**. A part is removable if dropping it costs at most 0.25 score points on average (D018).

## 7. Diagnostics worth adding (not scored)

Connectivity metrics (APLS, TOPO; Sat2Graph defines both) and a count of tiny components: our research pass saw many
≤ 4 px pieces at K4 on an old evaluation; re-measure on the clean eval before quoting. An oracle check: replace the
5% most uncertain pixels with ground truth and see how much A moves (PointRend idea,
https://arxiv.org/abs/1912.08193), to size the headroom of edge refinement.
