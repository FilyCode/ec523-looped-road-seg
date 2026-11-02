# Improvement ideas for the refiner (after the midway)

## Status 2026-11-01: tested, planned, considering (themed, for the midway report's future-ideas part)

Facts only; the team writes the report text. Scores: dev staff score, mean over seeds 11–13 unless "s11".
References: midway model strip 50.12; current recipe k_final 50.52; wave-3 pooled controls C = 50.557 (n 9).
Verdicts and per-seed values: `SCREEN_RESULTS.md` (§1 wave 1, §3 wave 2, §4 wave 3). Probes: `REPORT_FACTS.md`
§8e. Planned work: `superpowers/specs/2026-10-31-data-h0-encoder-design.md` (N1–N4, W1–W4). What staff allow:
`STAFF_ANSWERS.md`.

**A. Loop core (attention and local context)**
- Tested: depthwise 7×7 (dw7) and 1×15+15×1 strip mixers before attention: both confirmed (wave 1); strip is the
  midway model.
- Tested: mixffn, global16, axial: fail alone; mixffn earns its place inside the combined recipe (wave 2).
- Tested: window 8 → 4 (w3_window4): removable + gain, 51.00, +0.45 vs C, every seed above C.
- Tested: bigger cores (depth6, d256, big): fail; big's core 5.55M is over the 5M target.
- Tested: smaller cores: d96 and noglobal removable (wave 3); depth1 s11 only.
- Planned: window4 combined with gridd4 (untested whether gains add).

**B. State, feedback, update rule**
- Tested: gate (fails alone; removable from the recipe), cap16, detach, progress (fails alone; earns its place in
  the recipe), skeltok (fails), resid (s11 only).
- Considering: a step counter in z (TA 2026-11-01: allowed).
- Tested (P3, s11): a perfect first guess decays to A about 0.70 by K4: the loop partly overwrites a good y0.
- Required diagnostics (state reset, y0 feedback, untied 4 cores, retrained no-feedback, one-step control):
  done on v1 only; re-run on the final model.

**C. Training objective and schedule**
- Tested (wave 2 leave-one-out): orientation loss and progress earn their place; y0 noise unclear; edge loss
  removable (dropping it +0.385).
- Tested: cldice03/07, skelrecall, conn, dirfield, randk, latew, fixedpoint, long60 (49.09), stress50, znoise:
  fail or s11 only.
- Planned (N4): per-epoch dev curve to fix the epoch count.

**D. Data and augmentation**
- Tested: random d4 flips/rotations of the feature grid (w3_gridd4): best arm, 51.28, +0.72; flips only
  (gridflip) 51.02; re-encoded rotations (rotcache) 50.82: all confirmed.
- Tested: re-encoded flips (flipcache), featmask, subsetroad: fail or s11 only.
- Tested (P1/K0, s11): A4 0.65–0.72 on Train vs 0.51 on dev; the K0 gap is mostly rural (0.575 vs 0.356).
- Planned (N1, W1): region-based folds so no neighbouring tiles straddle the folds.
- Considering: cross-validation / training on all labelled data for the final (owner to confirm with staff).

**E. First guess H0 and encoder**
- Tested: clDice-mix H0: K0 0.4798 vs 0.4646.
- Planned (W2): H0 with d4 augmentation, clDice mix, slightly bigger head, optional FroFA feature jitter.
- Planned (W3): encoder A/B on a shard: DINOv2 last-4-layers, DINOv3-B/16 at 1024 px, optional DINOv3-L
  (TA: own encoder allowed if handed in or downloadable, 48 GB GPU; DINOv3 licence acceptance needed).
- Considering: LoRA fine-tuning of the encoder (not asked yet).
- Tested (tokeniser ceiling, n 1112): the 16 px token grid caps A at 0.81 even with a perfect answer.

**F. Edges and full resolution**
- Tested: icnr, convex, twostage, smooth5 readouts: fail; the 3×3 smoother earns its place in the recipe.
- Considering (top new lever): RGB image passed to the refiner as features for edge detail (TA: allowed, "may
  improve substantially"); Boundary IoU is about 0.08–0.10 at K4.

**G. Post-processing**
- Planned (N3): remove specks, fill holes <= 16 px, close short gaps (TA: allowed, "quite important").
- Tested: fill16 as a readout score (wave-3 table).
- Dropped: test-time flip averaging, threshold tuning, seed ensembles (handout: one core call per step,
  threshold 0.5, one checkpoint).

**H. Evaluation**
- In use: 3 seeds vs pooled placebo controls; paired tile bootstrap.
- Planned: spatial-block bootstrap (KL-004); one holdout comparison midway vs final; 30-worst-tiles gallery (N3).

## Background (25 Oct 2026)

Updated 25 Oct 2026. Technical options only; the team decides what to test and writes any report text.
The screen that tests most of these is `docs/superpowers/specs/2026-10-25-v2-screen-design.md` (rules: D018) and
`docs/superpowers/plans/2026-10-25-v2-screen.md`; results will be in `docs/SCREEN_RESULTS.md`.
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
