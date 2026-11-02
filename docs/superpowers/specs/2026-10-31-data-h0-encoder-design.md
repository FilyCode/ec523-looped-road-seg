Note 2026-11-02: order and dates superseded by docs/superpowers/plans/2026-11-02-wave4.md; the content of N1-N4 and W1-W4 is still referenced.

# Data, first guess and encoder: design (wave 4, for the December final)

Status: DRAFT 2026-10-31, owner choices of 2026-10-31 (interactive) recorded; staff answers pending (email
`$TEAM/staff_question_2026-10-29.md`, 10 questions). Replaces the gated tasks of
`docs/history/plans/2026-10-29-iterative-gain.md` (see that plan's outcome note) and follows D023
("refiner architecture screening stops").

Sources: findings `architect-setup-overlapping-claude-copilot-useage/.superpowers/findings/2026-10-31/`
`ec523-bestpractice-internal.md` (F1–F5) and `ec523-bestpractice-web.md` (rounds 1–3: F1.x, A1–A6, B1–B12,
R1–R15). Every effect size taken from the literature is an extrapolation to our setting (UNVERIFIED for roads,
frozen features, no RGB); only numbers with a job id or artifact below are ours.

## 1. Why

Our measurements say the refiner is not the bottleneck any more; generalisation from Train to dev is.

| Fact | Number | Artifact |
|---|---|---|
| Train vs dev fit at K4 (seed 11 only) | Train A4 .662 (k_final), .681 (k_nogate), .717 (w3_big); dev A4 .510 (k_nogate) | `$TEAM/runs/analysis_2026-10-30/trainfit_{train,dev}_v2s_*_s11.json`, n 2522 / 1112 |
| The gap is mostly rural | K0 Train rural .575 vs dev rural .356; urban .562 vs .523 | same files, `A.rural['0']`, `A.urban['0']` |
| Bigger refiner fits Train more, dev stays flat | w3_big Train A4 .717, dev score flat with the field | same; `SCREEN_RESULTS.md` |
| About 80 refiner arms sit in one 2.6-point band | dev score 48.7–51.3, seed SD 0.2–0.4 | findings internal F2 |
| Only on-the-fly feature augmentation cleared the placebos | dev score mean s11–13: w3_gridd4 51.28 (51.356 / 51.378 / 51.104); placebos 50.69, 50.46; k_final 50.52 | `$TEAM/runs/v2s_*_s1{1,2,3}/eval_dev/report.json` (wave-3 verdicts pending, array 8376975) |
| Longer training does not help | long60 49.09 vs base 49.42 (3 seeds each) | same |
| The 16-px token grid is not the limit | perfect answer at token resolution: A .8097 | job 8356570, `$TEAM/probes/ceil_token_full.txt`, n 1112 |
| The loop does not keep a perfect first guess | ground truth injected at step 1 drops to A .698 (K4), .635 (K8) | `gt_injection_v2s_k_nogate_s11.json` |
| H0 is weak and under-detects | dev K0 A .4646 (rural .356); skeleton recall .463 vs precision .788; mix-loss head .4798 | `$TEAM/runs/h0_v1_dinov2_b14_896/run.json` |
| Train folds leak across neighbours | abutting Train tiles fall into the other fold about 50% of the time (rural 135, urban 252 horizontal matches; null control 0) | findings internal F1b (scripts `f.py`, `f2.py`, to be copied into the repo, N1) |

Reading (UNVERIFIED until N1 and W1 run): the fold heads that produce the training y0 see neighbouring tiles,
so the refiner trains on a first guess that is better than the one it gets at test (Train rural empty first
guess 1% vs 19.4% on dev rural, KL-018); and Train districts differ from Val districts (KL-004). Both point at
the data side and at H0, not at the refiner.

## 2. Goals, non-goals, anti-goals

**Goals**

1. Measure the cheap, no-training levers on the current best recipe (k_final + gridd4): test-time d4 averaging,
   mask threshold, mask clean-up, seed ensemble; and look at the 30 worst dev tiles.
2. Make the training first guess honest: folds by spatial region instead of id blocks.
3. A better H0 (first guess) that the refiner starts from.
4. One decisive encoder A/B on a small shard with on-the-fly encoding (no cache), so a switch is decided on our
   own data.
5. A final-model recipe (fixed epochs, which data) frozen by G3 (Nov 8) as far as staff answers allow; the
   December model trained once.

**Non-goals**

- More refiner architecture arms (D023). The reference refiner is k_final + gridd4.
- RGB-guided upsamplers (LoftUp, JAFAR, AnyUp: all need the RGB image; web F3.1–F3.2), unless staff answer Q4
  yes; then a separate design.
- Encoder fine-tuning or LoRA (web F1.5) before staff answer Q2.
- Finer token grids, DINOv2 registers, bigger DINOv2 (web A2, A6, F1.3): each needs a full re-cache for an
  expected gain at or below +2 mIoU in the literature, and the ceiling probe says the grid is not binding.
- Remote-sensing foundation models (PANGAEA: they do not beat a UNet on high-res RGB; web A3).

**Anti-goals** (would be a failure even if it scores)

- Choosing among many variants on dev and quoting the winner's dev gain as "the improvement" (winner's curse; the
  holdout stays closed until the one final comparison, D003).
- Any new stored per-augmentation cache or per-run copy of shared data (D023; TA advice).
- Shipping anything whose rules staff have not confirmed (Q1–Q10).

## 3. Constraints

- Contract (`cli/README.md`): one shared `model.core`; the runner never passes K. Updated 2026-11-02 (owner,
  after the TA answers of 2026-11-01): the refiner may also see the RGB image (as part of the features) and keep
  a step count in z; mask post-processing is allowed. `cli/` is not edited.
- Disk: at most one feature cache at a time (26.4 GB for DINOv2-B at 896 px; DINOv3-L at 1024 px would be
  35.2 GB). The encoder A/B encodes on the fly and stores nothing but scores. An encoder switch builds the new
  cache and deletes the old one in the same step.
- Noise: placebo spread -0.61 to +0.05 score points per seed (`SCREEN_RESULTS.md` header); a gain counts only
  with 3 seeds against the pooled controls (D021). 5-epoch runs are used for screening large effects only
  (web R15, TA advice); the chosen option is confirmed at full length.
- Dates: G3 recipe frozen Nov 8; G4 checkpoint frozen Nov 29; final Dec 14–18. KL-004 spatial-block bootstrap
  before the final report claims (Nov 6).
- Jobs: the caller submits every job; at most 2 subagents at a time; runs from pinned worktrees.

## 4. Work packages

### N. No-training checks (cheap; staff answers decide only whether a lever may ship)

| Id | What | Input | Output | Cost |
|---|---|---|---|---|
| N1 | Neighbour-leak size: score the fold heads (K0) on Train tiles that have an abutting tile in the other fold vs tiles that do not, per domain | `oof_y0`, fold heads (`gpu_checks._fold_heads`), the abutment list from the auditor's edge matcher (copied into `scripts/`) | JSON: A per group and domain, n per group | ~0.1 GPU-h |
| N2 | Test-time d4 averaging on the cached grid (8 flips/rotations of the features, logits un-transformed and averaged at every step) and a mask threshold sweep 0.3–0.7; plus the 3-seed logit ensemble as the upper bound of averaging | k_final + gridd4 s11–13 | dev score per option; one global threshold (no per-domain threshold) | ~0.5 GPU-h |
| N3 | Mask clean-up (remove specks < T px, fill holes ≤ 16 px, close short gaps) on the K4 output; the 30 worst dev tiles as image + truth + y0 + K4 overlays | same | dev score per T; a gallery | CPU |
| N4 | Per-epoch dev curve: one reference run that saves a snapshot every 3 epochs, each scored on dev at K4 | k_final + gridd4, seed 11 | curve; the epoch count for the final model | ~2 GPU-h |

Decision use: N1 sizes the leak (decides how much W1 is worth). N2/N3 give the shipped inference options, each
only if its staff question (Q6 TTA, Q7 threshold, Q8 clean-up, Q9 ensemble) is answered yes. N4 fixes the
epoch budget (web B9, R4: fixed budget, no early stopping on dev).

### W1. Region-based folds

Build the abutment graph of the Train tiles (pixel edge matching, the KL-004 method), take connected components
(union-find), and assign whole components to the two folds, balanced by tile count and domain. Retrain the two
fold heads and regenerate `oof_y0`. Check: no abutting pair straddles the folds (count 0 by construction, and the
null-control count stays 0). Then one reference refiner on the new y0, 3 seeds.

Expected: a lower but honest Train K0, a train/test y0 distribution that matches better, and either a dev gain
or none. UNMEASURED; N1 gives its upper size first.

### W2. A better H0 (first guess)

On the region folds (W1):

- the same head trained with random d4 grid flips (the only augmentation with a measured gain, wave 3);
- the clDice-mix loss (measured +0.015 K0 on dev: .4798 vs .4646);
- a somewhat bigger head (for example 3 convolutions at 256 channels; size left to the builder);
- optional: channel-wise brightness/contrast on the cached tokens (FroFA, web F1.2b; small gains that shrink with
  more data; one flag, cheap).

Score K0 on dev, 3 seeds; keep the best variant only if it beats the current head beyond seed noise. Then one
reference refiner on it, 3 seeds. Note P3: the loop partly overwrites a good first guess, so a K0 gain may shrink
by K4; report both.

Shipping needs staff Q1 (a): our own H0 inside our adapter.

### W3. Encoder A/B on a shard, encoded on the fly

Shard: about 600 Train and 300 dev tiles (my call; the builder may change it within the 5-epoch budget), drawn
by region so the dev part has no Train neighbour. Each encoder is run on the fly in the training job; nothing is
cached.

| Arm | Encoder | Grid | Notes |
|---|---|---|---|
| E-ctl | DINOv2-B/14 at 896 px, last layer | 64×64×768 | today's features (control) |
| E-ml | DINOv2-B/14 at 896 px, last 4 layers concatenated (or projected to 768) | 64×64 | the DINOv2 paper's dense protocol (web F1.1, B1) |
| E-v3 | DINOv3-B/16 at 1024 px, web weights | 64×64 | same grid; better dense features in the paper (web A1, B11); licence and access to check first |
| E-v3L (optional) | DINOv3-L/16 at 1024 px, web or satellite weights | 64×64×1024 | web beat satellite on iSAID and LoveDA (web B12); +33% cache if chosen |

Measure: the H0 head (W2 recipe) trained 5 epochs per arm, K0 dev score on the shard, 3 seeds. Decision rule
(builder to pin the number before the run): switch only if an arm beats E-ctl on all 3 seeds by more than the
seed spread, staff Q1/Q3 allow shipping it, and its licence permits the hand-in. A switch then means: build that
one cache, delete the old one, retrain H0 and the reference refiner.

### W4. The final model

- Recipe: k_final + gridd4 refiner, the W2 H0 (if kept), the W3 encoder (if switched), the epoch count from N4,
  EMA 0.999 as today (`configs/refiner_v1.json`).
- Data: Train only, or Train + dev if staff answer Q10 yes (the largest data lever: +44% labelled tiles, web
  round 1 objection slot, R9). With Train + dev, the hyperparameters are frozen from the dev runs first and the
  holdout stays the only test.
- One holdout comparison against the midway model (strip s13), once (D003).
- Port into `cli/submission/` (KL-100).

## 5. Order and budget

1. N1–N3 now (no staff answer needed to measure). N4 with the next GPU slot.
2. W1 after N1 (if N1 shows no leak effect, W1 still runs: honest folds are the standard practice, web R2, but
   it moves after W2).
3. W2, then W3 (W3 reuses the W2 head recipe).
4. Staff answers fold in as they arrive: they decide which N-levers ship, whether W2/W3 can ship, and W4's data.
5. Recipe frozen by G3 (Nov 8); the final train once; holdout once.

GPU estimate (UNVERIFIED, from run.json means: a refiner run 1.1–1.5 GPU-h, the 4 H0 heads 0.54 GPU-h):
N ≈ 3 GPU-h; W1 ≈ 1 + 4.5 (3 refiner seeds); W2 ≈ 2 + 4.5; W3 ≈ 4 arms × 3 seeds × short runs plus encoding,
about 10 GPU-h (encoding cost per tile UNMEASURED); W4 ≈ 5. Total about 35 GPU-h, versus 255 GPU-h spent so far
on 235 runs.

## 6. Research findings: what we act on, what we drop

| Finding (source) | Action |
|---|---|
| Augment on the fly, do not store augmented copies (TA; Karpathy; web B8, R14) | done (D023); W2 adds d4 flips to H0 |
| Honest spatial splits; random tile splits inflate scores (web B4, R2; internal F1b) | N1, W1 |
| Look at the worst errors first (web R1) | N3 gallery |
| Fixed training budget, no early stopping on dev (web B9, R4) | N4 |
| TTA, ensembles, threshold, post-processing (web R10–R12) | N2, N3; shipping gated on Q6–Q9 |
| More data beats regularisers (web R9) | W4 Train + dev, gated on Q10 |
| Multi-layer features (DINOv2 paper +ms protocol, web F1.1, B1) | W3 arm E-ml |
| Better pretrained dense features without fine-tuning (DINOv3, web A1, B11, B12) | W3 arms E-v3, E-v3L |
| Simple heads generalise better on small data; capacity is not the lever (web F1.4, B3; our w3_big) | no capacity arms; W2 keeps the head small |
| Channel-wise feature brightness/contrast (FroFA, web F1.2b) | optional W2 flag |
| Re-tune learning rate per option (web R6) | W3 only, if two arms are within noise |
| EMA / weight averaging (web F1.6, R5) | already in use (EMA 0.999) |
| 5-epoch screens rank large effects only (web R15) | W3 uses them; confirm the winner at full length |
| LoRA / fine-tuning (web F1.5) | gated on Q2 |
| RGB edge branch, guided upsamplers (web F3.1–F3.2) | gated on Q4; separate design |
| Registers, larger DINOv2, finer grid, EO foundation models (web A2, A3, A6, F1.3) | dropped (full re-cache, small or no expected gain) |
| Published road IoU 62–72 is not our yardstick (random tile splits; web B5, F2.1) | do not compare in the report |

## 7. Staff questions and what each one unlocks

**Update 2026-11-01** (`docs/STAFF_ANSWERS.md`): the handout answers Q6, Q7, Q9 (not allowed: one core call per
step, threshold 0.5, one checkpoint) and Q10 (Train only; owner may still ask staff about all-data training), so
N2 is dropped from shipping (it may still run as a diagnostic) and W4 stays Train-only. The TA answered Q1 (own
encoder + H0 allowed; hand in or download; 48 GB GPU; H0 parameters reported, not judged), Q4 (RGB may be passed
to the refiner), Q5 (step counting allowed) and Q8 (post-processing allowed). Q2 (LoRA) and Q3 (DINOv3 licence,
multi-layer features) were not asked.

| Q | Topic | Unlocks |
|---|---|---|
| 1 | own encoder and H0 scored with our adapter | shipping W2, W3 |
| 2 | encoder fine-tuning / LoRA | a later LoRA design |
| 3 | DINOv3 licence, multi-layer features | shipping W3 arms E-v3, E-ml |
| 4 | RGB branch | a later RGB design |
| 5 | step count in the state | nothing in this wave (no step counter today) |
| 6 | TTA on the grid | shipping N2 d4 averaging |
| 7 | mask threshold | shipping N2 threshold |
| 8 | mask clean-up | shipping N3 |
| 9 | ensembles | shipping the seed ensemble |
| 10 | Train + Val for the final model | W4 data |

## 8. Left to the builder

- The exact shard draw and size in W3, the H0 head size in W2, the clean-up thresholds in N3.
- Where the per-epoch snapshots live and how they are deleted after scoring (N4; nothing kept but the scores and
  the chosen epoch).
- The numeric switch rule in W3, pinned in DECISIONS before the run.

## 8b. Calls made after the builder check (2026-10-31; owner to confirm while reading)

1. **Holdout and Train + dev.** Dev and holdout abut (KL-004: 477 of 1077 horizontal edge matches are dev to
   holdout), so a model trained on dev has no clean holdout. The one holdout comparison (D003) is therefore made
   with the final recipe trained on **Train only**, against the midway model. The Train + dev model (if Q10 is yes)
   is the hand-in only and gets no holdout number of its own; the report says so.
2. **W3 waits for staff Q1.** N, W1 and W2 come first anyway; W3 starts only if staff allow our own encoder in
   the adapter (Q1 a). If they say no, W3 is dropped and the encoder stays DINOv2-B/14.
3. **On-the-fly encoding is new code.** It reuses the DINOv2 encoder that builds the cache today
   (`roadseg/encoders/dinov2.py`); DINOv3 needs a loader, its licence read, and Hugging Face access (the weights
   are gated: the owner accepts the licence with their own account; compute nodes need the weights downloaded
   to `hf_cache` beforehand). The encoding cost per tile is measured in the first smoke job.
4. **W3 switch rule.** Arms are paired by seed (same shard, same data order). E-ctl's own spread over its 3 seeds
   at 5 epochs is the noise measure (the D021 pooled controls are for full refiner runs, not this). Exact
   threshold pinned in DECISIONS before the run (section 8).
5. **Order W1 → W2.** W2 always trains on the region folds; the current head is retrained on the same folds as its
   control. Region folds change `oof_y0`, so the reference refiner (k_final + gridd4) is re-run on the new y0 for 3
   seeds and becomes the new baseline; 51.28 is not compared across fold schemes. W3 measures H0 at K0 only, so it
   needs no refiner y0.
6. **K.** The runner never passes K to the model; the staff score evaluates A1, A2, A4 and stress A4 by running the
   loop 1, 2 and 4 times. "K4" in this spec is that evaluation point, not a setting inside the model.
7. **Disk.** Folder now 162.97 GB (`pquota`, 2026-10-31), class 1884 of 2300 GB. N4 snapshots are refiner
   weights (megabytes each) and are deleted after scoring; `oof_y0` is regenerated in place.

## 9. Register and decisions

New register rows when built: the fold leak until W1 lands; the encoder licence until read; any lever measured
but not shippable until staff answer. Decisions to record: the W3 switch rule (before the run), the epoch count
(after N4), the final data (after Q10).
