# Team meeting, 2026-11-03

Raw notes cleaned up and checked against the registers. Facts and pointers only; the team writes the report text.

Every idea raised is listed below with where it already lives (`IMPROVEMENT_IDEAS.md` theme letter, wave-4 track
`T*`, work package `N*`/`W*`), whether staff have cleared it (`STAFF_ANSWERS.md`), and what is actually new.
Most of the meeting restated work that is already tested, running or planned — three items are new, two are
already answered by a result, and two pointers in other docs are stale. Those are collected at the end.

## 1. Mask post-processing

Raised: road predictions look blocky rather than smooth; we could smooth pixels, fill holes and reconnect broken
road segments.

- **Allowed.** TA 2026-11-01: "You can do this clean-up. Usually we call it post-processing and yes they are
  quite important." Work package N3.
- **Already tested, and it is not a lever.** Theme G, track T1 (job 8396573, gridd4 seeds 11-13, 20 settings):
  the best setting, `T16_r0`, gains +0.0115 score points over raw masks, which is inside the pooled-control sd
  of 0.197. Gap closing is actively harmful at -0.11 to -0.23. Recorded verdict: **ship raw masks**.
- Hole filling specifically was considered and rejected in DECISIONS as "a change to the submitted predictor,
  not an honest model property". The pinhole lattice (KL-094) moves pooled A by only about 0.002-0.003, but it
  reverses the sign of the K1->K4 clDice and BoundaryIoU changes, so filling afterwards changes which component
  claims may be made rather than the headline score. Fixing the readout is the honest version; the readout arms
  (icnr, convex, twostage, smooth5) were tested in theme F and fail, except the 3x3 smoother already in the recipe.

Before anyone reopens this, read theme G: the measurement exists and is negative.

## 2. Input enrichment: mirroring, noise, brightness, sharpness

Raised: perturb the input — mirror it, add noise, change brightness or sharpness. One fixed perturbation gives
one variant; semi-random strength gives roughly twenty, so there is more to train on.

- **This is the strongest result we have.** Theme D: random d4 flips and rotations of the feature grid
  (`w3_gridd4`) is the best arm of wave 3 at 51.28, +0.72 over the pooled control, confirmed on every seed;
  flips only (`gridflip`) 51.02; re-encoded rotations (`rotcache`) 50.82. All three are confirmed. This closes
  KL-001, the "no feature augmentation in v1" limitation.
- **The semi-random version is already running.** Track T6, `w4s_enrich` — every change applied to every
  training image, random strength, real re-encoding. At 10 epochs it reads 50.044 / 49.912 / 49.759
  (s11/s12/s13, job 8398450), below `gridd4`. Not judged yet; cost is 0.73 s/step against 0.74 s/step cached,
  peak 25.2 GiB.
- **Training time only.** If the intent is to perturb inputs at *test* time and combine the predictions, that is
  test-time augmentation, which the handout forbids and theme G records as dropped, together with threshold
  tuning and seed ensembles.

## 3. Loop helper: a step counter

Raised: give the refiner a counter so it knows which iteration it is on.

- **Allowed.** TA 2026-11-01: "You may count your steps... you may save whatever you want and pass to the next
  round." The runner still never passes the total K, and prefix consistency still has to hold.
- **Already running.** Theme B, track T4: an embedding of `min(t, 8)` added to the global tokens, arm
  `w4s_stepcount` at 10 epochs, job 8400674.

## 4. Encoder

Raised: DINOv2 is published and staff may or may not be using it; we could change how many layers we take
features from, try DINOv3 (needs registration and a download), or fine-tune so it fits this dataset better.
Also: do part of the encoding as a separate pass, because we cannot hold much in memory.

- **Shipping our own encoder is allowed.** TA 2026-11-01: hand in the encoder or a script that downloads it; it
  must run on a 48 GB GPU; H0 parameters are reported but not judged.
- **Already planned.** Theme E, track T8 (W3): encoder A/B on a ~900-tile shard, covering DINOv2 last-4-layers,
  DINOv3-B/16 at 1024 px and optionally DINOv3-L. The DINOv3 licence still has to be accepted.
- **Fine-tuning is the open question.** Theme E lists LoRA fine-tuning of the encoder as "considering", and
  `STAFF_ANSWERS.md` lists encoder fine-tuning, the DINOv3 licence and multi-layer features under **not asked
  yet**. One email covers all three.
- Encoding as its own pass matches the staff-suggested order from the 2026-11-01 Piazza post: encode everything,
  release the encoder, then run the segmentation.
- Ceiling worth remembering: the tokeniser check (n 1112) shows the 16 px token grid caps A at 0.81 even with a
  perfect answer, so no encoder change lifts that bound by itself.

## 5. Data splits and cross-validation

Raised: the train/validation grouping is staff's and we are not bound by it; we could use everything, with k-fold
enrichment. Folds need grouping or clustering so the ratios match — a holdout that is all rural does not
resemble what it is validating, so the splits should be semi-random and balanced.

- **Allowed, and already decided.** Professor, 2026-11-02 (D030): the data is only grouped into training and
  validation, and we may use all of it and split it however we want. The owner's choice the same day: the quick
  screen keeps using dev; the final two or three candidates are compared by **five-fold cross-validation over
  all 4191 labelled tiles**, folds built from abutment neighbourhoods so no fold tests on a neighbour of its own
  training tiles, semi-random and balanced by domain and optionally by appearance cluster; the final model
  trains on all labelled data.
- **Consequence the meeting did not state: no untouched test set remains.** The reported estimate becomes the
  cross-validation score. Any report text promising a single holdout run needs editing, including the timeline
  row "Single holdout run; freeze checkpoint".
- Groundwork exists. Theme D, track T7: abutment graph with 6172 pairs (null 0), 55 components, 0 straddling
  Train pairs (job 8397668); region fold heads at oof A 0.5142 / 0.5172 (job 8397715). Built but not merged.

## 6. Separate strategies for urban and rural tiles

Raised: city tiles and remote tiles may want different strategies.

- **New — not in any register.**
- Constraint: we submit one set of weights, so this has to be something one checkpoint learns per tile, not two
  models selected by domain. Per-domain checkpoints would be an eligibility problem, not a tuning choice.
- The domain gap is measured and large. Theme D (P1/K0, s11): A4 is 0.65-0.72 on Train against 0.51 on dev, and
  the K0 gap is mostly rural, 0.575 against 0.356.

## 7. Repeat hard training tiles

Raised: some training tiles always have very low road prediction; we could feed those tiles several times.

- **New as stated**, though `subsetroad` (theme D) tested a related selection and failed or ran on s11 only.
- This is the one idea on the list that attacks the KL-018 floor directly. The miss rate for an empty first
  guess is monotone in how much road a tile holds: 69.6% below 2,000 road pixels (n 46), 59.4% at 2-8k (n 69),
  44.2% at 8-20k (n 147), 24.8% at 20-50k (n 206), 3.3% at 50-120k (n 210), 1.3% above (n 151)
  (`$TEAM/runs/analysis_2026-10-29_rrquiroz_kl018/empty_first_guess.json`). Low-road tiles are exactly the
  failure case, so weighting them up is the targeted version of this idea.
- Caveat from the same analysis: on dev, 24 of 25 hand-scored missed tiles are real misses with no visible road
  in the first guess, and the refiner cannot add road where the first guess is empty without an independent
  segmentation bypass. Oversampling can only help by changing what **H0** learns, not the refiner.

## 8. Transfer learning

Raised: take the earlier feature layers and add a classifier on top, or take the whole network and adapt it to
the data.

- Same open staff question as section 4 (fine-tuning). Theme E holds the H0 side as planned work (T7/W2): H0 with
  d4 augmentation, clDice mix, a slightly bigger head and optional FroFA feature jitter, after the region folds.

## Summary

**New from this meeting:** separate urban/rural strategies (section 6); repeating hard training tiles
(section 7); and the framing in section 2 that semi-random strength beats a single fixed perturbation, which T6
is already testing.

**Already answered by a result, so do not restart without reading first:** post-processing is no lever
(theme G, T1); the step counter is already running (theme B, T4); DINOv3 and multi-layer features are already
planned (theme E, T8).

**Ask staff, in one email:** encoder fine-tuning / LoRA, the DINOv3 licence, multi-layer features. All three are
on the `STAFF_ANSWERS.md` "not asked yet" list.

**Two stale pointers found while checking these notes:**

1. `IMPROVEMENT_IDEAS.md` theme D still says the Train/Val question is "Gated on staff for moves between Train
   and Val". D030 (professor, 2026-11-02) answered it; the line should point at `STAFF_ANSWERS.md` instead.
2. The region-fold work (theme D, T7) is on branch `feat/w4-folds` at `53bde44`, which is not on the remote and
   not in `main`. T10, the five-fold cross-validation, is meant to build on it.
