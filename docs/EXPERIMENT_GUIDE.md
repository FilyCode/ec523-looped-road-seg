# Experiment guide: what we built, what we tested, what we learned

A study and review guide for the team (status 6 Dec 2026, after the class leaderboard scored the shipped final
below the midway submission; Part 8 covers what was checked afterward). It explains every part of the
model and every test in plain words, for readers who know basic ML but not this project. For each step it answers
the same questions: **what it is, what changed, why we tried it, how we tested it, what came out, what we
conclude, and what to try next.**

This guide is not report text. The course AI policy says the team writes the report and slides in its own words;
use this guide to understand and check, then write. Numbers come from generated or re-derived files:
- `docs/REPORT_FACTS.md` section 0 (final model, controls, claim ledger; re-derived 29 Nov);
- `docs/REPORT_OVERVIEW.md` and `docs/figures/report/overview.csv` (all 205 trained arms);
- `docs/RESULTS_TABLES.md` (the October midway tests).

The per-arm tables in Part 5 are copied from `overview.csv` (main at `c78cbca`). Numbers marked "(recorded in Dxxx)"
are copied from that decision in `DECISIONS.md` and were not re-measured for this guide.

## Read this first (one page)

**The task.** Find roads in 1024 x 1024 aerial photos. A frozen encoder turns the photo into features, a small head
makes a first mask (y0), and one small shared network, the refiner, improves the mask in K steps by looking at the
features, its memory and its own current mask. Quality **A = 0.5 IoU + 0.3 clDice + 0.2 boundary IoU** (0 to 1).
**Score = 100 (0.2 A1 + 0.2 A2 + 0.4 A4 + 0.2 stress A4)**, where A1, A2, A4 are A after 1, 2, 4 steps and stress A4 is A
after 4 steps on corrupted photos. Example: IoU 0.60, clDice 0.75, boundary IoU 0.08 gives A = 0.30 + 0.225 + 0.016 =
0.541; if all four A were 0.541 the score would be 54.1.

**The model** (picture: `docs/figures/method_diagram_final.png`; details Part 3): frozen DINOv3-L vision transformer ->
64 x 64 grid of 1024-number features -> small conv head H0 -> first mask y0 -> a 3-block window-attention core (1.8 M
parameters) run K times, each time reading the features, its memory and its own mask and writing a bounded
correction; the photo itself sharpens each correction's edges.

**Four numbers and their scale.**
- Dev score along the adopted path: 49.4 (October) -> 54.3 (final recipe); optimistic, because dev chose every step.
- Held-out estimate of the final recipe: 57.9 (5-fold cross-validation; still post-selection; not comparable to dev).
- Looping beats a matched one-step model by +0.017 A at K4 (3/3 seeds).
- Noise: a change smaller than about 0.3 score (3-seed mean) or 0.6 (one seed) cannot be told from zero (Part 0).

**The story in six facts** (4.3): October's loop helped only at step 1 -> 205 arms screened, most inside noise ->
training the loop at many depths (prog16) made later steps useful -> looping now beats one step -> feeding back the mask
is worth about 0.008-0.013 A, partly a metric artefact -> the loop repairs occlusions step by step but cannot find
roads the first guess missed.

**Who did what** (4.4): Philipp: the core model, the screens and waves, the final recipe and model, most controls
(chapters A-E, G-J). Rocio: the encoder and first-guess track and the tests E0b, E3, E4 (cards A3, A4, F1-F8, the
DINOv3-L runs in G2 and H1-H2, J1), and the post-leaderboard checks (Part 8, K1-K3). Tony: core dropout (G7) and
the measurement of GPU training noise that sets the noise bar for every claim.

**Reading paths.** 10 minutes: this box, Part 1, 3.1, 4.2, 4.3. 30 minutes: add the story cards A1, A2, A3, B1, B15, D4,
D8, E1, F1, F3, F8, G2, G7, I1, I2, J1, J2, J5, J7, J8, K1-K3. Look-up: Part 5 by chapter; the other cards are
supporting or negative results.

**Decoder for codes used in the text.**

| code | meaning |
|---|---|
| D001-D065 | a numbered decision in `DECISIONS.md` (look-up only) |
| KL-001-KL-159 | a numbered entry in the known-limitations register `docs/KNOWN_LIMITATIONS.md` (look-up only) |
| wave, w2-w11 | a batch of experiments run together; arm names carry it (`v2s_w3_...` = wave 3; `w4s`, `w5e`, `w5k`, `w5s` = short 10-epoch screens; `w5f` = 30 epochs; `w5g` = final schedule) |
| arm-name parts | `_v3l` = DINOv3-L encoder; `_e60s33` = 60-epoch schedule stopped at 33; `_k1` = trained for one step; `k_...` = a leave-one-out from the kitchen combination; `_val_like` / `vl` = val_like first guess; `tblst800_` = Tony's arm; `_s11` = seed 11 |
| A, A1, A4 | quality A, and A after 1 or 4 steps |
| card letters | Part 5 cards are numbered by chapter (A1, B3, ...). Not to be confused with: the quality A; controls A, B, C (October one-step, one-big-step and untied models); hypotheses E0-E3 (card E1 is "training length", hypothesis E1 is card A7); the D4 flip group (card D4) and decision D004; H0 (the first-guess head) vs the H1-H4 first-guess ideas of Rocio's track. Part 6's cards are J1-J9 (controls on the final recipe); Part 8's are K1-K3 (post-leaderboard checks) |

## Contents

- Part 0. How to read the numbers
- Part 1. The task and how it is scored
- Part 2. Data, splits and how we kept comparisons fair
- Part 3. The architecture, piece by piece
- Part 4. The story at a glance (every adopted step)
- Part 5. Every test, one card each (what, why, how, result, conclusion, next)
- Part 6. Does the loop really work? The controls on the final model
- Part 7. Honest limits, open questions and what to try next
- Part 8. After the leaderboard: the all-data decision revisited
- Part 9. Figure map and glossary

---

## Part 0. How to read the numbers

**Two scales.** The quality of one prediction is **A**, a number between 0 and 1 (higher is better). The staff
**score** is a weighted mix of A values, times 100, so it runs from 0 to 100. A change of "+0.70 score" means 0.70
points on that 0-100 scale. A change of "+0.0125 A" is about 1.25 points of A on a 0-100 scale, but A and score are
not the same thing (Part 1).

**Arm.** One training configuration, for example "the recipe plus a 7x7 convolution". Each arm was trained with up to
three random seeds (11, 12, 13). A seed fixes the random initial weights and the order of the training data.

**Control.** The arm the change is compared against: usually the same recipe without the change.

**Δ (delta) vs control.** For each seed, arm score minus control score with the same seed; then the mean over seeds.
Comparing seed with seed ("paired") removes part of the randomness.

**How big is noise?** This is the most important yardstick in the whole project:
- the same recipe with seeds 11, 12, 13 differs by a standard deviation of about 0.06-0.27 score;
- the same seed trained twice on a GPU differs by up to 0.63 score (GPU arithmetic is not exactly repeatable;
  Tony's KL-150);
- "placebo" arms, which change nothing that should matter, landed between -0.280 and +0.169 score
  away from their control (15 placebo arms, Part 5 card "Placebo arms").

So a Δ of a few tenths of a point is **inside noise**: we cannot tell it from zero. Tony measured the rerun noise by
training the same seed twice (card G7). The different bars used in this guide fit together like this:

| bar | where it comes from | used for |
|---|---|---|
| 0.63 score | the same seed trained twice (KL-150) | a single-seed difference must be larger than about 0.6 to mean anything |
| about 0.3 score | 0.6 divided by the square root of 3, for a mean over 3 seeds | a 3-seed mean Δ, positive on all 3 seeds, larger than about 0.3 is convincing |
| 0.25 score | the screen's "removable" margin (half the October seed range, D018) | a part may be removed if dropping it costs less than 0.25 on average |
| 2 SE | standard statistics | a difference under 2 SE is weak evidence |

Three adopted steps (colour enrichment +0.086, hole loss with lr +0.231, Tversky +0.130) are below the 0.3 bar: they were
adopted because they were positive on 3/3 seeds and cheap, and the owner or the CV kept them. Treat them as weak.

**SE.** Standard error of a mean: how much the mean itself would wobble if we repeated the experiment. A difference of
less than about 2 SE is weak evidence.

**Verdict words in the tables.**
- *adopted*: became part of the recipe at that step;
- *change adopted*: this exact arm was not adopted, but the same change was adopted later (often on another base);
- *removal adopted*: removing this part was adopted;
- *not adopted*: tried and dropped;
- *control*: a reference or placebo run, not a candidate;
- *pending*: the run has no staff score (an ablated model, one with a part switched off, cannot be scored), see its card.

Note: *change adopted* can sit on an arm that lost; it only says the same change was adopted later in another form
(for example 60 epochs, later adopted with a stop at epoch 33). The verdict words come from the generator of
`docs/REPORT_OVERVIEW.md`; the October controls A, B and C show as *not adopted* there, although they are controls.

**Dev numbers are selection-time numbers.** We used the same 1112 dev tiles to choose every one of about 200 arms. The
winner of many comparisons on one set looks better on that set than it really is (the "winner's curse"). That is why
the held-out estimate of the final recipe is the 5-fold cross-validation (Part 2), and why small dev gains are
reported as weak.

---

## Part 1. The task and how it is scored

### What the course project asks (Project A, "looped refinement")

Find the roads in aerial photos. Each input is a 1024 x 1024 pixel RGB tile; the output is a mask of the same size:
1 for road, 0 for not road.

The staff fix the shape of the solution:
1. An **encoder E** turns the photo into features. It is frozen: its weights never change.
2. A small **first-guess head H0** turns the features into a first mask, called **y0** ("K = 0").
3. A **refiner** improves the mask in **K steps** with one shared network: first `initialize(features, y0)` gives a
   state z, then `step(features, z, y)` returns a new state and a new mask, K times. The same weights are used at
   every step; that is what "looped" means.

**The two training stages.** H0 is trained first, on its own, and then frozen; the refiner is trained afterwards on
y0 from frozen H0 heads. The memory z is like the hidden state of an RNN: one 192-number vector per grid cell (plus 4
global ones), carried from step to step.

The project question is whether a small network that looks at its own answer again and again can beat a single
pass, and how that looping behaves.

Staff rules we had to keep:
- one shared core, called once per step; the model is never told K;
- prefix consistency: running K = 4 must give exactly the first four steps of a K = 8 run;
- one checkpoint, threshold 0.5 (logit 0), no test-time augmentation, no ensembles, no threshold tuning;
- the encoder and H0 may be our own (professor, Oct-Nov; `docs/STAFF_ANSWERS.md`).

**Logits.** The model outputs a number per pixel, a logit. Positive means road, negative means not road; the
probability of road is sigmoid(logit). The mask is "logit > 0".

### How the staff measure quality

For one set of tiles, quality is

**A = 0.5 · IoU + 0.3 · clDice + 0.2 · boundary IoU**

- **IoU** (intersection over union): road pixels that both prediction and truth mark, divided by pixels that either
  marks. Counts are pooled over all tiles. It rewards getting the area right.
- **clDice** (centreline Dice): both masks are thinned to 1-pixel skeletons (centrelines). It checks how much of the
  predicted skeleton lies inside the true road (precision) and how much of the true skeleton lies inside the
  predicted road (recall), and takes their harmonic mean. It rewards connected, complete roads: a road with one gap
  loses little IoU but loses clDice.
- **Boundary IoU**: IoU computed only on thin bands along the edges of the two masks. It rewards exact edges. Ours is
  low (about 0.07-0.10) because the encoder sees the image in 16 x 16 pixel patches, so edges are coarse.

The staff **score** combines several runs of the same model:

**score = 100 · (0.2 · A(K=1) + 0.2 · A(K=2) + 0.4 · A(K=4) + 0.2 · stress A(K=4))**

- It rewards a model that is already good after 1 and 2 steps, best at 4 steps, and robust.
- **Stress A** is A on corrupted copies of the test images made by the staff tool `make_stress`: occlusion boxes,
  shadows and blur (details in Part 9). It tests whether looping repairs damaged regions.
- The staff also run two **interventions** on a trained model: *reset-state* (before every step the memory z is thrown
  away and rebuilt from the image, as at the start) and *no-mask-feedback* (every step is shown y0 instead of the
  latest mask, so corrections cannot add up). They show whether the model uses its memory and its own answer
  (`cli/predict.py:predict_tensor`).

On the staff leaderboard the staff baseline is about 28 and our midway model scored about 45 (owner's numbers,
`docs/STAFF_ANSWERS.md`). Leaderboard scores are on the staff test set, so they are not comparable with our dev
scores.

---

## Part 2. Data, splits and how we kept comparisons fair

### What it is

- **Train**: 2522 labelled tiles. **Val**: 1669 labelled tiles. Two kinds of scene: urban and rural.
- We split Val by tile into **dev** (1112 tiles; used to tune and compare everything) and **holdout** (557 tiles;
  meant to stay untouched). Split seed 20261014, file `splits/roadseg_v1.csv`.
- 283 of the 1112 dev tiles (25%) contain no road at all.

### What changed later, and why

On 2 Nov the professor allowed us to use all labelled data (D030). So the final model trains on all 4191 tiles, and
the holdout is no longer untouched. To still have an honest estimate, we used **5-fold cross-validation (CV)**: split
all 4191 tiles into 5 groups ("folds"), train 5 times on four folds, and score each time on the fifth.

**Neighbourhood folds.** Neighbouring tiles look alike (same road continues over the border). If a tile is in
training and its neighbour in the test fold, the test is too easy. So groups of tiles that touch each other
("abutment components" in the code) always go into the same fold (`splits/cv5_v1.json`, D033; 0 of 6172 touching pairs are split).

### How we kept comparisons fair (the method)

1. **Three seeds per arm** and paired Δ (Part 0).
2. **Placebo arms** to measure the noise of a "nothing" change. From wave 3 on, an arm was judged against the pooled
   controls: its reference plus two placebos, 3 seeds each (D021).
3. **Rules fixed before the runs** ("pre-registration", D009, D018, D021, D026, D037, D039): what counts as a pass was
   written down before the numbers existed, so we could not move the bar afterwards.
4. **Short screens.** Many ideas were first trained for 10 epochs instead of 30; only arms that were "not worse" went
   to full length (D026). This saved GPU time.
5. **Out-of-fold first guesses.** While training the refiner, y0 comes from H0 heads that did not see that tile. A head
   that had memorised a tile would give an unrealistically good y0, and the refiner would learn on easier inputs than
   it gets at test time.
6. **Same evaluator for everything.** Every number goes through the staff evaluator (`cli/`), and a separate rerun
   reproduced the stress A4 exactly, so evaluation adds no noise; the noise is in training.

---

## Part 3. The architecture, piece by piece

This part describes the **final model** (handed in 29 Nov, D063). Where the midway model (2 Nov) differed, a short
note says so; the full list of changes is in 3.8. Code: `cli/submission/refiner.py` (`LoopRefiner`, the v1 core),
`cli/submission/v2.py` (`V2Refiner`, the additions), `cli/submission/model.py` (`RECIPE`), encoder wrapper
`roadseg/encoders/side_v3l.py`, first-guess head `roadseg/encoders/dinov2.py:H0Head`. Parameter counts below were
measured from the code (`build_refiner(1024)`, 1 Dec).

### 3.1 The big picture

The drawn version is `docs/figures/method_diagram_final.png` (generated from the code by `scripts/method_diagram.py`).
Trained by us: H0 and the refiner (marked *). Frozen: the encoder.

```
 aerial photo, 1024 x 1024 pixels, RGB --------------------------------------+
        |                                                                    | (photo, for sharp edges)
        v                                                                    |
 [E] encoder: DINOv3-L/16, frozen, about 300 M parameters                    |
        |   output: a 64 x 64 grid of feature vectors, 1024 numbers each     |
        |   (one vector per 16 x 16-pixel patch)                             |
        +------------------------------+                                     |
        |                              v                                     |
        |          [H0]* first-guess head, 1.33 M parameters                 |
        |               output: y0 = road logits for every pixel ("K = 0")   |
        |                              |                                     |
        v  (features re-read           v                                     |
        |   at every step)    y starts as y0                                 |
 [R]* looped refiner, 1.80 M parameters, one shared core   <-----------------+
        z = initialize(features, y0)
        +--> z, y = step(features, z, y) --+
        |                                  |   repeat K times (staff score uses K = 1, 2, 4)
        +----------------------------------+
        |
        v
 final logits y_K  ->  mask = (y_K > 0)
```

Three ideas carry the design:
1. **Reuse a strong frozen encoder.** Learning to "see" roads from 4191 tiles is hard; a model pre-trained on a
   huge image collection already sees roads, buildings and textures. We only train small parts on top.
2. **Make a cheap first guess, then improve it.** H0 is a quick, local guess. The refiner looks at the whole
   picture and at its own current answer and corrects mistakes, step by step.
3. **Loop one shared network.** The same refiner weights run at every step. It learns one general "look and fix"
   operation rather than a fixed pipeline of different layers.

### 3.2 The encoder E (frozen DINOv3-L/16)

**What it is.** A Vision Transformer, size "Large", from Meta's DINOv3 family (`timm/vit_large_patch16_dinov3.lvd1689m`).
It was pre-trained without labels ("self-supervised") on about 1.7 billion web images. It cuts the image into
16 x 16-pixel patches; at 1024 px input that gives 64 x 64 = 4096 patches. Each patch becomes a token, and the
transformer layers let every patch look at every other one. The output is one 1024-number vector per patch: a
description of that patch in the context of the whole tile. The weight file is about 1.2 GB (about 300 M
parameters at 4 bytes each).

**How we use it.** Frozen: we never change its weights. Because it never changes, we ran it once over every tile and
cached the features on disk (fp16). Most experiments then read features from disk instead of running the big network,
which made screening cheap. The exception is colour enrichment (3.7), which changes the photo and must re-run the
encoder on every batch; the final recipe uses it, so the final model was trained with the encoder running on the fly.

**Why this encoder.** We started with DINOv2-B/14 at 896 px (768 numbers per patch, also a 64 x 64 grid; D002). An
encoder test (D035, D041) and the full recipe test (D046) found DINOv3-L/16 better: +0.961 score on the recipe of
the time, 3/3 seeds (card "DINOv3-L encoder", Part 5). Inputs at 2048 px did not help (card "2048 px input").

**What it cannot do.** Its resolution is the 16-pixel patch. Fine edges (a road border inside a patch) are only
weakly encoded, which is why boundary IoU stays low and why we added an RGB path to the refiner (3.4, part 6).

### 3.3 The first-guess head H0

**What it is.** A small convolutional network on the 64 x 64 feature grid (`H0Head`):

| layer | shape | job |
|---|---|---|
| Conv 3x3, 1024 -> 128 channels, GroupNorm, GELU | 64 x 64 x 128 | mix each patch with its 8 neighbours, compress |
| Conv 3x3, 128 -> 128, GroupNorm, GELU | 64 x 64 x 128 | one more local mixing layer |
| Conv 1x1, 128 -> 1 | 64 x 64 x 1 | one road logit per patch |
| bilinear upsampling x16 | 1024 x 1024 | a logit per pixel: this is y0 |

1,328,001 parameters. H0 itself only mixes a 5 x 5-patch neighbourhood (80 x 80 px). The DINO features already carry
some whole-tile context, but H0 cannot reason further about it ("this line continues 300 px away, so the gap here is
probably road"), and its output is blurry at patch scale. That reasoning is the refiner's job.

**Which H0 the final model uses.** `baseline_h0_cv5_v1_all`, trained on all 4191 labelled tiles (D045, D052). On dev,
the Train-only DINOv3-L head (`baseline_h0_v1`) has A = 0.4883; the DINOv2 midway head had 0.4646.

**H0 during refiner training.** The refiner must learn to fix realistic mistakes. If y0 for a training tile came from
a head that had trained on that same tile, y0 would be too good. So training y0 always comes from "out-of-fold"
heads that never saw the tile (`roadseg/train.py:oof_y0`; for the final model, the CV heads of D033/D052).

### 3.4 The refiner, step by step

**Tokens.** The refiner works on the same 64 x 64 grid as the features. Each grid cell is a **token**: a vector of
d = 192 numbers describing one 16 x 16-pixel patch. There are also 4 **global tokens**: learned vectors that do not
belong to any place; they collect and spread information about the whole tile. So the refiner's working memory is
4096 + 4 = 4100 vectors of 192 numbers.

**initialize(features, y0)** builds the starting memory z0:
- each 1024-number feature vector is compressed to 192 numbers by a 1x1 convolution plus GroupNorm (`fproj`,
  197,184 parameters): the "image context" tokens;
- the 4 learned global tokens are appended.

**step(features, z, y)**: one refinement step. Shapes for one tile in brackets.

1. **Read the current answer (answer tokeniser).** The current logits y [1024 x 1024] are squashed with tanh(y/4) to
   the range -1..1. `PixelUnshuffle(16)` cuts the map into 4096 blocks of 16 x 16 = 256 values, one block per token,
   and a linear layer (256 -> 192, 49,344 parameters) turns each block into a 192-number "answer token". So each
   token knows exactly which of its 256 pixels are currently road, not just how much road.
   *Why:* the refiner must see its own answer in detail to fix it. The October test E1 tried a cheaper version
   (only the average per block, "avgpool"); it scored lower (card "E1 avgpool tokeniser").
2. **Combine memory, image and answer.** For every grid token: x = z (memory from the last step) + image context
   (recomputed from the features at every step) + answer token. The global tokens carry only their memory.
   *Why addition:* it is the cheapest way to give one token all three sources; the core learns to separate them.
   (At step 1 the image context is therefore counted twice: once inside z0 and once added here. This is how the code
   works, and it is harmless because the core learns with it.)
3. **Run the shared core (3 transformer blocks).** This is the "thinking" part, 1,503,186 parameters, the same weights
   at every step. Each block does, in order:
   - a. **Local mixer** (`LocalMix`, "dw7", 47,040 parameters): LayerNorm, then a depthwise 7 x 7 convolution over the
     token grid, then a linear layer, added back to the token. Each token looks at its 7 x 7-token neighbourhood
     (112 x 112 px). *Why:* roads are long, thin, continuous lines; local smoothing along neighbours helps close gaps.
     It starts at zero (zero-initialised output), so adding it could not hurt at the start of training.
   - b. **Window attention** (6 heads): the grid is cut into 8 x 8-token windows (128 x 128 px). Each token compares
     itself with the 64 tokens of its window and the 4 global tokens and takes a weighted mix of them (attention).
     A learned "relative position bias" tells it where the others sit. Every second block shifts the windows by 4
     tokens, so information crosses window borders (the Swin Transformer trick). *Why windows:* full attention over
     4096 tokens would cost 4096 x 4096 comparisons per head; windows cut that by a factor of 64.
   - c. **Global tokens** (b and c are the two halves of one attention layer: grid tokens read from their window plus
     the global tokens, and in parallel the global tokens read from everything) attend to all 4096 grid tokens and to each other, so after a block they summarise the whole
     tile. Every window reads the global tokens too, so information gathered in one block reaches every window in the
     next block: with 3 blocks, news from one corner of the tile reaches the other within a single step.
   - d. **MixFFN** (303,552 parameters): the usual transformer MLP (192 -> 768 -> 192 numbers) with a depthwise 3 x 3
     convolution in the middle, so this layer also mixes neighbours (from SegFormer).
   Each sub-layer uses LayerNorm before it and a residual connection around it; a final LayerNorm closes the core.
   The output of the core is the **new memory z**. It is passed to the next step. That is the "state" the staff
   reset-state intervention throws away.
4. **Write a correction (readout).** A linear layer turns each token into 256 numbers (192 -> 256, 49,408
   parameters), and `PixelShuffle(16)` lays them out as that token's 16 x 16 pixels. The result is a full-resolution
   correction map **delta** [1024 x 1024]. The readout starts with tiny weights (std 1e-4), so an untrained refiner
   leaves y0 almost unchanged (D004).
5. **Smooth the correction.** delta = delta + Conv3x3(delta): one learned 3 x 3 filter, 10 parameters, starting at
   zero. *Why:* the readout writes each 16 x 16 block from a different token, so block edges can show; a small filter
   softens them (card "Smoother").
6. **Use the photo for sharp edges (RGB readout, `RGBGuide`, 2,912 parameters).** Once per image (in `initialize`), a
   small conv stem (3 -> 16 -> 16 channels, 3 x 3 kernels) reads the full-resolution RGB photo and stores a 16-channel
   "guide" map in the state. At every step: delta = delta + Conv3x3(guide x delta), where "guide x delta" multiplies each
   of the 16 guide channels by the 1-channel delta, and the 3 x 3 convolution maps the 16 channels back to 1. Because the guide is multiplied
   by delta, the photo can only reshape a correction the core already wants to make; it cannot paint road by itself
   (where delta is 0 in a whole 3 x 3 neighbourhood the term is 0; at most it extends a correction by one pixel). The photo never becomes a token; the core never sees it. *Why:* the encoder sees
   16-pixel patches; the photo has exact edges. This is a learned version of a "guided filter" (a classic filter that uses a photo to sharpen a blurry map). Staff allowed RGB in
   the refiner (TA, 1 Nov). Effect: +0.310 score, growing with K (card "RGB readout").
7. **Update the answer, with a speed limit.** y_new = y + 4 · tanh(delta / 4). tanh caps the change: one step can move a
   logit by at most 4 (enough to flip an uncertain pixel, not enough to overrule a very confident one in one go).
   After K steps a logit can have moved at most 4K from y0. *Why:* stability; an unbounded update could explode when
   looped many times.

The step returns (new z, new y). The staff runner calls it K times.

**What the model does not know.** It is never told K or how many steps are left (staff rule; a step counter was
allowed later but did not help, card "Step counter"). It must therefore produce a good answer at every step: this is
why training puts a loss on several steps (3.7).

### 3.5 Parameters (measured)

| part | parameters | share |
|---|---:|---:|
| image context `fproj` (1x1 conv 1024 -> 192, GroupNorm) | 197,184 | 10.9% |
| answer tokeniser `ytok` (Linear 256 -> 192) | 49,344 | 2.7% |
| global tokens (4 x 192) | 768 | 0.04% |
| shared core: 3 blocks x 500,934 + final LayerNorm 384 | 1,503,186 | 83.4% |
| - per block: attention q/k/v 111,168, output projection 37,056, MixFFN 303,552, local mixer 47,040, LayerNorms 768, relative position bias 1,350 | | |
| readout (Linear 192 -> 256) | 49,408 | 2.7% |
| smoother (3x3 conv) | 10 | |
| RGB guide | 2,912 | 0.2% |
| **refiner total** | **1,802,812** | |
| first-guess head H0 | 1,328,001 | |
| encoder (frozen, not trained) | about 300 M | |

The trainable model is tiny next to the encoder: about 3.1 M trained parameters on top of 300 M frozen ones. The
midway refiner (DINOv2 features, 768 channels, v1 core) had 1,586,578 parameters.

### 3.6 A known artefact: the pinhole lattice

**What it is.** From step 1 on, the refiner's masks have tiny holes (2 x 2 pixels) inside roads, at one fixed spot in
every 16 x 16 block. Over the 1112 dev tiles the final recipe leaves about 49,000 holes of at most 16 px at K4 (81 at
K0, 4,000-5,000 at K1, 64,000-69,000 at K8); 96-97% of their pixels sit at that one 2 x 2 spot (4 of the 256 positions
in a block). The spot differs between seeds: rows 10-11 / columns 4-5 for seed 11, rows 14-15 / columns 8-9 for seed
12, rows 10-11 / columns 6-7 for seed 13 (`docs/results/final_recipe_w9/holefill_pinholes_w9_nofb_untied.json`,
`hole_px_hist16`; KL-094, KL-152).

**Why it happens: not determined.** Two facts constrain it. The readout writes each pixel of a block with its own
weight row, and the same rows are used for every block, so any bias at one position repeats in every block. But the
lattice is mostly a product of the loop with mask feedback: it is absent at K0, grows with K, and the model retrained
without feedback has far fewer holes (about 10,000) with no dominant spot (top-4 share 0.50-0.56). So it is not
simply "a readout defect". Smoothing and other readouts did not remove it (cards "Smoother", "Alternative readouts").

**Why it matters.** The staff metric rewards it. Three steps: (1) clDice thins the mask to a 1-pixel centreline.
(2) A road full of tiny holes thins to a mesh: the centreline goes around every hole, so there is much more of it, and
it all lies inside the true road. (3) So skeleton precision and clDice go up; the hole edges lower boundary IoU; A goes
up overall. Filling the holes lowers A for every model (KL-152). With feedback, the predicted skeleton is
2.1 times the true skeleton length; without feedback 1.2 times. About 39% of the measured value of mask feedback is
this artefact (Part 6). So the report should not present the lattice only as a defect, and should not present
the clDice gain as "better connectivity" without this caveat.

### 3.7 How the model is trained (the final recipe, `run.json` of the final model)

Each item below says what it is and why it is there; Part 5 has the test behind each.

**Data per epoch.** All 4191 labelled tiles (final model; CV rounds use four folds). 25% of the time a tile is replaced
by a **stress copy** (the staff corruption with seed 1001: occlusion, shadow or blur), labels unchanged
(`stress_fraction` 0.25), so the model practises repairing damage. Batch size 8, full 1024 px tiles (no crops,
D008).

**Augmentation.**
- **D4 grid flips** (`grid_flip`, p 0.5 per batch): mirror or rotate the 64 x 64 feature grid, the labels and the
  photo together, by one of the 7 non-identity flips and rotations. The flip is applied to the features after
  encoding, so the encoder is not re-run for it (when it was introduced, on cached DINOv2 features, this made it a
  very cheap augmentation). (Moving the grid does not mirror the content inside each patch, so it is an approximation; it still
  helped: card "Grid flips".)
- **Colour enrichment** (`enrich`): random brightness, contrast, saturation, hue, noise and blur on the photo, then the
  encoder is re-run on the changed photo. *Why:* dev tiles have a different colour cast from Train (D043).
- **First-guess noise** (`y0_noise`, p 0.5): damage y0 on purpose: erase squares of road, cut short gaps into roads,
  draw false thin road lines, or (10% of the time) wipe the whole guess. *Why:* teaches the refiner to repair the kinds
  of mistakes H0 makes, including an empty guess.

**Unrolling.** In each training batch the refiner runs 4 steps (with probability 0.1, 6 steps). The loss is a weighted
sum over steps (weights 0.2 / 0.2 / 0.1 / 0.5; for 6 steps 0.2 / 0.2 / 0.1 / 0.4 / 0.05 / 0.05). Gradients flow back
through all steps ("backpropagation through the loop"). *Why weights on early steps:* the score uses K = 1 and 2 too.

**Loss per step** (`roadseg/losses.py`):
- **BCE** (binary cross-entropy, weight 1.0): the standard per-pixel loss.
- **Lovász hinge** (weight 1.0): a smooth stand-in for IoU, so the model optimises overlap directly.
- **Soft clDice** (weight 0.5, 16 thinning iterations): a differentiable version of the clDice metric; rewards
  connected centrelines.
- **Tversky** (weight 1.0, alpha 0.3, beta 0.7): 1 - TP / (TP + 0.3 · FP + 0.7 · FN). It punishes missed road (FN)
  more than false road (FP). *Why:* our main error is missed roads (card "Tversky").
- **Interior "hole" loss** (lam 2, r 2): an extra "this should be road" push on pixels whose whole 5 x 5
  neighbourhood is road (road interiors). It was meant to fill the pinholes; it helped the score but did not reduce
  the holes (KL-146), so why it helps is not known (card "Hole loss").

**Extra training signals** (not part of the model at test time):
- **Orientation head** (`aux.orient_w` 0.5): a small training-only head reads the core's tokens and must predict the
  local road direction in 18 bins of 10°. *Why:* forces the memory to encode road direction, which helps connect gaps
  (Batra et al. 2019; card "Orientation loss").
- **Progress loss "prog16"** (`progress`: m 16, window 4, alpha 0.5): half of the loss comes from a different exercise.
  Run the loop n steps without gradients (n random, 0-15), then k more steps with gradients (k random, at most 4,
  n + k at most 16), and score only the last step. *Why:* the model is trained to stay good at depths up to 16, not
  only at 4, and cannot rely on knowing the step number. This was the key fix for "later steps add nothing" (cards
  "Progress loss" and "prog16").

**Optimiser and schedule.** AdamW, learning rate 5e-4, weight decay 0.05, 500 warm-up steps, then a cosine decay
planned over 60 epochs, but the final model **stops after epoch 21** (the learning rate is then still high on the
curve; the pre-registered one-SE rule, KL-160). The recipe's dev runs and the earlier final (2nd submission) stopped
after epoch 33 (D040, D062). Gradient clipping at norm 1.0. The saved model is an **EMA** (exponential moving average,
decay 0.999) of the weights, which is smoother than the last raw weights. Seed 11. One GPU, 4.1 hours
(`cv5_w12_final_tversky_e60s21_hedge_s11`; the epoch-33 run took 6.9 hours, job 8993428).

### 3.8 Midway model vs final model

| part | midway model (strip, seed 13, 2 Nov, D020) | final model (6th submission, 10 Dec; recipe D063) |
|---|---|---|
| encoder | DINOv2-B/14 at 896 px, 768-number features | DINOv3-L/16 at 1024 px, 1024-number features |
| first guess H0 | Train-only DINOv2 head (A 0.4646 on dev) | all-data DINOv3-L head |
| local mixer | strip convolutions (1 x 15 plus 15 x 1) | 7 x 7 depthwise (dw7) |
| block MLP | plain MLP | MixFFN |
| smoother, RGB readout | no | yes |
| loss | BCE + Lovász + clDice | + Tversky + hole loss + orientation head + prog16 progress loss |
| augmentation | none | first-guess noise, D4 grid flips, colour enrichment |
| learning rate, schedule | 3e-4, 30 epochs | 5e-4, 60-epoch cosine stopped at 21 (33 in the 2nd submission) |
| training tiles | Train (2522) | all labelled (4191) |
| dev score (3 seeds) | 50.120 (strip arm) | not measurable: dev is in its training set; the same recipe trained without dev scores 54.301 on dev; CV estimate 57.9 |

### 3.9 The hand-in package

`$TEAM/handin/final_check_9020277/package.zip` (11.1 MiB): our H0 head, the refiner, `infer.py`, the DINOv3 licence and
"Built with DINOv3". The 1.2 GB encoder is not bundled: `infer.py` downloads a pinned revision from Hugging Face or
takes `--encoder-weights`, and refuses a file whose tensor hash differs (D064). Checks: the package's masks equal
the evaluator's masks pixel for pixel at K = 0, 1, 2, 4, 8 on 10 dev tiles (jobs 8996657, 8996939, 9020277), and the
download path gives the same masks (job 9020386). Limitation: the grader needs network access or the encoder file
(KL-157).

---

## Part 4. The story at a glance

### 4.1 Timeline

| when | what happened | decisions |
|---|---|---|
| 6-22 Oct | Set-up: frozen DINOv2 encoder, H0, refiner v1. Hypotheses and controls written down (E1-E3 and control B registered; E0 a retrospective record; control C exploratory; see chapter A) | D001-D016 |
| 23-25 Oct | October tests: the loop helps over y0, but the whole gain comes at step 1; one-step controls match it | Part 5 chapter A |
| 25-28 Oct | v2 screen: 36 one-change arms plus 2 combinations; wave 2 tests the best combination ("kitchen") by leaving one part out at a time | D018, D020 |
| 2 Nov | Midway hand-in: v1 + strip convolutions (seed 13) | D020 |
| 29 Oct-2 Nov | Wave 3: 32 arms on the improved base, judged against placebo arms; D4 grid flips win | D021-D025 |
| 2-11 Nov | Wave 4: RGB readout, colour enrichment, extra copies, step counter, post-processing, CV design, longer schedule | D024-D034, D040 |
| 6-26 Nov | H0 and encoder track (Rocio): DINOv3-L, better first guesses, all-data head | D035-D038, D041-D045, D049-D052, D056, D058 |
| 9-20 Nov | Wave 5: "make later steps useful" (loop stabilisers); prog16 wins | D037, D039, D047, D048 |
| 21-26 Nov | Waves 6-7: hole loss, learning rate, optimisation basics, architecture re-checks | D053, D054, D057, D059 |
| 26-28 Nov | Freeze: Tversky added, 5-fold CV of the frozen recipe, stop epoch, final all-data model; one-step control | D060-D063 |
| 28-30 Nov | Controls on the final recipe (no feedback, untied cores, interventions, pinhole fill), package without encoder | D064, D065 |

### 4.2 Every adopted step (dev, 3 seeds, each step paired against the previous one)

Score is the staff dev score (0-100); seed sd in brackets. Source: `docs/REPORT_FACTS.md` 0.3 (re-derived 29 Nov).

| # | step | what changed | why we tried it | dev score | Δ | conclusion |
|---:|---|---|---|---:|---:|---|
| 0 | refiner v1 (Oct) | the starting model (3.4 without the extras) | the staff design, kept simple | 49.421 (0.277) | | works, but all its gain comes at step 1 |
| 1 | strip local mixer (midway model) | 1 x 15 and 15 x 1 depthwise convolutions in every block | roads are long thin lines; give each token a long, thin view | 50.120 (0.088) | +0.699 | best single architecture change; handed in at the midway |
| 2 | wave-2 kitchen (`k_final`) | 7 x 7 mixer instead of strip, MixFFN, smoother, orientation head, progress loss (m 6), first-guess noise | combine the parts that might help together | 50.520 (0.216) | +0.400 | the parts help together; several fail alone |
| 3 | D4 grid flips | random flips and rotations of the cached feature grid | cheap data augmentation without re-running the encoder | 51.279 (0.152) | +0.759 | the best cheap augmentation |
| 4 | RGB readout | the photo sharpens each step's correction | the encoder sees 16 px patches; edges come from the photo | 51.590 (0.130) | +0.310 | gain grows with K and is larger on rural tiles |
| 5 | colour enrichment | random colour, brightness, noise and blur, encoder re-run | dev has a different colour cast from Train | 51.676 (0.058) | +0.086 | small, inside noise, kept (D032) |
| 6 | 60 epochs, stop 33 | 60-epoch cosine schedule, training stopped after epoch 33 | per-epoch curves peaked mid-schedule | 52.317 (0.067) | +0.641 | clear gain (part may be 10% more training steps) |
| 7 | DINOv3-L encoder | DINOv2-B/14 at 896 px replaced by DINOv3-L/16 at 1024 px | a stronger encoder gives a better first guess and features | 53.279 (0.170) | +0.961 | the largest single gain on the adopted path |
| 8 | prog16 progress loss | train the loop at random depths up to 16 | later steps added little and decayed | 53.939 (0.274) | +0.660 | later steps stop decaying (A8 ≥ A4) |
| 9 | hole loss + learning rate 5e-4 | extra push on road interiors; higher learning rate | the pinhole lattice; faster training | 54.170 (0.144) | +0.231 | small; which part helps is not resolved |
| 10 | Tversky (frozen recipe) | a loss that punishes missed road more than false road | missed roads are our main error | 54.301 (0.171) | +0.130 | small; same sign in CV, weak |

From step 0 to step 10: **+4.88 dev score**. These dev numbers were used to choose each step, so they are optimistic;
the held-out estimate of the final recipe is the 5-fold CV score **57.9** (sd 0.87 over folds; CV and dev scores are
not comparable, Part 6). Against the DINOv2 wave-4 recipe of D040 (step 6 of this table, evaluated at epoch 45) on the
same CV folds, the final recipe gains +1.625 score (SE 0.379), 5/5 folds: the combined effect of everything after
step 6.

Other gains that were real but not on this path: the "val_like" first guess (+1.49 on DINOv2, almost nothing on
DINOv3-L; Part 5 chapter F).

### 4.3 The storyline in six facts

These are facts to build a story from, with their strength (`docs/REPORT_FACTS.md` 0.7 has the full claim ledger).

1. **October: the loop helped, but only once.** v1 raised A from 0.4646 (y0) to about 0.495 at step 1, and steps 2-4
   added nothing (A4 - A1 between -0.0025 and -0.0002 on 3 seeds). A model trained for a single step, and a model
   allowed one big step, did as well. Honest starting point: looping as designed was a one-step corrector.
2. **Systematic screening.** We tested 205 trained arms, almost all one change at a time against a control, with 3
   seeds and placebo arms. Most ideas were inside noise (Part 5). The gains came from a few parts that worked together,
   from better inputs (encoder, first guess, photo) and from training the loop at many depths.
3. **Training the loop at many depths made later steps useful.** With prog16, A keeps rising or stays flat to K8 and
   decays only slowly to K16, instead of falling after K1.
4. **Looping now beats one step (strong).** A matched model trained for one step scores A 0.5313 at its K1; the final
   recipe at K4 scores 0.0171 A higher, 3/3 seeds (SE 0.0006). 69% of the gain over y0 still arrives at step 1. Caveat: the
   one-step model can move a logit by at most 4, the loop by 16; a one-step model with a larger cap (Control B) was not
   run on this recipe, so "reach" is not ruled out (J1).
5. **Feeding back the mask is worth about 0.008-0.013 A (strong), partly a metric artefact.** A model retrained
   without mask feedback loses 0.0125 A at K4 (3/3). About 39% of that is the pinhole lattice, which the metric
   rewards; with the holes filled the gap is 0.0077 (3/3), spread over all three metric terms.
6. **The loop repairs occlusions step by step, and has clear limits.** Inside occlusion boxes, box IoU climbs from
   0.13 (y0) to 0.52-0.53 at K4, much more than the same boxes on the clean image (strong). Missed rural roads stay
   missed (skeleton recall 0.06-0.10 at K4 on 196 tiles with an empty first guess), and on road-free tiles with an
   empty first guess the loop adds false road.

---

### 4.4 Who did what

The "ran by" column of every table in Part 5 comes from who owns the arm's run folders on disk (`$TEAM/runs`:
phitro = Philipp, rrquiroz = Rocio, tblst800 = Tony). It shows who launched the training, which is a good but
imperfect proxy for credit: some of Rocio's runs answered Philipp's requests, and many of Philipp's runs were set up
with Claude Code under his account. The same mapping is saved as `docs/figures/report/ran_by.csv` for colouring
figures by person.

Trained arms by who ran them: Philipp 178; Rocio 21; Tony 4; Philipp, Rocio 2.

**Philipp.** Project set-up, shared environment and data audit; the v1 refiner core; controls A, C and 2c; hypotheses E1
(thin roads) and E2 (stress regions); the v2 screen and waves 2-7 (architecture, losses, augmentation, loop
stabilisers); RGB readout, colour enrichment, prog16, hole loss and Tversky; the CV design and runs; the final model and
hand-in packages (midway and final); the controls on the final recipe (no feedback, untied, interventions, pinhole
test); the analysis and report tooling.

**Rocio.** Control B (E0b) and the E3 cap x steps test; co-wrote the midway prediction document; the E4 gate test (why
missed roads stay missed) and the hand check of missed rural tiles (24 of 25 real misses, KL-018); the encoder track
(DINOv3-L screen, full-length run and recipe test: D035, D041, D046); the first-guess track (clDice-mix, bigger head,
flips, oversampling, val_like, colour jitter, feature standardisation: D036, D038, D042, D043, D056, D058); the
all-data and CV heads (D045, D052); most DINOv3-L recipe runs (prog16, val_like combinations, hole loss, lr, long-K
sweeps: D047-D051, D053, D054, D057, D059); the matched one-step control (D060); her own wave-5 screen (delta gate, random
K, clDice from step 2, with its references and placebos); several fixes of a recurring encoder-switch bug.

**Tony (Tzu-tong).** The core-dropout series (p 0.1, 0.3, 0.5 and a rerun), each with its prediction and rule committed
before evaluation, a reproduction pre-check and a 346-line test file (merged to main on 1 Dec); the discovery and
measurement of GPU training nondeterminism (KL-150: same seed, same settings, up to 0.63 score apart), which set the
noise bar for every claim in this guide; the wrapper limitations (KL-149).

---

## Part 5. Every test, one card each

Each card has the same parts: **What it is**, **What changed**, **Why we tried it**, **How we tested it**,
**Result** (with the table of every arm that tested it), **Conclusion**, **What to try next**. In short cards the
"What changed" and "How we tested it" lines point to the table, which holds that information for each arm. Cards about
analyses (no new training) have no table. The tables list every
one of the 205 trained arms exactly once (the build script checks this). Columns: the config difference to the
control, the control, encoder, epochs (and stop epoch), number of seeds, dev score mean (sd), Δ vs control (paired by
seed; "(1 seed)" means a single run), and the verdict (Part 0). Remember the noise yardstick: placebo arms moved
-0.280 to +0.169, and same-seed reruns up to 0.63.

Arms tested at 10 epochs ("short screen", D026) are compared with a 10-epoch reference, so their absolute scores are
lower; only their Δ matters.

### Chapter A. The October model and the midway hypotheses (6-25 Oct)

The question at the start: does looping help, and why? Rules were written down before the tests, with exceptions
recorded honestly (D009 and its amendments): E1, E2, E3 and control B were registered tests; the main run was
evaluated before its prediction was committed, so E0 (the main K-curve) is a retrospective record; control C is
exploratory; and control B's registration was committed after its first evaluations (KL-077). Statistics: D013, D014. All October arms use DINOv2, 30 epochs, and the v1 refiner.

#### A1. Refiner v1, the starting model

- **What it is:** the looped refiner of 3.4 without the later extras: plain window attention and MLP in 3 blocks, the
  answer tokeniser, the memory z, the linear readout and the bounded update. Loss BCE + Lovász + clDice, 4 unrolled
  steps, lr 3e-4, 30 epochs, no augmentation.
- **What changed:** nothing; this is the reference. `v2s_base` is the same configuration, retrained from a clean commit
  (893cffe, 25 Oct) as the control of the v2 screen. Its weights came out bit-identical to `refiner_v1`'s, so the two
  rows have the same scores: in October, training on the GPU was exactly reproducible (contrast card G7).
- **Why we tried it:** the simplest model that follows the staff contract; everything else is measured against it.
- **How we tested it:** 3 seeds; K = 0 (y0), 1, 2, 4, 6, 8 and stress K4; paired tile bootstrap for confidence
  intervals (2000 resamples of the 1112 dev tiles).
- **Result:** A at K0 / K1 / K4 / K8 (seed 11): 0.4646 / 0.4988 / 0.4986 / 0.4926; seeds 12 and 13 alike. A4 - A0 =
  +0.034 / +0.030 / +0.028 (confidence interval excludes 0 on 3/3). A4 - A1 = -0.0002 / -0.0008 / -0.0025: no gain
  after step 1, and A falls after K4. A first-guess head trained with the refiner's loss (H0′) reaches 0.4798 by itself,
  so about half of the refiner's gain could be had by a better head (caveat: H0′ was scored on the cached-feature
  path, not through the staff evaluator) (`RESULTS_TABLES.md` §1, §1b, §5b).
<!-- arms: refiner_v1 v2s_base -->
| arm | what changed vs its control (config) | control | encoder | epochs/stop | seeds | score mean (sd) | Δ vs control | verdict | ran by |
|---|---|---|---|---|---:|---|---:|---|---|
| `refiner_v1` |  | `` | DINOv2 | 30/- | 3 | 49.421 (0.277) | no staff score | adopted | Philipp |
| `v2s_base` | (same config) | `refiner_v1` | DINOv2 | 30/- | 3 | 49.421 (0.277) | +0.000 | control | Philipp |
<!-- /arms -->
- **Conclusion:** the refiner improves the first guess, but in this form it is a one-step corrector: steps 2-4 add
  nothing, later steps slowly damage the answer.
- **What to try next:** this finding drove the rest of the project: better parts (chapter B), better training of the
  loop (chapter G), better inputs (chapter F).

#### A2. Control A: the same model trained for one step only

- **What it is:** v1 trained with K = 1 (one step, loss weight 1.0), so it never practises looping.
- **What changed:** `step_weights` [0.2, 0.2, 0.1, 0.5] -> [1.0]; no 6-step batches.
- **Why we tried it:** if four looped steps beat one trained step, looping adds value; if not, the gain is just
  "one refinement pass".
- **How we tested it:** main at K4 vs control A at its own K1, paired tile bootstrap, repeated with each main seed
  (seed-swap rule, D014). The table calls it "not adopted"; it is a control (Part 0 note). Its staff score is not meaningful: the score also uses K2 and K4, where A was never trained
  and collapses (A4 = 0.155).
- **Result:** main A4 - control A1 = +0.0035 / -0.0003 / -0.0027 (sign holds on 1 of 3 main seeds; no CI excludes 0).
<!-- arms: refiner_v1_k1 -->
| arm | what changed vs its control (config) | control | encoder | epochs/stop | seeds | score mean (sd) | Δ vs control | verdict | ran by |
|---|---|---|---|---|---:|---|---:|---|---|
| `refiner_v1_k1` | p_k6: 0.1→0.0; step_weights: [0.2, 0.2, 0.1, 0.5]→[1.0] | `v2s_base` | DINOv2 | 30/- | 3 | 27.105 (1.152) | -22.315 | not adopted | Philipp, Rocio |
<!-- /arms -->
- **Conclusion:** in October, four looped steps were no better than one trained step.
- **What to try next:** repeat on the final recipe (done: card J1, where looping now wins by +0.017 A).

#### A3. Control B: one big step (Rocio's E0b)

- **What it is:** a K = 1 model whose single step may move a logit by 16 instead of 4 (cap 16).
- **What changed:** cap 4 -> 16, trained for one step.
- **Why we tried it:** four capped steps can move a logit by 16 in total. Maybe the loop only helps because it can
  move further ("reach"), not because it iterates.
- **How we tested it:** main K4 vs B at K1, paired, per main seed.
- **Result:** main A4 - B A1 = -0.0008 / -0.0046 / -0.0070 (B better on every seed; CI excludes 0 on 2/3).
<!-- arms: refiner_v1_capb -->
| arm | what changed vs its control (config) | control | encoder | epochs/stop | seeds | score mean (sd) | Δ vs control | verdict | ran by |
|---|---|---|---|---|---:|---|---:|---|---|
| `refiner_v1_capb` | cap: None→16.0; p_k6: 0.1→0.0; step_weights: [0.2, 0.2, 0.1, 0.5]→[1.0] | `v2s_base` | DINOv2 | 30/- | 3 | 23.813 (3.649) | -25.607 | not adopted | Philipp, Rocio |
<!-- /arms -->
- **Conclusion:** one big step was at least as good as four small ones. The October loop's value was reach, not
  iteration.
- **What to try next:** a cap-16 one-step control on the final recipe ("Control B") was not run (D060, owner 27 Nov);
  part of the final +0.017 looping gain could still be reach. This is the most useful missing control.

#### A4. E3: larger reach with several steps (cap 16, 4 steps)

- **What it is:** v1 with cap 16 per step and the normal 4-step training.
- **What changed:** `cap` 4 -> 16.
- **Why we tried it:** Rocio's E3: does multi-step help less when each step can already move far?
- **How we tested it:** interaction contrast [A4(cap16, 4 steps) - A1(B)] - [A4(main) - A1(A)] with shared bootstrap
  draws (`scripts/contrast_bootstrap.py`, D015).
- **Result:** (the two arms in the table are two separate trainings of the same model, on 24 Oct and 26 Oct from
  different commits; their weights are bit-identical, so their scores agree to every digit: October training on the
  GPU was exactly reproducible) interaction -0.0079 / -0.0041 / -0.0018 (CI excludes 0 on seed 11 only). As a recipe change, cap 16 scores
  -0.120 vs base (3 seeds).
<!-- arms: refiner_v1_cap16k4 v2s_cap16 -->
| arm | what changed vs its control (config) | control | encoder | epochs/stop | seeds | score mean (sd) | Δ vs control | verdict | ran by |
|---|---|---|---|---|---:|---|---:|---|---|
| `refiner_v1_cap16k4` | cap: None→16.0 | `v2s_base` | DINOv2 | 30/- | 3 | 49.301 (0.146) | -0.120 | not adopted | Rocio |
| `v2s_cap16` | v2.cap: None→16.0; variant: None→v2 | `v2s_base` | DINOv2 | 30/- | 3 | 49.301 (0.146) | -0.120 | not adopted | Philipp |
<!-- /arms -->
- **Conclusion:** not quotable as an interaction (fails the seed rule); a larger cap does not help the score.
- **What to try next:** nothing; the cap stays 4.

#### A5. Control C: four separate cores (untied)

- **What it is:** instead of one shared core used 4 times, 4 different cores, one per step (3.5 times the parameters).
- **What changed:** variant `untied`; no 6-step batches (an untied stack has only 4 cores).
- **Why we tried it:** is weight sharing (the "looped" idea) itself useful, or would a normal deeper network do as well?
- **How we tested it:** one seed, main K4 vs C K4, per main seed.
- **Result:** main - C at K4 = +0.0032 / -0.0006 / -0.0030 (sign mixed, no CI excludes 0); score -0.231 (1 seed).
<!-- arms: refiner_v1_untied -->
| arm | what changed vs its control (config) | control | encoder | epochs/stop | seeds | score mean (sd) | Δ vs control | verdict | ran by |
|---|---|---|---|---|---:|---|---:|---|---|
| `refiner_v1_untied` | p_k6: 0.1→0.0; variant: None→untied | `refiner_v1` | DINOv2 | 30/- | 1 | 49.483 | -0.231 (1 seed) | not adopted | Philipp |
<!-- /arms -->
- **Conclusion:** no measurable difference in October.
- **What to try next:** repeated on the final recipe (card J3); still not determined, because the untied model cannot
  use the 16-step progress loss. A fair test needs an untied model trained with a matched depth signal.

#### A6. Control 2c: no mask feedback, retrained

- **What it is:** v1 trained and evaluated with y0 fed to every step instead of the latest mask (`feedback: initial`).
  Memory z is still carried. Each step outputs y0 plus one correction, so corrections cannot accumulate.
- **What changed:** `feedback` previous -> initial.
- **Why we tried it:** does the model use its own answer, or only its memory?
- **How we tested it:** main K4 vs 2c K4. 2c has no staff score (the evaluator refuses to score an ablated run), so
  the table shows it as pending.
- **Result:** A4 0.4975 vs main 0.4986 (seed 11); main - 2c = +0.0011 / -0.0027 / -0.0051 (sign mixed).
<!-- arms: refiner_v1_nofb -->
| arm | what changed vs its control (config) | control | encoder | epochs/stop | seeds | score mean (sd) | Δ vs control | verdict | ran by |
|---|---|---|---|---|---:|---|---:|---|---|
| `refiner_v1_nofb` | feedback: None→initial | `refiner_v1` | DINOv2 | 30/- | 0 | pending | no staff score | pending | Philipp |
<!-- /arms -->
- **Conclusion:** in October, feedback showed no measurable value. Caveat: 2c can never move more than 4 from y0, so it
  is also a "reach 4" control (KL-096).
- **What to try next:** repeated on the final recipe (card J2): there feedback is worth 0.0125 A.

#### A7. E1: the average-pool answer tokeniser

- **What it is:** the refiner reads its own answer only as the average road value of each 16 x 16 block (1 number per
  token instead of 256).
- **What changed:** variant `avgpool`: `avg_pool(tanh(y/4), 16)` -> Linear(1 -> 192).
- **Why we tried it:** Philipp's E1: thin roads are narrower than a block. If the gain from steps 1 -> 4 on thin roads
  comes from seeing the exact layout inside each block, the avgpool model should gain less on thin roads.
- **How we tested it:** a width instrument (D011): road width from a distance transform on the true skeleton; "narrow"
  = at most 16 px wide. D = main's narrow-road recall gain (K1 -> K4) minus avgpool's. Supported only if D > 0 on all 3
  seed pairs.
- **Result:** D = -0.0080 / +0.0031 / +0.0050 (mean 0.000; not all positive): not supported. Overall avgpool is worse:
  -0.727 score, 3/3 seeds, already at K1.
<!-- arms: refiner_v1_avgpool -->
| arm | what changed vs its control (config) | control | encoder | epochs/stop | seeds | score mean (sd) | Δ vs control | verdict | ran by |
|---|---|---|---|---|---:|---|---:|---|---|
| `refiner_v1_avgpool` | variant: None→avgpool | `refiner_v1` | DINOv2 | 30/- | 3 | 48.693 (0.081) | -0.727 | not adopted | Philipp |
<!-- /arms -->
- **Conclusion:** the full-resolution tokeniser is better overall and was kept, but the specific thin-road mechanism
  was not supported.
- **What to try next:** a width analysis on the final model (feedback now matters, card J2) would test E1 again.

#### A8. E2: does the loop repair damaged regions locally?

- **What it is:** an analysis, not a new model. On the stress copies, we measure IoU inside the occlusion or shadow box,
  around it, and outside, at each K (`scripts/stress_regions.py`, D012).
- **What changed:** nothing in training; an analysis of the trained v1 models on the stress copies.
- **Why we tried it:** Philipp's E2: if the loop really refines, it should fix the damaged region more than the rest,
  and more than a one-step model.
- **How we tested it:** box IoU gain K4 - K0; "locality" = box gain minus outside gain; a difference-in-differences
  against the same box on the clean image (removes the fact that boxes have more room to improve); paired tile
  bootstrap; per main seed.
- **Result (v1):** occlusion box IoU gain K4 - K0 = +0.099 / +0.065 / +0.065 (CI excludes 0 on 2/3). Main K4 vs control A
  K1 on occlusion boxes: +0.099 / +0.065 / +0.065 too, CI excludes 0 on 3/3. The two contrasts show the same numbers
  because control A's own box gain is about zero (K1 - K0 = -0.0002), so subtracting it changes nothing; the confidence
  intervals differ because the paired comparison removes tile-to-tile variation. Shadow box gain +0.070 / +0.083 / +0.085 and its
  locality (3/3). False-positive rate in road-free boxes did not rise. K4 - K1 on occlusion: sign fails on seed 12.
- **Conclusion:** even in October, the loop repaired occluded regions more than a one-step model did: the first sign
  that later steps do something, even when the overall A4 - A1 is zero.
- **What to try next:** repeated on the final recipe (card J7): the occlusion effect is now much larger.

#### A9. Staff interventions on v1

- **What it is:** the staff run the trained model with the memory reset before every step, or with y0 fed to every
  step (Part 1).
- **What changed:** nothing in training; at test time the memory is rebuilt before every step, or y0 is fed to every step.
- **Why we tried it:** a staff-required diagnostic: does the trained model use its memory and its own answer?
- **How we tested it:** the staff runner (`--ablation`), main seed 11, K4, all 1112 dev tiles, compared with the normal run.
- **Result (seed 11, K4):** no-mask-feedback -0.0266 A; reset-state -0.0288 A (`RESULTS_TABLES.md` §4).
- **Conclusion:** the trained model depends on both its memory and its feedback: take either away and it breaks. This
  does not prove they add value (a model trained without them may do as well, cards A6 and J2).
- **What to try next:** repeated on the final model (card J4).

#### A10. Probes: how good can the loop be?

- **What it is:** three diagnostic measurements, no new training (`REPORT_FACTS.md` 8e, `IMPROVEMENT_IDEAS.md`).
- **What changed:** nothing in training; the test-time input is changed (the true mask given as the answer) or an upper bound is computed.
- **Why we tried it:** to see where the ceiling is: is the loop unstable, is the token grid too coarse, or is dev just harder than Train?
- **How we tested it:** P3: true mask injected at step 1 on two kitchen variants (seed 11); ceiling: a perfect answer pooled to 16 px tokens, upsampled and scored; P1: the same model scored on Train tiles.
- **Result:**
  - *Perfect first guess (P3):* feeding the true mask as the answer at step 1 gives A 1.0 at K1, but about 0.70 by K4
    (0.698 and 0.692 on two kitchen variants): the loop partly overwrites a perfect answer.
  - *Token-grid ceiling:* even a perfect answer at 16 px token resolution, upsampled, reaches only A about 0.81: the
    coarse grid caps what the core can express without a fine readout.
  - *Train vs dev (P1):* A4 0.65-0.72 on Train tiles vs 0.51 on dev; the first-guess gap is mostly rural.
- **Conclusion:** the October loop was not stable (it drifts from good answers), and the main gap is between Train and
  dev (rural first guesses), not model capacity.
- **What to try next:** the stability problem led to the progress loss (G2) and the fixed-point/stay losses (B13, G4);
  the rural gap led to the first-guess work (chapter F).

### Chapter B. Architecture: which parts of the refiner add value? (25 Oct-26 Nov)

**How these were tested.** The v2 screen (D018): 36 arms each changing one thing in v1, plus 2 combinations (`kitchen`, `big`); seed 11 first, seeds 12-13
only if not clearly worse; an addition "passes" if better on 3/3 seeds and "confirmed" if the A4 confidence interval
also excludes 0 on 3/3. Wave 2 (D018 amendment 2): starting from the best combination (`kitchen`), remove one part at
a time ("leave-one-out"), because some parts only help together. Wave 3 (D021) re-tested parts on the improved base
`k_final` against pooled controls (the base plus two placebo arms). Many ideas come from the literature listed in
`docs/IMPROVEMENT_IDEAS.md` (sources there).

#### B1. Strip convolutions (the midway model)

- **What it is:** before attention in every block, each token is mixed with its neighbours by two depthwise
  convolutions, one 1 x 15 and one 15 x 1 token wide (a long horizontal and a long vertical line, 240 px each).
- **What changed:** `v2.local` none -> strip.
- **Why we tried it:** roads are long and thin; strip convolutions are built for them (CoANet, strip pooling). The
  window attention alone sees only 8 x 8 tokens.
- **How we tested it:** v2 screen vs base, 3 seeds; in wave 2, `k_strip` swaps the 7 x 7 mixer of `kitchen` back to strip.
- **Result:** +0.699 vs v1 (3/3, confirmed). Inside the kitchen combination, strip instead of 7 x 7 costs -0.347.
<!-- arms: v2s_strip v2s_k_strip -->
| arm | what changed vs its control (config) | control | encoder | epochs/stop | seeds | score mean (sd) | Δ vs control | verdict | ran by |
|---|---|---|---|---|---:|---|---:|---|---|
| `v2s_strip` | v2.local: None→strip; variant: None→v2 | `refiner_v1` | DINOv2 | 30/- | 3 | 50.120 (0.088) | +0.699 | adopted | Philipp |
| `v2s_k_strip` | v2.local: dw7→strip | `v2s_kitchen` | DINOv2 | 30/- | 3 | 50.038 (0.046) | -0.347 | not adopted | Philipp |
<!-- /arms -->
- **Conclusion:** local mixing is the largest single architecture gain. Strip alone was the most robust arm and became
  the midway model (seed 13, its median seed; D020). In the combination, the square 7 x 7 mixer works better.
- **What to try next:** strip and square kernels together (both in one block) were not tested.

#### B2. 7 x 7 depthwise mixer ("dw7")

- **What it is:** the same local mixer with one square 7 x 7 kernel (112 x 112 px). Part of the final model (3.4, 3a).
- **What changed:** `v2.local` strip -> dw7 (or none -> dw7 in `kitchen`).
- **Why we tried it:** large depthwise kernels help in ConvNeXt and RepLKNet; square kernels also see curves and
  junctions.
- **How we tested it:** alone vs strip; in wave 2, removing the mixer from `kitchen` (`k_nolocal`).
- **Result:** alone, -0.113 vs strip (+0.586 vs v1). Removing it from the kitchen costs -0.445 (3/3).
<!-- arms: v2s_dw7 v2s_k_nolocal -->
| arm | what changed vs its control (config) | control | encoder | epochs/stop | seeds | score mean (sd) | Δ vs control | verdict | ran by |
|---|---|---|---|---|---:|---|---:|---|---|
| `v2s_dw7` | v2.local: strip→dw7 | `v2s_strip` | DINOv2 | 30/- | 3 | 50.007 (0.088) | -0.113 | change adopted | Philipp |
| `v2s_k_nolocal` | v2.local: dw7→None | `v2s_kitchen` | DINOv2 | 30/- | 3 | 49.940 (0.180) | -0.445 | not adopted | Philipp |
<!-- /arms -->
- **Conclusion:** kept: the local mixer is essential in the combined recipe, and dw7 is the better kernel there.
- **What to try next:** larger kernels (11, 15) or dilated kernels for long roads.

#### B3. MixFFN

- **What it is:** the MLP inside each block gets a depthwise 3 x 3 convolution between its two linear layers
  (SegFormer). Part of the final model (3.4, 3d).
- **What changed:** `v2.ffn` mlp -> mixffn.
- **Why we tried it:** gives the MLP local spatial context and helps information cross window borders.
- **How we tested it:** alone vs base; removal from kitchen (`k_nomixffn`).
- **Result:** alone +0.284 (3/3, but the CI rule failed: not confirmed). Removing it from the kitchen costs -0.443.
<!-- arms: v2s_mixffn v2s_k_nomixffn -->
| arm | what changed vs its control (config) | control | encoder | epochs/stop | seeds | score mean (sd) | Δ vs control | verdict | ran by |
|---|---|---|---|---|---:|---|---:|---|---|
| `v2s_mixffn` | v2.ffn: None→mixffn; variant: None→v2 | `v2s_base` | DINOv2 | 30/- | 3 | 49.705 (0.206) | +0.284 | change adopted | Philipp |
| `v2s_k_nomixffn` | v2.ffn: mixffn→None | `v2s_kitchen` | DINOv2 | 30/- | 3 | 49.942 (0.190) | -0.443 | not adopted | Philipp |
<!-- /arms -->
- **Conclusion:** kept: weak alone, clearly useful in the combination.
- **What to try next:** nothing specific.

#### B4. Smoother on the correction

- **What it is:** a learned 3 x 3 filter added to the full-resolution correction (3.4, step 5); starts as "do nothing".
- **What changed:** `v2.smooth` true; `w3_smooth5` uses a 5 x 5 filter.
- **Why we tried it:** to smooth block edges and fill the pinhole lattice (3.6).
- **How we tested it:** alone; removal from kitchen; 5 x 5 on `k_final`. Readout arms were also judged on the
  hole-filled score.
- **Result:** alone +0.065; removing it from kitchen -0.240; 5 x 5 +0.088 (inside noise). The lattice stayed.
<!-- arms: v2s_smooth v2s_k_nosmooth v2s_w3_smooth5 -->
| arm | what changed vs its control (config) | control | encoder | epochs/stop | seeds | score mean (sd) | Δ vs control | verdict | ran by |
|---|---|---|---|---|---:|---|---:|---|---|
| `v2s_smooth` | v2.smooth: None→True; variant: None→v2 | `v2s_base` | DINOv2 | 30/- | 3 | 49.485 (0.150) | +0.065 | change adopted | Philipp |
| `v2s_k_nosmooth` | v2.smooth: True→None | `v2s_kitchen` | DINOv2 | 30/- | 3 | 50.145 (0.081) | -0.240 | not adopted | Philipp |
| `v2s_w3_smooth5` | v2.smooth_k: None→5 | `v2s_k_final` | DINOv2 | 30/- | 3 | 50.607 (0.367) | +0.088 | not adopted | Philipp |
<!-- /arms -->
- **Conclusion:** kept (cheap, 10 parameters, small help in the combination), but it does not remove the lattice.
- **What to try next:** first find what causes the lattice (Part 7, item 2); a readout change alone may not fix it.

#### B5. Gated memory (GRU-style gate)

- **What it is:** a learned gate decides how much of the new state replaces the old one (like a GRU; used in RAFT
  optical flow). It gates the memory, not the mask update.
- **What changed:** `v2.gate` true (or removed from kitchen in `k_nogate`).
- **Why we tried it:** RAFT found a gated update better than a plain one; a gate could keep useful memory across steps.
- **How we tested it:** alone; removal from kitchen; again on the prog16 recipe (wave 7, 2 seeds).
- **Result:** alone +0.101; removing it from kitchen +0.010 (no cost); on prog16 +0.037.
<!-- arms: v2s_gate v2s_k_nogate v2s_w7_arch_gate -->
| arm | what changed vs its control (config) | control | encoder | epochs/stop | seeds | score mean (sd) | Δ vs control | verdict | ran by |
|---|---|---|---|---|---:|---|---:|---|---|
| `v2s_gate` | v2.gate: None→True; variant: None→v2 | `v2s_base` | DINOv2 | 30/- | 3 | 49.521 (0.150) | +0.101 | not adopted | Philipp |
| `v2s_k_nogate` | v2.gate: True→None | `v2s_kitchen` | DINOv2 | 30/- | 3 | 50.395 (0.207) | +0.010 | removal adopted | Philipp |
| `v2s_w7_arch_gate` | v2.gate: None→True | `v2s_w5g_prog16` | DINOv2 | 60/33 | 2 | 52.575 (0.065) | +0.037 (2 seeds) | not adopted | Philipp |
<!-- /arms -->
- **Conclusion:** no value: removed from the recipe ("removal adopted").
- **What to try next:** nothing.

#### B6. Axial attention

- **What it is:** one block attends along whole rows and then whole columns of the grid instead of 8 x 8 windows.
- **What changed:** `v2.axial` true.
- **Why we tried it:** long-range context along straight roads (CCNet, Axial-DeepLab).
- **How we tested it:** alone vs base; on `k_final`.
- **Result:** alone +0.413 (3/3, not confirmed by the CI rule); on `k_final` +0.080.
<!-- arms: v2s_axial v2s_w3_axial -->
| arm | what changed vs its control (config) | control | encoder | epochs/stop | seeds | score mean (sd) | Δ vs control | verdict | ran by |
|---|---|---|---|---|---:|---|---:|---|---|
| `v2s_axial` | v2.axial: None→True; variant: None→v2 | `v2s_base` | DINOv2 | 30/- | 3 | 49.833 (0.229) | +0.413 | not adopted | Philipp |
| `v2s_w3_axial` | v2.axial: None→True | `v2s_k_final` | DINOv2 | 30/- | 3 | 50.600 (0.224) | +0.080 | not adopted | Philipp |
<!-- /arms -->
- **Conclusion:** helpful on the plain v1, but the gain vanishes once the local mixers are in: they cover the same
  need. Not adopted.
- **What to try next:** nothing.

#### B7. Core size: bigger and smaller

- **What it is:** wider tokens (d 96 or 256 instead of 192), fewer or more blocks (1 or 6 instead of 3), or everything
  bigger at once (`big`: d 256, 6 blocks, 16 global tokens).
- **What changed:** the exact setting of each arm is in the config column of the table below (control -> arm).
- **Why we tried it:** to check whether the core is too small (or larger than needed).
- **How we tested it:** each alone on v1 and again on `k_final`.
- **Result:** every bigger core is within noise or worse (d256 +0.095 / -0.104; depth6 -0.009 / -0.266; big +0.041 /
  +0.016); smaller cores cost a little (d96 -0.232 / -0.139; depth1 -0.178 / -0.648 with 1 seed).
<!-- arms: v2s_big v2s_d256 v2s_d96 v2s_depth1 v2s_depth6 v2s_w3_d256 v2s_w3_d96 v2s_w3_depth1 v2s_w3_depth6 v2s_w3_big -->
| arm | what changed vs its control (config) | control | encoder | epochs/stop | seeds | score mean (sd) | Δ vs control | verdict | ran by |
|---|---|---|---|---|---:|---|---:|---|---|
| `v2s_big` | model.d: 192→256; model.depth: 3→6; model.heads: 6→8; model.n_global: 4→16; v2.readout: None→c… | `v2s_base` | DINOv2 | 30/- | 3 | 49.462 (0.188) | +0.041 | not adopted | Philipp |
| `v2s_d256` | model.d: 192→256; model.heads: 6→8; variant: None→v2 | `v2s_base` | DINOv2 | 30/- | 3 | 49.515 (0.138) | +0.095 | not adopted | Philipp |
| `v2s_d96` | model.d: 192→96; variant: None→v2 | `v2s_base` | DINOv2 | 30/- | 3 | 49.188 (0.085) | -0.232 | not adopted | Philipp |
| `v2s_depth1` | model.depth: 3→1; variant: None→v2 | `v2s_base` | DINOv2 | 30/- | 3 | 49.243 (0.136) | -0.178 | not adopted | Philipp |
| `v2s_depth6` | model.depth: 3→6; variant: None→v2 | `v2s_base` | DINOv2 | 30/- | 3 | 49.412 (0.170) | -0.009 | not adopted | Philipp |
| `v2s_w3_d256` | model.d: 192→256; model.heads: 6→8 | `v2s_k_final` | DINOv2 | 30/- | 3 | 50.416 (0.185) | -0.104 | not adopted | Philipp |
| `v2s_w3_d96` | model.d: 192→96 | `v2s_k_final` | DINOv2 | 30/- | 3 | 50.381 (0.012) | -0.139 | not adopted | Philipp |
| `v2s_w3_depth1` | model.depth: 3→1 | `v2s_k_final` | DINOv2 | 30/- | 1 | 50.100 | -0.648 (1 seed) | not adopted | Philipp |
| `v2s_w3_depth6` | model.depth: 3→6 | `v2s_k_final` | DINOv2 | 30/- | 1 | 50.483 | -0.266 (1 seed) | not adopted | Philipp |
| `v2s_w3_big` | grad_accum: None→2; model.d: 192→256; model.depth: 3→6; model.heads: 6→8; model.n_global: 4→16… | `v2s_k_final` | DINOv2 | 30/- | 3 | 50.536 (0.244) | +0.016 | not adopted | Philipp |
<!-- /arms -->
- **Conclusion:** model size is not the bottleneck; d 192 x 3 blocks is enough. This fits A10: the limits are the
  inputs and the training of the loop, not capacity.
- **What to try next:** nothing.

#### B8. Number of global tokens

- **What it is:** the learned whole-tile summary tokens (3.4): 16 instead of 4, or none.
- **What changed:** the exact setting of each arm is in the config column of the table below (control -> arm).
- **Why we tried it:** more global slots could hold more tile-level information (Mask2Former-style queries); none
  tests whether they matter at all.
- **How we tested it:** alone on v1 and on `k_final`.
- **Result:** 16 tokens -0.148 / -0.212 (1 seed); no global tokens -0.096 / -0.122.
<!-- arms: v2s_global16 v2s_noglobal v2s_w3_global16 v2s_w3_noglobal -->
| arm | what changed vs its control (config) | control | encoder | epochs/stop | seeds | score mean (sd) | Δ vs control | verdict | ran by |
|---|---|---|---|---|---:|---|---:|---|---|
| `v2s_global16` | model.n_global: 4→16; variant: None→v2 | `v2s_base` | DINOv2 | 30/- | 3 | 49.272 (0.070) | -0.148 | not adopted | Philipp |
| `v2s_noglobal` | model.n_global: 4→0; variant: None→v2 | `v2s_base` | DINOv2 | 30/- | 3 | 49.324 (0.065) | -0.096 | not adopted | Philipp |
| `v2s_w3_global16` | model.n_global: 4→16 | `v2s_k_final` | DINOv2 | 30/- | 1 | 50.537 | -0.212 (1 seed) | not adopted | Philipp |
| `v2s_w3_noglobal` | model.n_global: 4→0 | `v2s_k_final` | DINOv2 | 30/- | 3 | 50.398 (0.139) | -0.122 | not adopted | Philipp |
<!-- /arms -->
- **Conclusion:** 4 kept: neither more nor none helps.
- **What to try next:** nothing.

#### B9. Smaller attention window (4 x 4 tokens)

- **What it is:** attention windows of 4 x 4 tokens (64 px) instead of 8 x 8.
- **What changed:** the exact setting of each arm is in the config column of the table below (control -> arm).
- **Why we tried it:** smaller windows focus attention locally and are cheaper; with the local mixers, long-range
  context may come from elsewhere.
- **How we tested it:** on v1, on `k_final`, on the grid-flip base, on RGB, on the colour recipe, and on prog16.
- **Result:** on v1 -0.036; on `k_final` +0.483 (3/3, the best wave-3 arm); on the grid-flip base +0.216; on RGB -0.199
  (1 seed); with the step counter -0.170 (1 seed); on the colour recipe +0.168 (sd 0.38); on prog16 +0.106 (2 seeds).
<!-- arms: v2s_window4 v2s_w3_window4 v2s_w4_window4 v2s_w4_rgb_window4 v2s_w4_rgb_window4_stepcount v2s_w4_rgb_enrich_color_window4 v2s_w7_arch_win4 -->
| arm | what changed vs its control (config) | control | encoder | epochs/stop | seeds | score mean (sd) | Δ vs control | verdict | ran by |
|---|---|---|---|---|---:|---|---:|---|---|
| `v2s_window4` | model.window: 8→4; variant: None→v2 | `v2s_base` | DINOv2 | 30/- | 3 | 49.384 (0.066) | -0.036 | not adopted | Philipp |
| `v2s_w3_window4` | model.window: 8→4 | `v2s_k_final` | DINOv2 | 30/- | 3 | 51.002 (0.294) | +0.483 | not adopted | Philipp |
| `v2s_w4_window4` | model.window: 8→4 | `v2s_w3_gridd4` | DINOv2 | 30/- | 3 | 51.495 (0.147) | +0.216 | not adopted | Philipp |
| `v2s_w4_rgb_window4` | model.window: 8→4 | `v2s_w4_rgb` | DINOv2 | 30/- | 1 | 51.530 | -0.199 (1 seed) | not adopted | Philipp |
| `v2s_w4_rgb_window4_stepcount` | model.window: 8→4; v2.step_count: None→True | `v2s_w4_rgb` | DINOv2 | 30/- | 1 | 51.558 | -0.170 (1 seed) | not adopted | Philipp |
| `v2s_w4_rgb_enrich_color_window4` | model.window: 8→4 | `v2s_w4_rgb_enrich_color` | DINOv2 | 30/- | 3 | 51.844 (0.380) | +0.168 | not adopted | Philipp |
| `v2s_w7_arch_win4` | model.window: 8→4 | `v2s_w5g_prog16` | DINOv2 | 60/33 | 2 | 52.644 (0.172) | +0.106 (2 seeds) | not adopted | Philipp |
<!-- /arms -->
- **Conclusion:** one clear gain on `k_final` (+0.483, 3/3, above the placebo range) that did not hold on later bases
  (the other results are inside noise): not adopted.
  A good example of why we re-tested on every new base.
- **What to try next:** nothing.

#### B10. Alternative readouts (ICNR, convex, two-stage)

- **What it is:** other ways to turn each token into its 16 x 16 pixels: *ICNR* (all 256 outputs start equal, against
  checkerboard patterns), *convex* (each pixel a learned mix of the 3 x 3 neighbouring tokens, from RAFT), *two-stage*
  (upsample x4, two 3 x 3 convolutions, upsample x4, as in UNetFormer).
- **What changed:** the exact setting of each arm is in the config column of the table below (control -> arm).
- **Why we tried it:** sharper edges (boundary IoU) and to remove the pinhole lattice.
- **How we tested it:** alone on v1, on `k_final`, convex again in the wave-5 short screen; judged also on the
  hole-filled score.
- **Result:** ICNR -0.083 / -0.226 (1 seed); convex +0.069 / -0.680 (1 seed) / -0.981 (10 epochs); two-stage +0.324
  (3/3) / +0.145. None removed the lattice.
<!-- arms: v2s_icnr v2s_convex v2s_twostage v2s_w3_icnr v2s_w3_convex v2s_w3_twostage v2s_w5k_convex -->
| arm | what changed vs its control (config) | control | encoder | epochs/stop | seeds | score mean (sd) | Δ vs control | verdict | ran by |
|---|---|---|---|---|---:|---|---:|---|---|
| `v2s_icnr` | v2.readout: None→icnr; variant: None→v2 | `v2s_base` | DINOv2 | 30/- | 3 | 49.337 (0.277) | -0.083 | not adopted | Philipp |
| `v2s_convex` | v2.readout: None→convex; variant: None→v2 | `v2s_base` | DINOv2 | 30/- | 3 | 49.490 (0.080) | +0.069 | not adopted | Philipp |
| `v2s_twostage` | v2.readout: None→twostage; variant: None→v2 | `v2s_base` | DINOv2 | 30/- | 3 | 49.745 (0.025) | +0.324 | not adopted | Philipp |
| `v2s_w3_icnr` | v2.readout: None→icnr | `v2s_k_final` | DINOv2 | 30/- | 1 | 50.522 | -0.226 (1 seed) | not adopted | Philipp |
| `v2s_w3_convex` | v2.readout: None→convex | `v2s_k_final` | DINOv2 | 30/- | 1 | 50.069 | -0.680 (1 seed) | not adopted | Philipp |
| `v2s_w3_twostage` | v2.readout: None→twostage | `v2s_k_final` | DINOv2 | 30/- | 3 | 50.664 (0.097) | +0.145 | not adopted | Philipp |
| `v2s_w5k_convex` | v2.readout: None→convex | `v2s_w5e_ref` | DINOv2 | 10/- | 3 | 49.737 (0.268) | -0.981 | not adopted | Philipp |
<!-- /arms -->
- **Conclusion:** not adopted; the plain linear readout plus smoother and RGB guide stayed.
- **What to try next:** a readout that sees neighbouring tokens and the photo at full resolution (a small U-Net
  decoder), judged on both raw and hole-filled scores.

#### B11. No memory between steps

- **What it is:** the incoming state is ignored at every step; only the image, the current answer and the learned
  global tokens go into the core.
- **What changed:** `v2.state` none.
- **Why we tried it:** a simplification check: does the model need the memory z?
- **How we tested it:** alone vs base (v1).
- **Result:** +0.078 (sd 0.38, inside noise).
<!-- arms: v2s_nostate -->
| arm | what changed vs its control (config) | control | encoder | epochs/stop | seeds | score mean (sd) | Δ vs control | verdict | ran by |
|---|---|---|---|---|---:|---|---:|---|---|
| `v2s_nostate` | v2.state: None→none; variant: None→v2 | `v2s_base` | DINOv2 | 30/- | 3 | 49.498 (0.380) | +0.078 | not adopted | Philipp |
<!-- /arms -->
- **Conclusion:** in v1 the memory added no measurable value; it was kept because the staff design has it and later
  recipes use it (reset-state costs 0.004-0.008 A at K8 on the final model, card J4).
- **What to try next:** a no-memory control on the final recipe.

#### B12. Stop the gradient through the answer between steps (detach)

- **What it is:** the mask passed to the next step is treated as a constant during training, so each step learns
  only its own correction (as in RAFT).
- **What changed:** `detach_y` true.
- **Why we tried it:** RAFT trains this way; it can stabilise long loops.
- **How we tested it:** each arm in the table was trained with the number of seeds shown and compared, seed by seed, with the control named in its row; Δ is the mean of those paired differences.
- **Result:** -0.232 (3/3).
<!-- arms: v2s_detach -->
| arm | what changed vs its control (config) | control | encoder | epochs/stop | seeds | score mean (sd) | Δ vs control | verdict | ran by |
|---|---|---|---|---|---:|---|---:|---|---|
| `v2s_detach` | detach_y: None→True; variant: None→looped | `v2s_base` | DINOv2 | 30/- | 3 | 49.188 (0.200) | -0.232 | not adopted | Philipp |
<!-- /arms -->
- **Conclusion:** worse: the steps should learn together. Not adopted.
- **What to try next:** nothing.

#### B13. Fixed-point training: keep a correct answer

- **What it is:** an extra exercise: give the true mask as the current answer and penalise any change (`fixedpoint`:
  right after initialize; `late_fixed_point`: after up to 11 silent steps).
- **What changed:** the exact setting of each arm is in the config column of the table below (control -> arm).
- **Why we tried it:** A10 showed the loop damages a perfect answer; this teaches "if it is right, leave it" (the
  deep-equilibrium idea).
- **How we tested it:** on v1; in the wave-5 short screen alone and with prog16.
- **Result:** -0.074 on v1; -0.085 alone; +0.048 with prog16 (prog16 alone scored +0.174 on the same base, card G2).
<!-- arms: v2s_fixedpoint v2s_w5k_latefp v2s_w5k_prog16_latefp -->
| arm | what changed vs its control (config) | control | encoder | epochs/stop | seeds | score mean (sd) | Δ vs control | verdict | ran by |
|---|---|---|---|---|---:|---|---:|---|---|
| `v2s_fixedpoint` | fixed_point_w: None→0.2; variant: None→looped | `v2s_base` | DINOv2 | 30/- | 3 | 49.347 (0.237) | -0.074 | not adopted | Philipp |
| `v2s_w5k_latefp` | late_fixed_point.lam: None→1.0; late_fixed_point.nmax: None→11 | `v2s_w5e_ref` | DINOv2 | 10/- | 3 | 50.632 (0.232) | -0.085 | not adopted | Philipp |
| `v2s_w5k_prog16_latefp` | late_fixed_point.lam: None→1.0; late_fixed_point.nmax: None→11; progress.m: 6→16; progress.win… | `v2s_w5e_ref` | DINOv2 | 10/- | 3 | 50.766 (0.125) | +0.048 | not adopted | Philipp |
<!-- /arms -->
- **Conclusion:** no help; prog16 solved the stability problem better.
- **What to try next:** nothing.

#### B14. Skeleton-aware answer tokeniser

- **What it is:** the answer tokeniser also sees a soft skeleton (centreline) of the current mask.
- **What changed:** `v2.ytok` skel.
- **Why we tried it:** clDice is about centrelines; showing the centreline could help close gaps.
- **How we tested it:** each arm in the table was trained with the number of seeds shown and compared, seed by seed, with the control named in its row; Δ is the mean of those paired differences.
- **Result:** +0.107 on `k_final` (sd 0.30, inside noise).
<!-- arms: v2s_w3_skeltok -->
| arm | what changed vs its control (config) | control | encoder | epochs/stop | seeds | score mean (sd) | Δ vs control | verdict | ran by |
|---|---|---|---|---|---:|---|---:|---|---|
| `v2s_w3_skeltok` | v2.ytok: None→skel | `v2s_k_final` | DINOv2 | 30/- | 3 | 50.627 (0.304) | +0.107 | not adopted | Philipp |
<!-- /arms -->
- **Conclusion:** not adopted.
- **What to try next:** nothing.

#### B15. The combination ("kitchen") and its halves

- **What it is:** `kitchen` = several screen ideas at once: 7 x 7 mixer, MixFFN, smoother, gate, orientation head, edge
  loss, progress loss (m 6), first-guess noise. `k_final` = kitchen without edge loss and gate (the wave-2 winner).
  `w3_karch` = only the architecture parts on the strip model; `w3_ktrain` = only the training parts on the v1 core.
- **What changed:** the exact setting of each arm is in the config column of the table below (control -> arm).
- **Why we tried it:** several parts failed alone but might help together; leave-one-out (B2-B5, C1, C2, D1, G1) shows
  what each part adds inside the combination.
- **How we tested it:** 3 seeds each; `k_final` vs strip; the halves vs their parents.
- **Result:** `k_final` +0.400 vs strip (adopted); `kitchen` (with edge loss and gate) -0.135 vs `k_final`;
  architecture half alone +0.048 vs strip; training half alone -1.206 vs kitchen.
<!-- arms: v2s_kitchen v2s_k_final v2s_w3_karch v2s_w3_ktrain -->
| arm | what changed vs its control (config) | control | encoder | epochs/stop | seeds | score mean (sd) | Δ vs control | verdict | ran by |
|---|---|---|---|---|---:|---|---:|---|---|
| `v2s_kitchen` | edge_w: None→30.0; v2.gate: None→True | `v2s_k_final` | DINOv2 | 30/- | 3 | 50.385 (0.255) | -0.135 | not adopted | Philipp |
| `v2s_k_final` | aux.conn_w: None→0.0; aux.orient_w: None→0.5; progress.alpha: None→0.5; progress.m: None→6; v2… | `v2s_strip` | DINOv2 | 30/- | 3 | 50.520 (0.216) | +0.400 | adopted | Philipp |
| `v2s_w3_karch` | v2.ffn: None→mixffn; v2.gate: None→True; v2.local: strip→dw7; v2.smooth: None→True | `v2s_strip` | DINOv2 | 30/- | 3 | 50.167 (0.102) | +0.048 | not adopted | Philipp |
| `v2s_w3_ktrain` | v2.ffn: mixffn→None; v2.gate: True→None; v2.local: dw7→None; v2.smooth: True→None; variant: v2… | `v2s_kitchen` | DINOv2 | 30/- | 3 | 49.179 (0.072) | -1.206 | not adopted | Philipp |
<!-- /arms -->
- **Conclusion:** the gain needs both halves: the new architecture parts and the new training signals only help
  together.
- **What to try next:** nothing.

#### B16. Placebo arms and short-screen references (the noise yardstick)

- **What it is:** *placebo_draw* makes one extra random draw per batch (shifts the data order); *placebo_param* adds one
  unused parameter (shifts the random initial weights). Neither should change anything. *References* (`w4s_ref`,
  `w5e_ref`, `w5s_ref`) are the 10-epoch versions of the recipe that short-screen arms are compared with.
- **What changed:** the exact setting of each arm is in the config column of the table below (control -> arm).
- **Why we tried it:** to see how much a "nothing" change moves the score. From wave 3 on, arms were judged against
  the reference plus both placebos (9 runs, D021).
- **How we tested it:** each arm in the table was trained with the number of seeds shown and compared, seed by seed, with the control named in its row; Δ is the mean of those paired differences.
- **Result:** placebo Δ from -0.280 to +0.169 (15 arms, 3 seeds each). Placebos fell below
  their reference in 5 of 6 screen seeds and 3 of 3 wave-2 seeds (D021), so a seed-paired "better on 3/3" was easier
  to pass than it looks.
<!-- arms: v2s_placebo_draw v2s_placebo_param v2s_k_placebo v2s_w3_placebo_draw v2s_w3_placebo_param v2s_w4_placebo_draw v2s_w4_placebo_param v2s_w4_rgb_placebo_draw v2s_w4_rgb_placebo_param v2s_w4s_placebo_draw v2s_w4s_placebo_param v2s_w5e_placebo_draw v2s_w5e_placebo_param v2s_w5s_placebo_draw v2s_w5s_placebo_param v2s_w4s_ref v2s_w5e_ref v2s_w5s_ref -->
| arm | what changed vs its control (config) | control | encoder | epochs/stop | seeds | score mean (sd) | Δ vs control | verdict | ran by |
|---|---|---|---|---|---:|---|---:|---|---|
| `v2s_placebo_draw` | placebo_draw: None→True; variant: None→looped | `v2s_base` | DINOv2 | 30/- | 3 | 49.141 (0.061) | -0.280 | control | Philipp |
| `v2s_placebo_param` | v2.placebo_param: None→True; variant: None→v2 | `v2s_base` | DINOv2 | 30/- | 3 | 49.229 (0.276) | -0.191 | control | Philipp |
| `v2s_k_placebo` | placebo_draw: None→True | `v2s_kitchen` | DINOv2 | 30/- | 3 | 50.194 (0.184) | -0.191 | control | Philipp |
| `v2s_w3_placebo_draw` | placebo_draw: None→True | `v2s_k_final` | DINOv2 | 30/- | 3 | 50.689 (0.168) | +0.169 | control | Philipp |
| `v2s_w3_placebo_param` | v2.placebo_param: None→True | `v2s_k_final` | DINOv2 | 30/- | 3 | 50.462 (0.198) | -0.058 | control | Philipp |
| `v2s_w4_placebo_draw` | placebo_draw: None→True | `v2s_w3_gridd4` | DINOv2 | 30/- | 3 | 51.246 (0.099) | -0.033 | control | Philipp |
| `v2s_w4_placebo_param` | v2.placebo_param: None→True | `v2s_w3_gridd4` | DINOv2 | 30/- | 3 | 51.289 (0.140) | +0.010 | control | Philipp |
| `v2s_w4_rgb_placebo_draw` | placebo_draw: None→True | `v2s_w4_rgb` | DINOv2 | 30/- | 3 | 51.541 (0.071) | -0.049 | control | Philipp |
| `v2s_w4_rgb_placebo_param` | v2.placebo_param: None→True | `v2s_w4_rgb` | DINOv2 | 30/- | 3 | 51.587 (0.099) | -0.003 | control | Philipp |
| `v2s_w4s_placebo_draw` | placebo_draw: None→True | `v2s_w4s_ref` | DINOv2 | 10/- | 3 | 50.301 (0.112) | +0.065 | control | Philipp |
| `v2s_w4s_placebo_param` | v2.placebo_param: None→True | `v2s_w4s_ref` | DINOv2 | 10/- | 3 | 50.156 (0.136) | -0.079 | control | Philipp |
| `v2s_w5e_placebo_draw` | placebo_draw: None→True | `v2s_w5e_ref` | DINOv2 | 10/- | 3 | 50.728 (0.077) | +0.011 | control | Philipp |
| `v2s_w5e_placebo_param` | v2.placebo_param: None→True | `v2s_w5e_ref` | DINOv2 | 10/- | 3 | 50.775 (0.191) | +0.057 | control | Philipp |
| `v2s_w5s_placebo_draw` | placebo_draw: None→True | `v2s_w5s_ref` | DINOv2 | 10/- | 3 | 50.571 (0.069) | -0.111 | control | Rocio |
| `v2s_w5s_placebo_param` | v2.placebo_param: None→True | `v2s_w5s_ref` | DINOv2 | 10/- | 3 | 50.667 (0.049) | -0.014 | control | Rocio |
| `v2s_w4s_ref` | epochs: 30→10 | `v2s_w3_gridd4` | DINOv2 | 10/- | 3 | 50.236 (0.144) | -1.044 | control | Philipp |
| `v2s_w5e_ref` | copies.colour: False→None; copies.geometry: none→None; copies.n: 2→None; grid_flip.group: None… | `v2s_x2_dup` | DINOv2 | 10/- | 3 | 50.718 (0.158) | +0.087 | control | Philipp |
| `v2s_w5s_ref` | v2.rgb_readout: None→True | `v2s_w4s_ref` | DINOv2 | 10/- | 3 | 50.682 (0.293) | +0.446 | control | Rocio |
<!-- /arms -->
- **Conclusion:** a change smaller than about 0.3 score points cannot be told apart from a placebo.
- **What to try next:** more seeds (5+) for any claim smaller than 0.3.

---

### Chapter C. Training losses (v2 screen and wave 3, 25 Oct-2 Nov)

**Background.** The base loss per step is BCE + Lovász + 0.5 · soft clDice (3.7). The ideas below add or re-weight
terms, mostly aimed at the clDice and boundary terms of the metric. Arms run by Philipp unless the table says
otherwise.

#### C1. Edge loss

- **What it is:** an extra loss comparing the edges (Sobel gradients) of the predicted and true masks.
- **What changed:** `edge_w` 30 (in `kitchen`); `k_noedge` removes it from kitchen.
- **Why we tried it:** sharper edges for boundary IoU (CascadePSP).
- **How we tested it:** alone (1 seed); leave-one-out from kitchen (3 seeds).
- **Result:** alone -0.766 (1 seed); removing it from kitchen +0.385 (3/3).
<!-- arms: v2s_edgeloss v2s_k_noedge -->
| arm | what changed vs its control (config) | control | encoder | epochs/stop | seeds | score mean (sd) | Δ vs control | verdict | ran by |
|---|---|---|---|---|---:|---|---:|---|---|
| `v2s_edgeloss` | edge_w: None→30.0; variant: None→looped | `v2s_base` | DINOv2 | 30/- | 1 | 48.947 | -0.766 (1 seed) | not adopted | Philipp |
| `v2s_k_noedge` | edge_w: 30.0→None | `v2s_kitchen` | DINOv2 | 30/- | 3 | 50.769 (0.117) | +0.385 | removal adopted | Philipp |
<!-- /arms -->
- **Conclusion:** harmful: removed ("removal adopted"); `k_final` is kitchen without it.
- **What to try next:** nothing.

#### C2. Orientation head

- **What it is:** a training-only head reads the core's tokens and predicts the local road direction in 18 bins of
  10° (3.7). It is thrown away after training; it only shapes what the memory learns.
- **What changed:** `aux.orient_w` 0.5.
- **Why we tried it:** Batra et al. (CVPR 2019) found an orientation head improves road connectivity.
- **How we tested it:** alone on v1; leave-one-out from kitchen.
- **Result:** alone +0.015; removing it from kitchen -0.649 (3/3), the largest leave-one-out cost.
<!-- arms: v2s_orient v2s_k_noorient -->
| arm | what changed vs its control (config) | control | encoder | epochs/stop | seeds | score mean (sd) | Δ vs control | verdict | ran by |
|---|---|---|---|---|---:|---|---:|---|---|
| `v2s_orient` | aux.conn_w: None→0.0; aux.orient_w: None→0.5; variant: None→looped | `v2s_base` | DINOv2 | 30/- | 3 | 49.436 (0.146) | +0.015 | not adopted | Philipp |
| `v2s_k_noorient` | aux.conn_w: 0.0→None; aux.orient_w: 0.5→None | `v2s_kitchen` | DINOv2 | 30/- | 3 | 49.736 (0.140) | -0.649 | not adopted | Philipp |
<!-- /arms -->
- **Conclusion:** kept: useless alone, important in the combination (it probably helps the memory carry direction,
  which the local mixers and the progress loss then use).
- **What to try next:** its weight (0.5) was never tuned.

#### C3. Connectivity head

- **What it is:** a training-only head predicts, for each pixel, whether it and each of its 8 neighbours are both
  road (CoANet).
- **What changed:** `aux.conn_w` 0.5.
- **Why we tried it:** CoANet reports better connectivity with it.
- **How we tested it:** each arm in the table was trained with the number of seeds shown and compared, seed by seed, with the control named in its row; Δ is the mean of those paired differences.
- **Result:** -0.156 on v1; -0.246 on `k_final` (1 seed).
<!-- arms: v2s_conn v2s_w3_conn -->
| arm | what changed vs its control (config) | control | encoder | epochs/stop | seeds | score mean (sd) | Δ vs control | verdict | ran by |
|---|---|---|---|---|---:|---|---:|---|---|
| `v2s_conn` | aux.conn_w: None→0.5; aux.orient_w: None→0.0; variant: None→looped | `v2s_base` | DINOv2 | 30/- | 3 | 49.265 (0.082) | -0.156 | not adopted | Philipp |
| `v2s_w3_conn` | aux.conn_w: 0.0→0.5 | `v2s_k_final` | DINOv2 | 30/- | 1 | 50.503 | -0.246 (1 seed) | not adopted | Philipp |
<!-- /arms -->
- **Conclusion:** not adopted.
- **What to try next:** nothing.

#### C4. Direction-field head

- **What it is:** a training-only head regresses the road's tangent direction as a 2D vector.
- **What changed:** the exact setting of each arm is in the config column of the table below (control -> arm).
- **Why we tried it:** a smoother variant of the orientation idea (Liang et al. 2021).
- **How we tested it:** each arm in the table was trained with the number of seeds shown and compared, seed by seed, with the control named in its row; Δ is the mean of those paired differences.
- **Result:** +0.033 on `k_final` (inside noise).
<!-- arms: v2s_w3_dirfield -->
| arm | what changed vs its control (config) | control | encoder | epochs/stop | seeds | score mean (sd) | Δ vs control | verdict | ran by |
|---|---|---|---|---|---:|---|---:|---|---|
| `v2s_w3_dirfield` | aux.dir_w: None→0.5 | `v2s_k_final` | DINOv2 | 30/- | 3 | 50.553 (0.055) | +0.033 | not adopted | Philipp |
<!-- /arms -->
- **Conclusion:** adds nothing beyond the orientation head. Not adopted.
- **What to try next:** nothing.

#### C5. Skeleton recall loss

- **What it is:** a loss that penalises true centreline pixels the prediction misses (Kirchhoff et al. 2024).
- **What changed:** the exact setting of each arm is in the config column of the table below (control -> arm).
- **Why we tried it:** missed and broken roads are our main error; clDice recall should rise.
- **How we tested it:** each arm in the table was trained with the number of seeds shown and compared, seed by seed, with the control named in its row; Δ is the mean of those paired differences.
- **Result:** +0.106 on v1 (sd 0.36); +0.071 on `k_final`.
<!-- arms: v2s_skelrecall v2s_w3_skelrecall -->
| arm | what changed vs its control (config) | control | encoder | epochs/stop | seeds | score mean (sd) | Δ vs control | verdict | ran by |
|---|---|---|---|---|---:|---|---:|---|---|
| `v2s_skelrecall` | skel_recall_w: None→0.5; variant: None→looped | `v2s_base` | DINOv2 | 30/- | 3 | 49.527 (0.361) | +0.106 | not adopted | Philipp |
| `v2s_w3_skelrecall` | skel_recall_w: None→0.5 | `v2s_k_final` | DINOv2 | 30/- | 3 | 50.591 (0.098) | +0.071 | not adopted | Philipp |
<!-- /arms -->
- **Conclusion:** inside noise. Not adopted. (Tversky, card I1, targets the same error and was adopted.)
- **What to try next:** nothing.

#### C6. clDice loss weight

- **What it is:** the weight of the soft clDice term: 0.3, 0 (removed) or 0.7 instead of 0.5.
- **What changed:** the exact setting of each arm is in the config column of the table below (control -> arm).
- **Why we tried it:** the clDice paper found the weight matters; removing it tests whether it earns its place.
- **How we tested it:** each arm in the table was trained with the number of seeds shown and compared, seed by seed, with the control named in its row; Δ is the mean of those paired differences.
- **Result:** 0.3: +0.013; 0: -0.982 (1 seed); 0.7: -0.286 (1 seed).
<!-- arms: v2s_cldice03 v2s_nocldice v2s_w3_cldice07 -->
| arm | what changed vs its control (config) | control | encoder | epochs/stop | seeds | score mean (sd) | Δ vs control | verdict | ran by |
|---|---|---|---|---|---:|---|---:|---|---|
| `v2s_cldice03` | loss_weights: [1.0, 1.0, 0.5]→[1.0, 1.0, 0.3]; variant: None→looped | `v2s_base` | DINOv2 | 30/- | 3 | 49.434 (0.196) | +0.013 | not adopted | Philipp |
| `v2s_nocldice` | loss_weights: [1.0, 1.0, 0.5]→[1.0, 1.0, 0.0]; variant: None→looped | `v2s_base` | DINOv2 | 30/- | 1 | 48.732 | -0.982 (1 seed) | not adopted | Philipp |
| `v2s_w3_cldice07` | loss_weights: [1.0, 1.0, 0.5]→[1.0, 1.0, 0.7] | `v2s_k_final` | DINOv2 | 30/- | 1 | 50.463 | -0.286 (1 seed) | not adopted | Philipp |
<!-- /arms -->
- **Conclusion:** the clDice loss is needed; 0.5 is fine.
- **What to try next:** nothing.

#### C7. Residual focus

- **What it is:** from step 2 on, each pixel's BCE is weighted by how wrong the previous step was there.
- **What changed:** the exact setting of each arm is in the config column of the table below (control -> arm).
- **Why we tried it:** make later steps focus on what is still wrong.
- **How we tested it:** each arm in the table was trained with the number of seeds shown and compared, seed by seed, with the control named in its row; Δ is the mean of those paired differences.
- **Result:** -0.200 on `k_final` (1 seed).
<!-- arms: v2s_w3_resid -->
| arm | what changed vs its control (config) | control | encoder | epochs/stop | seeds | score mean (sd) | Δ vs control | verdict | ran by |
|---|---|---|---|---|---:|---|---:|---|---|
| `v2s_w3_resid` | resid_focus.lam: None→1.0 | `v2s_k_final` | DINOv2 | 30/- | 1 | 50.549 | -0.200 (1 seed) | not adopted | Philipp |
<!-- /arms -->
- **Conclusion:** not adopted.
- **What to try next:** nothing.

#### C8. Later-heavy step weights

- **What it is:** step weights 0.1 / 0.2 / 0.3 / 0.4 instead of 0.2 / 0.2 / 0.1 / 0.5.
- **What changed:** the exact setting of each arm is in the config column of the table below (control -> arm).
- **Why we tried it:** put more training pressure on later steps (Mosinska et al. 2018), to make them useful.
- **How we tested it:** each arm in the table was trained with the number of seeds shown and compared, seed by seed, with the control named in its row; Δ is the mean of those paired differences.
- **Result:** -0.123 on v1.
<!-- arms: v2s_latew -->
| arm | what changed vs its control (config) | control | encoder | epochs/stop | seeds | score mean (sd) | Δ vs control | verdict | ran by |
|---|---|---|---|---|---:|---|---:|---|---|
| `v2s_latew` | step_weights: [0.2, 0.2, 0.1, 0.5]→[0.1, 0.2, 0.3, 0.4]; variant: None→looped | `v2s_base` | DINOv2 | 30/- | 3 | 49.298 (0.197) | -0.123 | not adopted | Philipp |
<!-- /arms -->
- **Conclusion:** not adopted; the score also needs early steps (K1, K2).
- **What to try next:** nothing; the progress loss (G2) solved the later-step problem differently.

### Chapter D. Data, augmentation and inputs to the refiner (25 Oct-11 Nov)

**Background.** All arms below use cached encoder features unless they say "re-encoded". Two facts guide this
chapter: the encoder is frozen and expensive to re-run, and dev looks different from Train (rural first guesses,
colour cast).

#### D1. First-guess noise

- **What it is:** damage y0 during training: erase squares, cut gaps, add false thin road lines, sometimes wipe it
  (3.7).
- **What changed:** `y0_noise` p 0.5 (and stronger variants: bigger damage; `wipe30` wipes road-bearing tiles 30% of
  the time).
- **Why we tried it:** the refiner should learn to repair the kind of mistakes H0 makes, including an empty guess
  (Batra 2019, SegRefiner).
- **How we tested it:** alone on v1; leave-one-out from kitchen; stronger noise on `k_final`; wipe30 in the wave-5
  short screen.
- **Result:** alone -0.158; removing it from kitchen -0.222; stronger noise -0.286 (1 seed); wipe30 -0.400.
<!-- arms: v2s_y0noise v2s_k_noy0noise v2s_w3_y0strong v2s_w5e_wipe30 -->
| arm | what changed vs its control (config) | control | encoder | epochs/stop | seeds | score mean (sd) | Δ vs control | verdict | ran by |
|---|---|---|---|---|---:|---|---:|---|---|
| `v2s_y0noise` | variant: None→looped; y0_noise.p: None→0.5 | `v2s_base` | DINOv2 | 30/- | 3 | 49.263 (0.161) | -0.158 | not adopted | Philipp |
| `v2s_k_noy0noise` | y0_noise.p: 0.5→None | `v2s_kitchen` | DINOv2 | 30/- | 3 | 50.163 (0.247) | -0.222 | not adopted | Philipp |
| `v2s_w3_y0strong` | y0_noise.blob_px: None→[24, 96]; y0_noise.erase_px: None→[48, 192]; y0_noise.gap_px: None→[6, … | `v2s_k_final` | DINOv2 | 30/- | 1 | 50.463 | -0.286 (1 seed) | not adopted | Philipp |
| `v2s_w5e_wipe30` | y0_noise.p_wipe_road: None→0.3 | `v2s_w5e_ref` | DINOv2 | 10/- | 3 | 50.317 (0.155) | -0.400 | not adopted | Philipp |
<!-- /arms -->
- **Conclusion:** kept at the mild setting (small help inside the combination). Stronger damage, and practising empty
  guesses on road tiles, hurt: the refiner cannot create road from nothing (card F8), and training it to try costs
  elsewhere.
- **What to try next:** nothing at this level; the empty-guess problem belongs to H0 (chapter F).

#### D2. Partial reset of the answer

- **What it is:** during training, before each later step, a random part of the current answer is reset to y0
  (random blocks, or whole road pieces).
- **What changed:** the exact setting of each arm is in the config column of the table below (control -> arm).
- **Why we tried it:** SegRefiner found naive feedback no better than one pass; random partial resets force the model
  to keep correcting.
- **How we tested it:** each arm in the table was trained with the number of seeds shown and compared, seed by seed, with the control named in its row; Δ is the mean of those paired differences.
- **Result:** blocks -0.163; road pieces -0.419 (1 seed).
<!-- arms: v2s_subset v2s_w3_subsetroad -->
| arm | what changed vs its control (config) | control | encoder | epochs/stop | seeds | score mean (sd) | Δ vs control | verdict | ran by |
|---|---|---|---|---|---:|---|---:|---|---|
| `v2s_subset` | answer_subset.pmax: None→0.5; variant: None→looped | `v2s_base` | DINOv2 | 30/- | 3 | 49.257 (0.195) | -0.163 | not adopted | Philipp |
| `v2s_w3_subsetroad` | answer_subset.mode: None→road; answer_subset.pmax: None→0.5 | `v2s_k_final` | DINOv2 | 30/- | 1 | 50.330 | -0.419 (1 seed) | not adopted | Philipp |
<!-- /arms -->
- **Conclusion:** not adopted.
- **What to try next:** nothing.

#### D3. Feature masking

- **What it is:** hide random blocks of the feature grid (set to zero) during training (MAE, Cutout).
- **What changed:** the exact setting of each arm is in the config column of the table below (control -> arm).
- **Why we tried it:** robustness to occlusion, and the loop must fill in from context.
- **How we tested it:** each arm in the table was trained with the number of seeds shown and compared, seed by seed, with the control named in its row; Δ is the mean of those paired differences.
- **Result:** -0.043 on v1; -0.197 on `k_final` (1 seed).
<!-- arms: v2s_featmask v2s_w3_featmask -->
| arm | what changed vs its control (config) | control | encoder | epochs/stop | seeds | score mean (sd) | Δ vs control | verdict | ran by |
|---|---|---|---|---|---:|---|---:|---|---|
| `v2s_featmask` | feat_mask.p: None→0.5; variant: None→looped | `v2s_base` | DINOv2 | 30/- | 3 | 49.377 (0.121) | -0.043 | not adopted | Philipp |
| `v2s_w3_featmask` | feat_mask.p: None→0.5 | `v2s_k_final` | DINOv2 | 30/- | 1 | 50.552 | -0.197 (1 seed) | not adopted | Philipp |
<!-- /arms -->
- **Conclusion:** not adopted (the stress copies already train this).
- **What to try next:** nothing.

#### D4. Grid flips and rotations (D4 group)

- **What it is:** with probability 0.5 per batch, mirror or rotate the cached 64 x 64 feature grid together with the
  labels and the photo (3.7). `gridflip` uses only flips; `gridd4` uses all 7 flips and rotations.
- **What changed:** the exact setting of each arm is in the config column of the table below (control -> arm).
- **Why we tried it:** standard geometric augmentation, but without re-running the encoder (re-encoding is slow and
  needed huge caches). Moving the grid does not mirror the content inside each patch, so it is an approximation; we
  tested whether it helps anyway.
- **How we tested it:** flips on v1; full D4 on `k_final` (pooled controls); flips-only vs D4.
- **Result:** flips on v1 +0.353; **D4 on `k_final` +0.759 (3/3, adopted)**; flips only instead of D4: -0.260.
<!-- arms: v2s_gridflip v2s_w3_gridflip v2s_w3_gridd4 -->
| arm | what changed vs its control (config) | control | encoder | epochs/stop | seeds | score mean (sd) | Δ vs control | verdict | ran by |
|---|---|---|---|---|---:|---|---:|---|---|
| `v2s_gridflip` | grid_flip.p: None→0.5; variant: None→looped | `v2s_base` | DINOv2 | 30/- | 3 | 49.774 (0.138) | +0.353 | not adopted | Philipp |
| `v2s_w3_gridflip` | grid_flip.group: d4→None | `v2s_w3_gridd4` | DINOv2 | 30/- | 3 | 51.019 (0.169) | -0.260 | not adopted | Philipp |
| `v2s_w3_gridd4` | grid_flip.group: None→d4; grid_flip.p: None→0.5 | `v2s_k_final` | DINOv2 | 30/- | 3 | 51.279 (0.152) | +0.759 | adopted | Philipp |
<!-- /arms -->
- **Conclusion:** the best cheap augmentation; the full D4 group beats flips alone.
- **What to try next:** nothing; it is in the final recipe.

#### D5. Real (re-encoded) flips and rotations

- **What it is:** flip or rotate the photo, run the encoder again, and use those features (stored in extra caches).
- **What changed:** the exact setting of each arm is in the config column of the table below (control -> arm).
- **Why we tried it:** the exact version of D4; checks whether the grid approximation loses anything.
- **How we tested it:** each arm in the table was trained with the number of seeds shown and compared, seed by seed, with the control named in its row; Δ is the mean of those paired differences.
- **Result:** flips on v1 -0.044; flips on `k_final` -0.011; rotations on `k_final` +0.303.
<!-- arms: v2s_flipcache v2s_w3_flipcache v2s_w3_rotcache -->
| arm | what changed vs its control (config) | control | encoder | epochs/stop | seeds | score mean (sd) | Δ vs control | verdict | ran by |
|---|---|---|---|---|---:|---|---:|---|---|
| `v2s_flipcache` | flip_cache.p: None→0.5; variant: None→looped | `v2s_base` | DINOv2 | 30/- | 3 | 49.376 (0.143) | -0.044 | not adopted | Philipp |
| `v2s_w3_flipcache` | flip_cache.p: None→0.5 | `v2s_k_final` | DINOv2 | 30/- | 3 | 50.509 (0.172) | -0.011 | not adopted | Philipp |
| `v2s_w3_rotcache` | rot_cache.p: None→0.5 | `v2s_k_final` | DINOv2 | 30/- | 3 | 50.823 (0.076) | +0.303 | not adopted | Philipp |
<!-- /arms -->
- **Conclusion:** no better than the cheap grid moves; the caches were deleted to free disk space (D023).
- **What to try next:** nothing.

#### D6. More stress copies (50% instead of 25%)

- **What it is:** use the staff-style corrupted copy of a tile half of the time instead of a quarter.
- **What changed:** the exact setting of each arm is in the config column of the table below (control -> arm).
- **Why we tried it:** stress A is 20% of the score.
- **How we tested it:** each arm in the table was trained with the number of seeds shown and compared, seed by seed, with the control named in its row; Δ is the mean of those paired differences.
- **Result:** -0.050 on v1; +0.211 on `k_final`; +0.050 on prog16 (2 seeds).
<!-- arms: v2s_stress50 v2s_w3_stress50 v2s_w7_stress50 -->
| arm | what changed vs its control (config) | control | encoder | epochs/stop | seeds | score mean (sd) | Δ vs control | verdict | ran by |
|---|---|---|---|---|---:|---|---:|---|---|
| `v2s_stress50` | stress_fraction: 0.25→0.5; variant: None→looped | `v2s_base` | DINOv2 | 30/- | 3 | 49.371 (0.172) | -0.050 | not adopted | Philipp |
| `v2s_w3_stress50` | stress_fraction: 0.25→0.5 | `v2s_k_final` | DINOv2 | 30/- | 3 | 50.730 (0.185) | +0.211 | not adopted | Philipp |
| `v2s_w7_stress50` | stress_fraction: 0.25→0.5 | `v2s_w5g_prog16` | DINOv2 | 60/33 | 2 | 52.589 (0.180) | +0.050 (2 seeds) | not adopted | Philipp |
<!-- /arms -->
- **Conclusion:** not adopted (inside noise; stress A was already close to clean A).
- **What to try next:** nothing.

#### D7. Noise on the initial memory

- **What it is:** add random noise to the starting state z0 during training.
- **What changed:** the exact setting of each arm is in the config column of the table below (control -> arm).
- **Why we tried it:** a more robust loop that does not depend on an exact starting state.
- **How we tested it:** each arm in the table was trained with the number of seeds shown and compared, seed by seed, with the control named in its row; Δ is the mean of those paired differences.
- **Result:** +0.278 on `k_final` (sd 0.26).
<!-- arms: v2s_w3_znoise -->
| arm | what changed vs its control (config) | control | encoder | epochs/stop | seeds | score mean (sd) | Δ vs control | verdict | ran by |
|---|---|---|---|---|---:|---|---:|---|---|
| `v2s_w3_znoise` | state_noise.p: None→0.5; state_noise.sigma: None→0.5 | `v2s_k_final` | DINOv2 | 30/- | 3 | 50.798 (0.262) | +0.278 | not adopted | Philipp |
<!-- /arms -->
- **Conclusion:** not adopted (inside noise; incompatible with the RGB readout's structured state).
- **What to try next:** nothing.

#### D8. RGB readout

- **What it is:** the photo's edges reshape each step's correction (3.4, step 6).
- **What changed:** the exact setting of each arm is in the config column of the table below (control -> arm).
- **Why we tried it:** the encoder sees 16 px patches; boundary IoU needs exact edges. Staff allowed RGB in the refiner
  (TA, 1 Nov; D024).
- **How we tested it:** 10-epoch short screen, then full length against the pooled controls (D031).
- **Result:** 10 epochs +0.379; **full length +0.310 (3/3, adopted)**. The gain grows with K (K1 +0.0008, K4 +0.0041 A)
  and is larger on rural tiles (D031).
<!-- arms: v2s_w4s_rgb v2s_w4_rgb -->
| arm | what changed vs its control (config) | control | encoder | epochs/stop | seeds | score mean (sd) | Δ vs control | verdict | ran by |
|---|---|---|---|---|---:|---|---:|---|---|
| `v2s_w4s_rgb` | v2.rgb_readout: None→True | `v2s_w4s_ref` | DINOv2 | 10/- | 3 | 50.615 (0.068) | +0.379 | change adopted | Philipp |
| `v2s_w4_rgb` | v2.rgb_readout: None→True | `v2s_w3_gridd4` | DINOv2 | 30/- | 3 | 51.590 (0.130) | +0.310 | adopted | Philipp |
<!-- /arms -->
- **Conclusion:** adopted; the photo helps the later steps most.
- **What to try next:** a richer photo path without letting the photo write masks on its own (D9 tried one and
  failed).

#### D9. RGB detail module

- **What it is:** a bigger, wider photo module that also reads the core's output (replaces the RGB guide).
- **What changed:** the exact setting of each arm is in the config column of the table below (control -> arm).
- **Why we tried it:** recover more detail (estimated +0.4 to +1.8 points beforehand, KL-138).
- **How we tested it:** each arm in the table was trained with the number of seeds shown and compared, seed by seed, with the control named in its row; Δ is the mean of those paired differences.
- **Result:** -1.220 and -1.078 (10 epochs, 3/3); IoU, clDice and boundary IoU all lower.
<!-- arms: v2s_w5r_detail v2s_w5r_detail_small -->
| arm | what changed vs its control (config) | control | encoder | epochs/stop | seeds | score mean (sd) | Δ vs control | verdict | ran by |
|---|---|---|---|---|---:|---|---:|---|---|
| `v2s_w5r_detail` | v2.rgb_detail.dilations: None→[2, 4, 8]; v2.rgb_detail.res: None→2; v2.rgb_detail.width: None→… | `v2s_w5e_ref` | DINOv2 | 10/- | 3 | 49.497 (0.257) | -1.220 | not adopted | Philipp |
| `v2s_w5r_detail_small` | v2.rgb_detail.dilations: None→[2, 4, 8]; v2.rgb_detail.res: None→2; v2.rgb_detail.width: None→8 | `v2s_w5e_ref` | DINOv2 | 10/- | 3 | 49.639 (0.072) | -1.078 | not adopted | Philipp |
<!-- /arms -->
- **Conclusion:** clearly worse; not adopted. It also removed the working guide, so the test mixes "new module" with
  "old guide gone".
- **What to try next:** a version added on top of the existing guide, if anyone wants to reopen it.

#### D10. Colour and photo enrichment

- **What it is:** random changes to the photo before encoding: brightness, contrast, saturation, hue, noise, blur, and
  (in the first version) pixel flips and rotations; the encoder is re-run on the changed photo every time.
- **What changed:** the exact setting of each arm is in the config column of the table below (control -> arm).
- **Why we tried it:** dev looks different from Train (colour cast, rural scenes); seeing varied photos could help
  the model generalise. Owner's own experiment (D027).
- **How we tested it:** full and half strength at 10 epochs; full strength at 30 epochs (owner exception); colour-only
  (no pixel rotations, grid flips kept); mirror-only variants.
- **Result:** full -0.331 and half -0.610 (10 epochs); full at 30 epochs -0.473 vs the grid-flip base it was meant to improve (D032; the
  table's -0.878 compares it with the later RGB colour recipe, which also has the RGB readout); colour-only
  +0.302 (10 epochs) and **+0.086 on the RGB recipe (adopted, D032)**; mirror variants -0.816 and -0.453. The cause of
  the full version's loss: re-encoded pixel rotations (the encoder is not rotation-robust).
<!-- arms: v2s_w4s_enrich v2s_w4s_enrich_half v2s_w4_enrich v2s_w4s_enrich_color v2s_w4_rgb_enrich_color v2s_w4s_enrich_mirror v2s_w4s_enrich_mirror_grid -->
| arm | what changed vs its control (config) | control | encoder | epochs/stop | seeds | score mean (sd) | Δ vs control | verdict | ran by |
|---|---|---|---|---|---:|---|---:|---|---|
| `v2s_w4s_enrich` | enrich.blur: None→1.0; enrich.brightness: None→0.2; enrich.contrast: None→0.2; enrich.hue: Non… | `v2s_w4s_ref` | DINOv2 | 10/- | 3 | 49.905 (0.143) | -0.331 | not adopted | Philipp |
| `v2s_w4s_enrich_half` | enrich.blur: None→0.5; enrich.brightness: None→0.1; enrich.contrast: None→0.1; enrich.hue: Non… | `v2s_w4s_ref` | DINOv2 | 10/- | 3 | 49.626 (0.367) | -0.610 | not adopted | Philipp |
| `v2s_w4_enrich` | enrich.d4: False→None; grid_flip.group: d4→None; grid_flip.p: 0.5→None; v2.rgb_readout: True→N… | `v2s_w4_rgb_enrich_color` | DINOv2 | 30/- | 3 | 50.798 (0.190) | -0.878 | not adopted | Philipp |
| `v2s_w4s_enrich_color` | enrich.blur: None→1.0; enrich.brightness: None→0.2; enrich.contrast: None→0.2; enrich.d4: None… | `v2s_w4s_ref` | DINOv2 | 10/- | 3 | 50.537 (0.173) | +0.302 | change adopted | Philipp |
| `v2s_w4_rgb_enrich_color` | enrich.blur: None→1.0; enrich.brightness: None→0.2; enrich.contrast: None→0.2; enrich.d4: None… | `v2s_w4_rgb` | DINOv2 | 30/- | 3 | 51.676 (0.058) | +0.086 | adopted | Philipp |
| `v2s_w4s_enrich_mirror` | copies.colour: False→None; copies.geometry: none→None; copies.n: 2→None; enrich.d4: False→mirr… | `v2s_x2_dup` | DINOv2 | 10/- | 3 | 49.814 (0.362) | -0.816 | not adopted | Philipp |
| `v2s_w4s_enrich_mirror_grid` | copies.colour: False→None; copies.geometry: none→None; copies.n: 2→None; enrich.d4: False→mirr… | `v2s_x2_dup` | DINOv2 | 10/- | 3 | 50.178 (0.084) | -0.453 | not adopted | Philipp |
<!-- /arms -->
- **Conclusion:** colour-only enrichment kept (small, below the 0.25 margin, so formally "removable", kept by the
  owner and the CV); pixel rotations hurt.
- **What to try next:** TrivialAugment (one random change per view) or an AugMix-style consistency loss aimed at the
  stress test (researched, not tested).

#### D11. Several changed copies of each tile per epoch

- **What it is:** each tile appears 2 or 4 times per epoch: the original plus changed copies (mirror, rotation, grid
  mirror, colour, combinations).
- **What changed:** the exact setting of each arm is in the config column of the table below (control -> arm).
- **Why we tried it:** batch augmentation (Hoffer 2020, Fort 2021) reports gains from several views per sample.
- **How we tested it:** 10 epochs, seed 11 first, against a plain duplicate (`x2_dup`); best ones at 30 epochs.
- **Result:** most copies were within one-seed noise of the plain duplicate; the grid-mirrored copy beat it on 3
  seeds (+0.611), but that control had no geometry at all; on the recipe neither 2 copies nor 4 mixed copies beat one
  copy with grid flips at matched training steps (1 seed).
<!-- arms: v2s_x2_dup v2s_x2_color v2s_x2_gridmirror v2s_x2_mirror v2s_x2_mirror_color v2s_x2_rotate v2s_x2_rotate_color v2s_x2r_dup v2s_x2r_gridmirror v2s_x4r_combo -->
| arm | what changed vs its control (config) | control | encoder | epochs/stop | seeds | score mean (sd) | Δ vs control | verdict | ran by |
|---|---|---|---|---|---:|---|---:|---|---|
| `v2s_x2_dup` | copies.colour: None→False; copies.geometry: None→none; copies.n: None→2; enrich.blur: None→1.0… | `v2s_w4s_ref` | DINOv2 | 10/- | 3 | 50.631 (0.225) | +0.395 | not adopted | Philipp |
| `v2s_x2_color` | copies.colour: False→True | `v2s_x2_dup` | DINOv2 | 10/- | 1 | 50.545 | +0.128 (1 seed) | not adopted | Philipp |
| `v2s_x2_gridmirror` | copies.geometry: none→grid_mirror | `v2s_x2_dup` | DINOv2 | 10/- | 3 | 51.242 (0.051) | +0.611 | not adopted | Philipp |
| `v2s_x2_mirror` | copies.geometry: none→mirror | `v2s_x2_dup` | DINOv2 | 10/- | 1 | 50.577 | +0.160 (1 seed) | not adopted | Philipp |
| `v2s_x2_mirror_color` | copies.colour: False→True; copies.geometry: none→mirror | `v2s_x2_dup` | DINOv2 | 10/- | 1 | 50.625 | +0.208 (1 seed) | not adopted | Philipp |
| `v2s_x2_rotate` | copies.geometry: none→rotate | `v2s_x2_dup` | DINOv2 | 10/- | 1 | 50.627 | +0.210 (1 seed) | not adopted | Philipp |
| `v2s_x2_rotate_color` | copies.colour: False→True; copies.geometry: none→rotate | `v2s_x2_dup` | DINOv2 | 10/- | 1 | 50.672 | +0.255 (1 seed) | not adopted | Philipp |
| `v2s_x2r_dup` | copies.colour: None→True; copies.geometry: None→none; copies.n: None→2; grid_flip.group: d4→No… | `v2s_w4_rgb_enrich_color` | DINOv2 | 30/- | 1 | 50.690 | -1.003 (1 seed) | not adopted | Philipp |
| `v2s_x2r_gridmirror` | copies.geometry: none→grid_mirror | `v2s_x2r_dup` | DINOv2 | 30/- | 1 | 51.578 | +0.888 (1 seed) | not adopted | Philipp |
| `v2s_x4r_combo` | copies.colour: True→[True, True, True]; copies.geometry: none→['grid_mirror', 'rotate', 'mirro… | `v2s_x2r_dup` | DINOv2 | 15/- | 1 | 51.813 | +1.123 (1 seed) | not adopted | Philipp |
<!-- /arms -->
- **Conclusion:** not shown better; not adopted.
- **What to try next:** the owner's multi-view spec (up to 10 views with hard-example replay) was put on hold.

#### D12. Step counter in the memory

- **What it is:** the memory also carries the number of steps taken (t), and a learned vector for min(t, 8) is added to
  the global tokens.
- **What changed:** the exact setting of each arm is in the config column of the table below (control -> arm).
- **Why we tried it:** the model could behave differently early and late; staff allowed a step count (TA, 1 Nov).
- **How we tested it:** each arm in the table was trained with the number of seeds shown and compared, seed by seed, with the control named in its row; Δ is the mean of those paired differences.
- **Result:** +0.063 (10 epochs); -0.122 on RGB (1 seed).
<!-- arms: v2s_w4s_stepcount v2s_w4_rgb_stepcount -->
| arm | what changed vs its control (config) | control | encoder | epochs/stop | seeds | score mean (sd) | Δ vs control | verdict | ran by |
|---|---|---|---|---|---:|---|---:|---|---|
| `v2s_w4s_stepcount` | v2.step_count: None→True | `v2s_w4s_ref` | DINOv2 | 10/- | 3 | 50.299 (0.023) | +0.063 | not adopted | Philipp |
| `v2s_w4_rgb_stepcount` | v2.step_count: None→True | `v2s_w4_rgb` | DINOv2 | 30/- | 1 | 51.607 | -0.122 (1 seed) | not adopted | Philipp |
<!-- /arms -->
- **Conclusion:** not adopted. The model works without knowing the step.
- **What to try next:** nothing.

#### D13. Post-processing of the masks (analysis, no training)

- **What it is:** clean the final mask: remove small components, close small gaps (morphological closing).
- **What changed:** the masks are cleaned after inference; the model is unchanged.
- **Why we tried it:** cheap fixes for specks and gaps; staff allowed post-processing.
- **How we tested it:** 20 settings on the grid-flip model, 3 seeds (job 8396573, D029).
- **Result:** best setting (remove components under 16 px) +0.0115 A vs raw, inside the control spread; every closing
  setting -0.11 to -0.23.
- **Conclusion:** ship raw masks. The worst tiles are rural roads missed entirely, which clean-up cannot fix.
- **What to try next:** nothing; filling the pinholes also lowers the score (KL-152).

### Chapter E. Training length and when to stop (wave 4, 4-11 Nov)

#### E1. Longer training and the stop epoch

- **What it is:** how many epochs to train, and where to stop on the learning-rate schedule.
- **What changed:** 30 -> 60 epochs; stop after epoch 15, 22 or 33.
- **Why we tried it:** per-epoch dev curves peaked in the middle of the cosine schedule and then fell, which looks like
  late overfitting or a learning-rate effect (anomaly F2, D040).
- **How we tested it:** 60 epochs without a stop (v1, RGB, colour recipe); 30 epochs stopped at 15 and 22 (1 seed);
  60 epochs stopped at 33 (3 seeds). The stop epoch was chosen on the CV per-epoch curves (paired one-standard-error
  rule, `scripts/cv_epoch.py`).
- **Result:** v1 at 60 epochs -0.332; RGB at 60 -0.922 (1 seed); colour recipe at 60 +0.135 (1 seed); 30 stopped at 15
  +0.320 and at 22 +0.285 (1 seed); **60 stopped at 33 +0.641 (3/3, adopted)**. The 60-epoch plan peaks higher (dev A4
  0.5327 at epoch 33, seed 11) than the 30-epoch plan (0.5245 at epoch 16).
<!-- arms: v2s_long60 v2s_w4_rgb_e60 v2s_w4_rgb_enrich_color_e60 v2s_w4_rgb_enrich_color_e30s15 v2s_w4_rgb_enrich_color_e30s22 v2s_w4_rgb_enrich_color_e60s33 -->
| arm | what changed vs its control (config) | control | encoder | epochs/stop | seeds | score mean (sd) | Δ vs control | verdict | ran by |
|---|---|---|---|---|---:|---|---:|---|---|
| `v2s_long60` | epochs: 30→60; variant: None→looped | `v2s_base` | DINOv2 | 60/- | 3 | 49.089 (0.333) | -0.332 | not adopted | Philipp |
| `v2s_w4_rgb_e60` | epochs: 30→60 | `v2s_w4_rgb` | DINOv2 | 60/- | 1 | 50.807 | -0.922 (1 seed) | change adopted | Philipp |
| `v2s_w4_rgb_enrich_color_e60` | epochs: 30→60 | `v2s_w4_rgb_enrich_color` | DINOv2 | 60/- | 1 | 51.828 | +0.135 (1 seed) | change adopted | Philipp |
| `v2s_w4_rgb_enrich_color_e30s15` | stop_epoch: None→15 | `v2s_w4_rgb_enrich_color` | DINOv2 | 30/15 | 1 | 52.013 | +0.320 (1 seed) | not adopted | Philipp |
| `v2s_w4_rgb_enrich_color_e30s22` | stop_epoch: None→22 | `v2s_w4_rgb_enrich_color` | DINOv2 | 30/22 | 1 | 51.978 | +0.285 (1 seed) | not adopted | Philipp |
| `v2s_w4_rgb_enrich_color_e60s33` | epochs: 30→60; stop_epoch: None→33 | `v2s_w4_rgb_enrich_color` | DINOv2 | 60/33 | 3 | 52.317 (0.067) | +0.641 | adopted | Philipp |
<!-- /arms -->
- Note: in the table, `v2s_w4_rgb_e60` shows "change adopted" although it lost (-0.922): the 60-epoch schedule was
  adopted later, but only with the stop at epoch 33 (Part 0 note).
- **Conclusion:** a long cosine stopped in its middle is better than a short one run to the end. Confound: it also has
  10% more training steps than its control.
- **What to try next:** a cooldown to zero learning rate at the stop epoch was tried later and did not help (card H3).
  For the final recipe the rule picked epoch 21 and the owner kept 33 (D062, card I3).

---

### Chapter F. Better inputs: the encoder and the first guess (Rocio's track, 6-26 Nov)

**Background.** The October probes (A10) and the strata showed that the biggest loss is on rural tiles where H0 sees
no road at all: the refiner then adds almost nothing (KL-018: H0 was empty on 189 of 436 road-bearing dev-rural
tiles, 43%, but on only about 2% of comparable Train tiles). Rocio owned this track: she wrote each test's rule
before running it (`experiments/`, D035-D060), first on the first-guess head alone (cheap), then through the full
refiner. Numbers marked "(recorded in Dxxx)" are copied from her entries.

#### F1. Encoder choice: DINOv3-L/16

- **Who:** Rocio (D035 screen, D041 full length, D046 on the recipe); Philipp (licence and packaging, D064).
- **What it is:** replace the DINOv2-B/14 encoder (768 numbers per patch, 896 px input) with DINOv3-L/16 (1024
  numbers per patch, 1024 px input), a larger and newer self-supervised encoder (3.2).
- **What changed:** the exact setting of each arm is in the config column of the table below (control -> arm).
- **Why we tried it:** a better encoder should improve both the first guess and the features the refiner reads.
- **How we tested it:** in three stages, each with a rule fixed before the run.
  1. *Shard screen (D035):* first-guess head only, 5 epochs, about 900 tiles, 3 seeds. DINOv2 with its last 4 layers
     +0.0041 A (fails), DINOv3-B/16 -0.0079 (fails), **DINOv3-L/16 +0.0163 (passes, 3/3)** (recorded in D035).
  2. *Full length (D041):* H0 on DINOv3-L reaches dev A 0.4883 vs 0.4646 for DINOv2 (+0.0237); plain v1 refiner on it
     +1.499 score vs v1 (3/3).
  3. *On the real recipe (D046):* the 60-epoch colour recipe on DINOv3-L, +0.961 (3/3), inside the predicted range.
- **Result:** see the table.
<!-- arms: refiner_v1_v3l v2s_w4_rgb_enrich_color_e60s33_v3l -->
| arm | what changed vs its control (config) | control | encoder | epochs/stop | seeds | score mean (sd) | Δ vs control | verdict | ran by |
|---|---|---|---|---|---:|---|---:|---|---|
| `refiner_v1_v3l` | baseline_sha256: 5b8a77b3→843e2828; encoder: dinov2_b14_896→dinov3_l16_1024 | `v2s_base` | DINOv3-L | 30/- | 3 | 50.919 (0.184) | +1.499 | change adopted | Rocio |
| `v2s_w4_rgb_enrich_color_e60s33_v3l` | baseline_sha256: 5b8a77b3→843e2828; encoder: dinov2_b14_896→dinov3_l16_1024 | `v2s_w4_rgb_enrich_color_e60s33` | DINOv3-L | 60/33 | 3 | 53.279 (0.170) | +0.961 | adopted | Rocio |
<!-- /arms -->
- **Conclusion:** adopted: the largest single gain on the adopted path. The licence allows redistribution with the
  licence file and a "Built with DINOv3" notice (`docs/STAFF_ANSWERS.md`, 20 Nov; KL-125, KL-144). Rocio found and
  fixed several real bugs on the way where code bypassed the encoder switch and silently used DINOv2 (D046, D048,
  D050; the sixth instance in D056).
- **What to try next:** fine-tuning the encoder lightly (LoRA) was considered and never tested; intermediate-layer
  features of DINOv3-L were not tested.

#### F2. Higher input resolution (2048 px)

- **Who:** Rocio and Philipp (KL-154).
- **What it is:** feed the encoder 2048 px instead of 1024 px (a 128 x 128 grid), pooled back to 64 x 64 for the refiner.
- **What changed:** the exact setting of each arm is in the config column of the table below (control -> arm).
- **Why we tried it:** finer patches (8 px of the original tile each) could sharpen thin roads and edges.
- **How we tested it:** H0 pilot (KL-154), then the D053 recipe on 2048 px features, 3 seeds.
- **Result:** full-Train H0 0.4857 at 2048 px vs 0.4883 at 1024 px; recipe -0.214 (SE 0.248); training cost 12.5 vs
  3.9 GPU-hours.
<!-- arms: v2s_w6_lr5e4_hole2_v3l2048p -->
| arm | what changed vs its control (config) | control | encoder | epochs/stop | seeds | score mean (sd) | Δ vs control | verdict | ran by |
|---|---|---|---|---|---:|---|---:|---|---|
| `v2s_w6_lr5e4_hole2_v3l2048p` | baseline_sha256: 843e2828→c56bbcf3; encoder: dinov3_l16_1024→dinov3_l16_2048p | `v2s_w6_lr5e4_hole2_v3l` | DINOv3-L 2048 | 60/33 | 3 | 53.957 (0.293) | -0.214 | not adopted | Philipp |
<!-- /arms -->
- **Conclusion:** no gain at three times the cost. Not adopted.
- **What to try next:** the raw 128 x 128 grid (not pooled) helped the H0 pilot (+0.014 A, KL-154) but was never tried
  in the refiner; it would need a refiner that runs on 4x more tokens.

#### F3. A first guess that has seen dev-like images ("val_like" H0)

- **Who:** Rocio (D042, D044, D049-D051); Philipp's request for the final combination.
- **What it is:** train H0 on Train plus the 86 holdout tiles that do not touch any dev tile, so the head has seen
  Val-like (rural) imagery. The refiner trains on out-of-fold versions of this head.
- **What changed:** `fold_heads` -> `val_like_fold`, and the evaluation uses the matching head.
- **Why we tried it:** H1 step A (D042) showed that heads which saw other-region imagery leave far fewer rural road
  tiles empty (43% -> 2-7%).
- **How we tested it:** first-guess metrics, then full refiner runs on several recipes, 3 seeds each; a
  leave-one-region-out check against leakage.
- **Result:** of the 198 dev road tiles the Train-only head misses completely, 78% now get some road (mean road IoU
  0.127 on them); 36% of correctly empty tiles get some false road (recorded in D042). On the held-out region, recall
  was 96.7% (one fold, recorded in D042): generalisation, not leakage. Refiner runs on DINOv2: +2.372 on v1, +1.515 on
  the colour recipe, +1.492 on the 60-epoch recipe (adopted on the DINOv2 path), +0.960 on prog16 (and +1.171 together with the hole loss).
  On DINOv3-L: +0.480 on the colour recipe but -0.050 against the DINOv2 val_like model, failing the switch rule (D050);
  with prog16 only +0.022 (D051).
<!-- arms: refiner_v1_val_like v2s_w4_rgb_enrich_color_val_like v2s_w4_rgb_enrich_color_e60s33_val_like v2s_w4_rgb_enrich_color_e60s33_val_like_v3l v2s_w5g_prog16_val_like_v3l v2s_w6b_vl_prog16 v2s_w6b_vl_prog16_hole2 -->
| arm | what changed vs its control (config) | control | encoder | epochs/stop | seeds | score mean (sd) | Δ vs control | verdict | ran by |
|---|---|---|---|---|---:|---|---:|---|---|
| `refiner_v1_val_like` | fold_heads: None→val_like_fold | `v2s_base` | DINOv2 | 30/- | 3 | 51.793 (0.210) | +2.372 | change adopted | Rocio |
| `v2s_w4_rgb_enrich_color_val_like` | fold_heads: None→val_like_fold | `v2s_w4_rgb_enrich_color` | DINOv2 | 30/- | 3 | 53.191 (0.100) | +1.515 | change adopted | Rocio |
| `v2s_w4_rgb_enrich_color_e60s33_val_like` | fold_heads: None→val_like_fold | `v2s_w4_rgb_enrich_color_e60s33` | DINOv2 | 60/33 | 3 | 53.809 (0.109) | +1.492 | adopted | Rocio |
| `v2s_w4_rgb_enrich_color_e60s33_val_like_v3l` | fold_heads: None→val_like_fold | `v2s_w4_rgb_enrich_color_e60s33_v3l` | DINOv3-L | 60/33 | 3 | 53.759 (0.222) | +0.480 | change adopted | Rocio |
| `v2s_w5g_prog16_val_like_v3l` | fold_heads: None→val_like_fold | `v2s_w5g_prog16_v3l` | DINOv3-L | 60/33 | 3 | 53.961 (0.489) | +0.022 | change adopted | Rocio |
| `v2s_w6b_vl_prog16` | fold_heads: None→val_like_fold | `v2s_w5g_prog16` | DINOv2 | 60/33 | 3 | 53.554 (0.058) | +0.960 | change adopted | Philipp |
| `v2s_w6b_vl_prog16_hole2` | fold_heads: None→val_like_fold; interior_w.lam: None→2.0; interior_w.r: None→2 | `v2s_w5g_prog16` | DINOv2 | 60/33 | 3 | 53.765 (0.162) | +1.171 | change adopted | Philipp |
<!-- /arms -->
- Note: the DINOv3-L rows show "change adopted" because the val_like idea was kept on the DINOv2 path; on DINOv3-L it
  was not adopted (the final model uses the all-data head, F7).
- **Conclusion:** a big gain on DINOv2 and almost nothing on DINOv3-L: the better encoder already fixes most empty
  rural guesses. The final model instead uses an H0 trained on all labelled data (F7), which includes this imagery.
- **What to try next:** nothing on this path; the remaining missed rural roads (Part 6, J8) need something new.

#### F4. Other first-guess heads: clDice-mix loss, bigger head, flips, oversampling

- **Who:** Rocio (D036, D038).
- **What it is:** four ways to improve H0 on its own: train it with the refiner's clDice-mix loss; a bigger head (3 convs,
  256 channels); grid flips; oversampling tiles with little road.
- **What changed:** the exact setting of each arm is in the config column of the table below (control -> arm).
- **Why we tried it:** a better y0 might pass through to a better final mask.
- **How we tested it:** H0 alone against a 3-seed baseline (0.4666 mean; bar 0.4778, rule fixed before the run); then
  one full refiner run on the winner (D038).
- **Result:** clDice-mix H0 0.4800 (+0.0133, 3/3) passes; bigger head +0.0019, flips +0.0037, oversampling -0.0007 miss
  the bar (recorded in D036). The refiner trained on the clDice-mix first guesses scored -0.428 vs its control (3/3).
<!-- arms: v2s_w3_gridd4_mixh0 -->
| arm | what changed vs its control (config) | control | encoder | epochs/stop | seeds | score mean (sd) | Δ vs control | verdict | ran by |
|---|---|---|---|---|---:|---|---:|---|---|
| `v2s_w3_gridd4_mixh0` | fold_heads: None→mix_fold | `v2s_w3_gridd4` | DINOv2 | 30/- | 3 | 50.851 (0.069) | -0.428 | not adopted | Rocio |
<!-- /arms -->
- **Conclusion:** a better y0 alone did not survive into a better final mask. Suspected cause (KL-132, unconfirmed): the
  refiner trained on the better heads' first guesses but was evaluated with the old head, so it trained on a
  different kind of mistake than it saw at test time.
- **What to try next:** repeat with the matching head at evaluation time.

#### F5. Colour-shifted H0 training (H2)

- **Who:** Rocio (D043). No refiner arm.
- **What it is:** train H0 on Train plus a copy shifted towards dev's measured blue-red colour cast (re-measured first:
  Train-rural 0.011 vs dev 0.044).
- **What changed:** H0's training data: Train plus a colour-shifted copy (no Val labels).
- **Why we tried it:** test whether colour cast, rather than unseen scenery, explains the empty rural guesses, without
  touching any Val labels.
- **How we tested it:** H0 alone on dev, 3 seeds, against the bar 0.4778 fixed before the run (D036).
- **Result:** dev A 0.4666, below the bar 0.4778; recall on the 198 missed tiles 22.6% (val_like: 78.3%), false-road
  cost 15.2% (recorded in D043).
- **Conclusion:** colour cast is a minor factor; the val_like gain came mostly from scenery. Not adopted.
- **What to try next:** nothing.

#### F6. Per-tile feature standardisation in H0 (H4)

- **Who:** Rocio (D056, D058).
- **What it is:** normalise each tile's features (InstanceNorm, no learned parameters) before the H0 head, removing a
  tile's own brightness-like offset in feature space (IBN-Net idea).
- **What changed:** the exact setting of each arm is in the config column of the table below (control -> arm).
- **Why we tried it:** a fix for appearance shift between regions.
- **How we tested it:** H0 alone, then through the full D053 recipe (bar: more than 2 SE better on 3/3 seeds).
- **Result:** H0 +0.0099 A (recorded in D056); in the full loop +0.078 (SE 0.234).
<!-- arms: v2s_w6_lr5e4_hole2_std -->
| arm | what changed vs its control (config) | control | encoder | epochs/stop | seeds | score mean (sd) | Δ vs control | verdict | ran by |
|---|---|---|---|---|---:|---|---:|---|---|
| `v2s_w6_lr5e4_hole2_std` | fold_heads: None→std_fold | `v2s_w6_lr5e4_hole2_v3l` | DINOv3-L | 60/33 | 3 | 54.248 (0.275) | +0.078 | not adopted | Rocio |
<!-- /arms -->
- **Conclusion:** a real first-guess gain that did not survive the loop. Rejected. A key-format bug was caught before
  training (D058).
- **What to try next:** nothing.

#### F7. The all-data first-guess head for the final model

- **Who:** Rocio (D045 for DINOv2, D052 for DINOv3-L).
- **What it is:** the final model trains on all 4191 tiles, so it needs (a) an H0 trained on all tiles for inference
  and (b) out-of-fold heads for training. Built 15 CV heads plus one all-data head on DINOv3-L.
- **Why (detail):** using the Train-only head at test time while training on all data would create the same mismatch as F4.
- **What changed:** H0's training data: all 4191 labelled tiles.
- **Why we tried it:** the final model trains on all data, so its first-guess head must too.
- **How we tested it:** built from the 15 CV fold heads (D033) plus one head with no fold left out; checked through the package reproduction (3.9).
- **Result:** `baseline_h0_cv5_v1_all` (sha256 `008a02a4...`), used by the final model (D063). No dev score (it has
  seen dev).
- **Conclusion:** done; part of the hand-in.
- **What to try next:** nothing.

#### F8. Why does the refiner not find roads that H0 missed? (E4 gate test)

- **Who:** Rocio (`experiments/E4_f3_gate_test_rocio.md`, job 8516155). No new training.
- **What it is:** an experiment on the v1 model: give the refiner a small seed of road (a 16 px disc) on tiles where H0
  missed everything (A), compare with normal tiles (B), and with normal tiles whose first guess was blanked (C).
- **What changed:** nothing in training; the test-time first guess is seeded or blanked.
- **Why we tried it:** two explanations for the missed rural roads: the refiner learned "empty y0 means no road"
  (a gate), or the features carry no road signal there (faint evidence).
- **How we tested it:** v1 seed 11, K4, 198 missed and 198 found dev tiles; road recall outside the seed disc.
- **Result:** road recall outside the seed: A 0.0038, B 0.626, C 0.0001. Healthy tiles with a blanked first guess fail
  just like the missed tiles.
- **Conclusion:** the features are not the problem: the failure travels with the first guess. The refiner cannot
  create road from nothing; whether that is a learned gate or a reach limit is not settled. Rocio's prediction ("faint
  evidence") was refuted and she recorded it as such. Also from this track: a hand check found 24 of 25 missed rural
  tiles are real misses, not label errors (KL-018).
- **What to try next:** a refiner that can "seed" road itself (larger reach on empty tiles, or an H0 with higher
  recall); hard-example replay of these tiles in training.

### Chapter G. Making later steps useful: loop stabilisers (wave 5, 9-20 Nov)

**Background.** In October, A peaked at K1-K4 and fell after that (A10, A1). A good looped model should get better or
at least stay good with more steps. Loop arms had to keep the score and improve the loop gain G = A4 - A1 (D037,
D039). Most were first run as 10-epoch screens with their own references and placebos (`w5e_*`, `w5k_*`, `w5s_*`;
the `w5s` screen was Rocio's).

#### G1. Progress loss (first version, depth up to 6)

- **What it is:** half of the loss comes from running the loop a random number of silent steps (no gradient), then a
  few steps with gradient, scoring only the last (Bansal et al. 2022, 3.7). m = 6 means depths up to 6.
- **What changed:** the exact setting of each arm is in the config column of the table below (control -> arm).
- **Why we tried it:** the model must be good after any number of steps, not only after exactly 4.
- **How we tested it:** each arm in the table was trained with the number of seeds shown and compared, seed by seed, with the control named in its row; Δ is the mean of those paired differences.
- **Result:** alone on v1 -0.076; removing it from kitchen -0.206 (3/3).
<!-- arms: v2s_progress v2s_k_noprogress -->
| arm | what changed vs its control (config) | control | encoder | epochs/stop | seeds | score mean (sd) | Δ vs control | verdict | ran by |
|---|---|---|---|---|---:|---|---:|---|---|
| `v2s_progress` | progress.alpha: None→0.5; progress.m: None→6; variant: None→looped | `v2s_base` | DINOv2 | 30/- | 3 | 49.344 (0.154) | -0.076 | not adopted | Philipp |
| `v2s_k_noprogress` | progress.alpha: 0.5→None; progress.m: 6→None | `v2s_kitchen` | DINOv2 | 30/- | 3 | 50.179 (0.348) | -0.206 | not adopted | Philipp |
<!-- /arms -->
- **Conclusion:** kept in `k_final`: it earns its place in the combination.
- **What to try next:** train deeper (G2).

#### G2. prog16: train the loop at depths up to 16

- **What it is:** the progress loss with m = 16 (silent steps 0-15) and at most 4 steps with gradient (so memory use
  stays like a 4-step unroll).
- **What changed:** the exact setting of each arm is in the config column of the table below (control -> arm).
- **Why we tried it:** at m = 6 the model never practised long loops, and K8 was worse than K4.
- **How we tested it:** 10-epoch screen, 30 epochs, final schedule on DINOv2, then on DINOv3-L (Rocio, D047, prediction
  fixed first); long-K sweeps to K16 (D048, D057).
- **Result:** +0.174 (10 epochs), +0.178 (30 epochs), +0.277 (final schedule, DINOv2), **+0.660 on DINOv3-L (3/3,
  adopted)**. A8 - A4 turned from about -0.7 points to about 0 or positive; the loop gain G grew (1.33 -> 1.89 points
  of A on DINOv3-L). Long-K sweep: the peak moved later (K4-K7) and A decays only slowly to K16 (-0.004 to -0.009 A).
<!-- arms: v2s_w5k_prog16 v2s_w5f_prog16 v2s_w5g_prog16 v2s_w5g_prog16_v3l -->
| arm | what changed vs its control (config) | control | encoder | epochs/stop | seeds | score mean (sd) | Δ vs control | verdict | ran by |
|---|---|---|---|---|---:|---|---:|---|---|
| `v2s_w5k_prog16` | progress.m: 6→16; progress.window: None→4 | `v2s_w5e_ref` | DINOv2 | 10/- | 3 | 50.891 (0.195) | +0.174 | change adopted | Philipp |
| `v2s_w5f_prog16` | progress.m: 6→16; progress.window: None→4 | `v2s_w4_rgb_enrich_color` | DINOv2 | 30/- | 3 | 51.854 (0.292) | +0.178 | change adopted | Philipp |
| `v2s_w5g_prog16` | progress.m: 6→16; progress.window: None→4 | `v2s_w4_rgb_enrich_color_e60s33` | DINOv2 | 60/33 | 3 | 52.594 (0.237) | +0.277 | adopted | Philipp |
| `v2s_w5g_prog16_v3l` | progress.m: 6→16; progress.window: None→4 | `v2s_w4_rgb_enrich_color_e60s33_v3l` | DINOv3-L | 60/33 | 3 | 53.939 (0.274) | +0.660 | adopted | Rocio |
<!-- /arms -->
- **Conclusion:** the key fix for "later steps add nothing": training at many depths made the loop stable. Its gain
  was larger on DINOv3-L than predicted (D047).
- **What to try next:** even deeper training (m 32), or a matched untied control with a depth signal (J3).

#### G3. Random number of steps per batch

- **What it is:** each batch unrolls K steps with K random between 1 and 6 (or 8), all steps weighted equally.
- **What changed:** the exact setting of each arm is in the config column of the table below (control -> arm).
- **Why we tried it:** an "anytime" model, good at any K.
- **How we tested it:** each arm in the table was trained with the number of seeds shown and compared, seed by seed, with the control named in its row; Δ is the mean of those paired differences.
- **Result:** K up to 6 on v1 -0.555 (1 seed); K up to 8: +0.078 (Rocio's screen), +0.063.
<!-- arms: v2s_randk v2s_w5s_randk8 v2s_w5e_k8 -->
| arm | what changed vs its control (config) | control | encoder | epochs/stop | seeds | score mean (sd) | Δ vs control | verdict | ran by |
|---|---|---|---|---|---:|---|---:|---|---|
| `v2s_randk` | p_k6: 0.1→0.0; random_k.kmax: None→6; variant: None→looped | `v2s_base` | DINOv2 | 30/- | 1 | 49.159 | -0.555 (1 seed) | not adopted | Philipp |
| `v2s_w5s_randk8` | grad_accum: None→2; p_k6: 0.1→0.0; random_k.kmax: None→8 | `v2s_w5s_ref` | DINOv2 | 10/- | 3 | 50.760 (0.013) | +0.078 | not adopted | Rocio |
| `v2s_w5e_k8` | grad_accum: None→2; p_k6: 0.1→0.0; random_k.kmax: None→8 | `v2s_w5e_ref` | DINOv2 | 10/- | 3 | 50.781 (0.070) | +0.063 | not adopted | Philipp |
<!-- /arms -->
- **Conclusion:** not adopted; prog16 does the same job better.
- **What to try next:** nothing.

#### G4. Stay loss (do not add road on road-free tiles)

- **What it is:** on tiles without road, penalise any logit that rises above the first guess (or above -4).
- **What changed:** the exact setting of each arm is in the config column of the table below (control -> arm).
- **Why we tried it:** the loop adds false road on empty tiles (J8).
- **How we tested it:** each arm in the table was trained with the number of seeds shown and compared, seed by seed, with the control named in its row; Δ is the mean of those paired differences.
- **Result:** +0.086 (10 epochs), +0.128 (30 epochs), -0.034 on prog16.
<!-- arms: v2s_w5e_stay_k8 v2s_w5f_stay_k8 v2s_w5g_prog16_stay -->
| arm | what changed vs its control (config) | control | encoder | epochs/stop | seeds | score mean (sd) | Δ vs control | verdict | ran by |
|---|---|---|---|---|---:|---|---:|---|---|
| `v2s_w5e_stay_k8` | grad_accum: None→2; p_k6: 0.1→0.0; random_k.kmax: None→8; stay_w: None→1.0 | `v2s_w5e_ref` | DINOv2 | 10/- | 3 | 50.804 (0.088) | +0.086 | not adopted | Philipp |
| `v2s_w5f_stay_k8` | grad_accum: None→2; p_k6: 0.1→0.0; random_k.kmax: None→8; stay_w: None→1.0 | `v2s_w4_rgb_enrich_color` | DINOv2 | 30/- | 3 | 51.804 (0.078) | +0.128 | not adopted | Philipp |
| `v2s_w5g_prog16_stay` | grad_accum: None→2; p_k6: 0.1→0.0; random_k.kmax: None→8; stay_w: None→1.0 | `v2s_w5g_prog16` | DINOv2 | 60/33 | 3 | 52.560 (0.099) | -0.034 | not adopted | Philipp |
<!-- /arms -->
- **Conclusion:** inside noise; not adopted.
- **What to try next:** a stay loss measured on the false-positive rate, not the total score.

#### G5. Gate on the mask update ("delta gate")

- **What it is:** a learned per-pixel gate (starting open) multiplies each step's correction.
- **What changed:** the exact setting of each arm is in the config column of the table below (control -> arm).
- **Why we tried it:** let the model switch off updates where the answer is already right (Rocio's screen, D037).
- **How we tested it:** each arm in the table was trained with the number of seeds shown and compared, seed by seed, with the control named in its row; Δ is the mean of those paired differences.
- **Result:** -0.331 (10 epochs, 3/3).
<!-- arms: v2s_w5s_deltagate -->
| arm | what changed vs its control (config) | control | encoder | epochs/stop | seeds | score mean (sd) | Δ vs control | verdict | ran by |
|---|---|---|---|---|---:|---|---:|---|---|
| `v2s_w5s_deltagate` | v2.delta_gate: None→True | `v2s_w5s_ref` | DINOv2 | 10/- | 3 | 50.351 (0.131) | -0.331 | not adopted | Rocio |
<!-- /arms -->
- **Conclusion:** not adopted.
- **What to try next:** nothing.

#### G6. Damped updates

- **What it is:** each step's update is multiplied by 0.9^t, so later steps change less.
- **What changed:** the exact setting of each arm is in the config column of the table below (control -> arm).
- **Why we tried it:** force convergence instead of drift.
- **How we tested it:** each arm in the table was trained with the number of seeds shown and compared, seed by seed, with the control named in its row; Δ is the mean of those paired differences.
- **Result:** +0.044 (10 epochs).
<!-- arms: v2s_w5k_damp -->
| arm | what changed vs its control (config) | control | encoder | epochs/stop | seeds | score mean (sd) | Δ vs control | verdict | ran by |
|---|---|---|---|---|---:|---|---:|---|---|
| `v2s_w5k_damp` | v2.damp: None→0.9 | `v2s_w5e_ref` | DINOv2 | 10/- | 3 | 50.762 (0.199) | +0.044 | not adopted | Philipp |
<!-- /arms -->
- **Conclusion:** not adopted (inside noise).
- **What to try next:** nothing.

#### G7. Core dropout (Tony)

- **Who:** Tony (`experiments/cdrop*_tblst800.md`, `roadseg/core_dropout.py`, `scripts/cdrop.py`; merged to main 1 Dec).
- **What it is:** dropout (randomly zeroing a fraction p of values) on the outputs of the local mixer, attention and
  MixFFN in all 3 core blocks, during training only; each step draws new masks. No change at inference.
- **What changed:** `core_dropout.p` 0.1, 0.3, 0.5 on the colour recipe (30 epochs).
- **Why we tried it:** the dev curve of this recipe peaked at epoch 16 of 30, which looks like overfitting; dropout is
  the standard regulariser for transformer blocks and had never been tried in the core.
- **How we tested it:** prediction and decision rule committed before any evaluation; seed 11 first, seeds 12-13 only
  if not clearly worse; a "pre-check" run with p = 0 confirmed the wrapper reproduces the reference exactly at the
  first training steps.
- **Result:** p 0.1: -0.036 (1 seed); p 0.3: +0.181 (3 seeds, "removable: not worse, no gain"); the p 0.3 rerun with
  identical settings: +0.057, and its seed 11 scored 0.628 lower than the first run; p 0.5: -0.520 (seed 11 fell below the reference, so by the pre-registered rule the arm was dropped; seeds 12
  and 13 had already been started and are reported for completeness, all below the reference).
<!-- arms: tblst800_w4_rgb_enrich_color_cdrop10 tblst800_w4_rgb_enrich_color_cdrop30 tblst800_w4_rgb_enrich_color_cdrop30_rerun tblst800_w4_rgb_enrich_color_cdrop50 -->
| arm | what changed vs its control (config) | control | encoder | epochs/stop | seeds | score mean (sd) | Δ vs control | verdict | ran by |
|---|---|---|---|---|---:|---|---:|---|---|
| `tblst800_w4_rgb_enrich_color_cdrop10` | core_dropout.p: None→0.1 | `v2s_w4_rgb_enrich_color` | DINOv2 | 30/- | 1 | 51.657 | -0.036 (1 seed) | not adopted | Tony |
| `tblst800_w4_rgb_enrich_color_cdrop30` | core_dropout.p: None→0.3 | `v2s_w4_rgb_enrich_color` | DINOv2 | 30/- | 3 | 51.857 (0.300) | +0.181 | not adopted | Tony |
| `tblst800_w4_rgb_enrich_color_cdrop30_rerun` | core_dropout.p: None→0.3 | `v2s_w4_rgb_enrich_color` | DINOv2 | 30/- | 3 | 51.733 (0.207) | +0.057 | not adopted | Tony |
| `tblst800_w4_rgb_enrich_color_cdrop50` | core_dropout.p: None→0.5 | `v2s_w4_rgb_enrich_color` | DINOv2 | 30/- | 3 | 51.156 (0.119) | -0.520 | not adopted | Tony |
<!-- /arms -->
- **Conclusion:** dropout adds nothing measurable. Tony's rerun produced one of the project's most important method
  findings (KL-150): training with the same seed, settings and data order is not reproducible on GPU (the Lovász
  backward has no deterministic kernel), and the drift reaches 0.63 score points, more than many effects we judged.
  So any single-seed difference below about 0.6 cannot be attributed to the change. (In October, retraining the same
  config gave bit-identical weights, cards A1 and A4; the later recipe (with colour enrichment)
  did not reproduce exactly. Why it changed is not determined.)
- **What to try next:** dropout on the attention weights (not covered by the hooks, KL-149); deterministic training
  (a deterministic Lovász implementation) to shrink the rerun noise.

#### G8. Sharpness-aware minimisation (SAM, ASAM)

- **What it is:** an optimiser that looks for flat minima: it nudges the weights uphill, computes the gradient there,
  and steps with that gradient (2 passes per step). ASAM scales the nudge per weight.
- **What changed:** the exact setting of each arm is in the config column of the table below (control -> arm).
- **Why we tried it:** flatter minima often generalise better, which matters for the dev vs Train gap.
- **How we tested it:** each arm in the table was trained with the number of seeds shown and compared, seed by seed, with the control named in its row; Δ is the mean of those paired differences.
- **Result:** SAM -0.072; ASAM +0.092 (10 epochs) and +0.066 (30 epochs).
<!-- arms: v2s_w5s_sam v2s_w5s_asam v2s_w5f_asam -->
| arm | what changed vs its control (config) | control | encoder | epochs/stop | seeds | score mean (sd) | Δ vs control | verdict | ran by |
|---|---|---|---|---|---:|---|---:|---|---|
| `v2s_w5s_sam` | sam.adaptive: None→False; sam.rho: None→0.05 | `v2s_w5e_ref` | DINOv2 | 10/- | 3 | 50.646 (0.099) | -0.072 | not adopted | Philipp |
| `v2s_w5s_asam` | sam.adaptive: None→True; sam.rho: None→0.5 | `v2s_w5e_ref` | DINOv2 | 10/- | 3 | 50.809 (0.232) | +0.092 | not adopted | Philipp |
| `v2s_w5f_asam` | sam.adaptive: None→True; sam.rho: None→0.5 | `v2s_w4_rgb_enrich_color` | DINOv2 | 30/- | 3 | 51.742 (0.206) | +0.066 | not adopted | Philipp |
<!-- /arms -->
- **Conclusion:** inside noise at twice the cost. Not adopted.
- **What to try next:** nothing.

#### G9. Self-distillation across steps

- **What it is:** steps 1 and 2 are trained to match the (frozen) prediction of the last step of the same unroll.
- **What changed:** the exact setting of each arm is in the config column of the table below (control -> arm).
- **Why we tried it:** early steps (K1, K2 count 40% of the score) learn from the better late answer.
- **How we tested it:** each arm in the table was trained with the number of seeds shown and compared, seed by seed, with the control named in its row; Δ is the mean of those paired differences.
- **Result:** +0.090 (10 epochs).
<!-- arms: v2s_w5s_distill -->
| arm | what changed vs its control (config) | control | encoder | epochs/stop | seeds | score mean (sd) | Δ vs control | verdict | ran by |
|---|---|---|---|---|---:|---|---:|---|---|
| `v2s_w5s_distill` | self_distill.lam: None→0.5; self_distill.steps: None→[1, 2]; self_distill.tau: None→1.0 | `v2s_w5e_ref` | DINOv2 | 10/- | 3 | 50.808 (0.228) | +0.090 | not adopted | Philipp |
<!-- /arms -->
- **Conclusion:** inside noise. Not adopted.
- **What to try next:** nothing.

#### G10. Loss bookkeeping variants

- **What it is:** small changes to how the existing losses are computed: clDice per image instead of pooled over the
  batch; Lovász only on the last step; a lower Lovász weight (0.3); clDice only from step 2 on.
- **What changed:** the exact setting of each arm is in the config column of the table below (control -> arm).
- **Why we tried it:** pooled clDice lets road-free images lose their gradient; Lovász on early steps might fight the
  later steps.
- **How we tested it:** each arm in the table was trained with the number of seeds shown and compared, seed by seed, with the control named in its row; Δ is the mean of those paired differences.
- **Result:** per-image clDice +0.014 (10 epochs) / -0.304 (30 epochs); Lovász last -0.212 / -0.317; both -0.248;
  Lovász 0.3 -0.183; clDice from step 2 -0.042.
<!-- arms: v2s_w5f_cldice_img v2s_w5e_cldice_img v2s_w5f_cldice_lovasz v2s_w5f_lovasz_last v2s_w5l_lovasz_last v2s_w5l_lovasz03 v2s_w5s_cldice2 -->
| arm | what changed vs its control (config) | control | encoder | epochs/stop | seeds | score mean (sd) | Δ vs control | verdict | ran by |
|---|---|---|---|---|---:|---|---:|---|---|
| `v2s_w5f_cldice_img` | cldice_per_image: None→True | `v2s_w4_rgb_enrich_color` | DINOv2 | 30/- | 3 | 51.372 (0.063) | -0.304 | not adopted | Philipp |
| `v2s_w5e_cldice_img` | cldice_per_image: None→True | `v2s_w5e_ref` | DINOv2 | 10/- | 3 | 50.732 (0.126) | +0.014 | not adopted | Philipp |
| `v2s_w5f_cldice_lovasz` | cldice_per_image: None→True; lovasz_last: None→True | `v2s_w4_rgb_enrich_color` | DINOv2 | 30/- | 3 | 51.428 (0.091) | -0.248 | not adopted | Philipp |
| `v2s_w5f_lovasz_last` | lovasz_last: None→True | `v2s_w4_rgb_enrich_color` | DINOv2 | 30/- | 3 | 51.359 (0.224) | -0.317 | not adopted | Philipp |
| `v2s_w5l_lovasz_last` | lovasz_last: None→True | `v2s_w5e_ref` | DINOv2 | 10/- | 3 | 50.506 (0.097) | -0.212 | not adopted | Philipp |
| `v2s_w5l_lovasz03` | loss_weights: [1.0, 1.0, 0.5]→[1.0, 0.3, 0.5] | `v2s_w5e_ref` | DINOv2 | 10/- | 3 | 50.534 (0.049) | -0.183 | not adopted | Philipp |
| `v2s_w5s_cldice2` | cldice_from_step: None→2 | `v2s_w5s_ref` | DINOv2 | 10/- | 3 | 50.640 (0.129) | -0.042 | not adopted | Rocio |
<!-- /arms -->
- **Conclusion:** the original bookkeeping was best. Not adopted.
- **What to try next:** nothing.

#### G11. Road-free tiles and false positives

- **What it is:** five ways to teach the model about tiles without road: sample them more often (40% of batches); 2 x 2
  mosaics of road-free crops; penalise the strongest false-road logits on road-free tiles (`neg_topk`, weight 1.0 or
  0.3); and that penalty combined with first-guess wipes.
- **What changed:** the exact setting of each arm is in the config column of the table below (control -> arm).
- **Why we tried it:** on road-free tiles with an empty first guess the loop adds false road (J8); 25% of dev tiles
  have no road and A there is all-or-nothing.
- **How we tested it:** each arm in the table was trained with the number of seeds shown and compared, seed by seed, with the control named in its row; Δ is the mean of those paired differences.
- **Result:** more empty tiles -0.154; mosaics -0.505; neg_topk -0.100 / +0.010 / -0.026 (30 epochs); with wipes -0.586.
<!-- arms: v2s_w5b_empty40 v2s_w5b_mosaic v2s_w5e_negtopk v2s_w5e_negtopk03 v2s_w5f_negtopk03 v2s_w5e_wipe30_negtopk -->
| arm | what changed vs its control (config) | control | encoder | epochs/stop | seeds | score mean (sd) | Δ vs control | verdict | ran by |
|---|---|---|---|---|---:|---|---:|---|---|
| `v2s_w5b_empty40` | empty_sampler.share: None→0.4 | `v2s_w5e_ref` | DINOv2 | 10/- | 3 | 50.563 (0.317) | -0.154 | not adopted | Philipp |
| `v2s_w5b_mosaic` | blank.cell: None→512; blank.mode: None→mosaic; blank.p: None→0.3; blank.types: None→[0.6, 0.2,… | `v2s_w5e_ref` | DINOv2 | 10/- | 3 | 50.213 (0.170) | -0.505 | not adopted | Philipp |
| `v2s_w5e_negtopk` | neg_topk.frac: None→0.001; neg_topk.lam: None→1.0 | `v2s_w5e_ref` | DINOv2 | 10/- | 3 | 50.618 (0.032) | -0.100 | not adopted | Philipp |
| `v2s_w5e_negtopk03` | neg_topk.frac: None→0.001; neg_topk.lam: None→0.3 | `v2s_w5e_ref` | DINOv2 | 10/- | 3 | 50.727 (0.158) | +0.010 | not adopted | Philipp |
| `v2s_w5f_negtopk03` | neg_topk.frac: None→0.001; neg_topk.lam: None→0.3 | `v2s_w4_rgb_enrich_color` | DINOv2 | 30/- | 3 | 51.650 (0.172) | -0.026 | not adopted | Philipp |
| `v2s_w5e_wipe30_negtopk` | neg_topk.frac: None→0.001; neg_topk.lam: None→1.0; y0_noise.p_wipe_road: None→0.3 | `v2s_w5e_ref` | DINOv2 | 10/- | 3 | 50.132 (0.239) | -0.586 | not adopted | Philipp |
<!-- /arms -->
- **Conclusion:** none reduced the problem without costing score. Not adopted.
- **What to try next:** first check whether those "false" pixels are label omissions (J8, cause not determined).

### Chapter H. Tuning the DINOv3-L recipe (waves 6-7, 21-26 Nov)

#### H1. Interior "hole" loss

- **Who:** Philipp (DINOv2 arms), Rocio (DINOv3-L, D053, D054).
- **What it is:** an extra "this should be road" push on pixels whose whole 5 x 5 neighbourhood is road (3.7).
- **What changed:** `interior_w` lam 2 (or 0.5), r 2.
- **Why we tried it:** to fill the pinhole lattice (3.6) inside roads.
- **How we tested it:** on prog16 DINOv2 (2 seeds); on DINOv3-L together with lr 5e-4 (D053) and alone (D054).
- **Result:** DINOv2: lam 2 +0.457, lam 0.5 -0.144 (2 seeds). DINOv3-L: with lr 5e-4 **+0.231 (3/3, adopted)**; hole loss
  alone -0.097 vs prog16 (D054; the table instead compares that arm with D053, so its -0.328 is the cost of dropping lr
  5e-4). The holes at K32 were not reduced (KL-146).
<!-- arms: v2s_w6_hole2 v2s_w6_hole05 v2s_w6_hole2_v3l v2s_w6_lr5e4_hole2_v3l -->
| arm | what changed vs its control (config) | control | encoder | epochs/stop | seeds | score mean (sd) | Δ vs control | verdict | ran by |
|---|---|---|---|---|---:|---|---:|---|---|
| `v2s_w6_hole2` | interior_w.lam: None→2.0; interior_w.r: None→2 | `v2s_w5g_prog16` | DINOv2 | 60/33 | 2 | 52.996 (0.011) | +0.457 (2 seeds) | change adopted | Philipp |
| `v2s_w6_hole05` | interior_w.lam: None→0.5; interior_w.r: None→2 | `v2s_w5g_prog16` | DINOv2 | 60/33 | 2 | 52.394 (0.056) | -0.144 (2 seeds) | not adopted | Philipp |
| `v2s_w6_hole2_v3l` | lr: 0.0005→0.0003 | `v2s_w6_lr5e4_hole2_v3l` | DINOv3-L | 60/33 | 3 | 53.842 (0.103) | -0.328 | not adopted | Rocio |
| `v2s_w6_lr5e4_hole2_v3l` | interior_w.lam: None→2.0; interior_w.r: None→2; lr: 0.0003→0.0005 | `v2s_w5g_prog16_v3l` | DINOv3-L | 60/33 | 3 | 54.170 (0.144) | +0.231 | adopted | Rocio |
<!-- /arms -->
- **Conclusion:** adopted as part of the D053 combination, but it does not do what it was designed for (holes stay),
  and alone on DINOv3-L it is a wash. Do not credit it with removing holes.
- **What to try next:** find the cause of the lattice first (Part 7, item 2).

#### H2. Learning rate

- **Who:** Philipp (DINOv2), Rocio (DINOv3-L, D059).
- **What it is:** AdamW learning rate 5e-4 or 2e-4 instead of 3e-4.
- **What changed:** the exact setting of each arm is in the config column of the table below (control -> arm).
- **Why we tried it:** the default was never tuned.
- **How we tested it:** each arm in the table was trained with the number of seeds shown and compared, seed by seed, with the control named in its row; Δ is the mean of those paired differences.
- **Result:** 5e-4 on DINOv2 +0.153 (2 seeds); 5e-4 on DINOv3-L +0.071; 2e-4 -0.315 (2 seeds).
<!-- arms: v2s_w6_lr5e4 v2s_w6_lr5e4_v3l v2s_w6_lr2e4 -->
| arm | what changed vs its control (config) | control | encoder | epochs/stop | seeds | score mean (sd) | Δ vs control | verdict | ran by |
|---|---|---|---|---|---:|---|---:|---|---|
| `v2s_w6_lr5e4` | lr: 0.0003→0.0005 | `v2s_w5g_prog16` | DINOv2 | 60/33 | 2 | 52.691 (0.158) | +0.153 (2 seeds) | change adopted | Philipp |
| `v2s_w6_lr5e4_v3l` | lr: 0.0003→0.0005 | `v2s_w5g_prog16_v3l` | DINOv3-L | 60/33 | 3 | 54.010 (0.129) | +0.071 | change adopted | Rocio |
| `v2s_w6_lr2e4` | lr: 0.0003→0.0002 | `v2s_w5g_prog16` | DINOv2 | 60/33 | 2 | 52.223 (0.151) | -0.315 (2 seeds) | not adopted | Philipp |
<!-- /arms -->
- **Conclusion:** 5e-4 adopted together with the hole loss (D053); alone each is small, together +0.231. Whether they
  interact is not resolved at 3 seeds (D059).
- **What to try next:** nothing.

#### H3. Optimisation basics (cooldown, EMA, weight decay, gradient clipping)

- **What it is:** cool the learning rate to zero over the last 5 epochs; a slower EMA (0.9995); 4x or 10x weight decay
  (biases and norms excluded); gradient clipping at 3 or 10 instead of 1.
- **What changed:** the exact setting of each arm is in the config column of the table below (control -> arm).
- **Why we tried it:** standard knobs, never tuned; cooldown tests whether stopping mid-schedule (E1) loses anything.
- **How we tested it:** each arm in the table was trained with the number of seeds shown and compared, seed by seed, with the control named in its row; Δ is the mean of those paired differences.
- **Result (2 seeds each, prog16 DINOv2):** cooldown -0.297; EMA 0.9995 +0.044; weight decay x4 -0.055, x10 -0.172;
  clipping 3 -0.490, 10 -0.403.
<!-- arms: v2s_w6_cool5 v2s_w6_ema9995 v2s_w6_wd02x v2s_w6_wd05x v2s_w7_clip3 v2s_w7_clip10 -->
| arm | what changed vs its control (config) | control | encoder | epochs/stop | seeds | score mean (sd) | Δ vs control | verdict | ran by |
|---|---|---|---|---|---:|---|---:|---|---|
| `v2s_w6_cool5` | cooldown_epochs: None→5 | `v2s_w5g_prog16` | DINOv2 | 60/33 | 2 | 52.241 (0.458) | -0.297 (2 seeds) | not adopted | Philipp |
| `v2s_w6_ema9995` | ema_decay: 0.999→0.9995 | `v2s_w5g_prog16` | DINOv2 | 60/33 | 2 | 52.582 (0.276) | +0.044 (2 seeds) | not adopted | Philipp |
| `v2s_w6_wd02x` | wd_exclude: None→True; weight_decay: 0.05→0.2 | `v2s_w5g_prog16` | DINOv2 | 60/33 | 2 | 52.484 (0.031) | -0.055 (2 seeds) | not adopted | Philipp |
| `v2s_w6_wd05x` | wd_exclude: None→True; weight_decay: 0.05→0.5 | `v2s_w5g_prog16` | DINOv2 | 60/33 | 2 | 52.366 (0.004) | -0.172 (2 seeds) | not adopted | Philipp |
| `v2s_w7_clip3` | grad_clip: 1.0→3.0 | `v2s_w5g_prog16` | DINOv2 | 60/33 | 2 | 52.049 (0.135) | -0.490 (2 seeds) | not adopted | Philipp |
| `v2s_w7_clip10` | grad_clip: 1.0→10.0 | `v2s_w5g_prog16` | DINOv2 | 60/33 | 2 | 52.136 (0.145) | -0.403 (2 seeds) | not adopted | Philipp |
<!-- /arms -->
- **Conclusion:** no change beat the defaults. Both looser clipping settings scored lower (-0.40, -0.49), but on 2 seeds
  and below the 0.63 rerun spread: suggestive only.
- **What to try next:** nothing.

### Chapter I. The freeze and the final model (26-29 Nov)

#### I1. Tversky loss

- **What it is:** a loss 1 - TP / (TP + 0.3 FP + 0.7 FN) that punishes missed road more than false road (3.7).
- **What changed:** the exact setting of each arm is in the config column of the table below (control -> arm).
- **Why we tried it:** missed roads (low recall, especially rural) are our largest error.
- **How we tested it:** on DINOv2 prog16, then on the D053 DINOv3-L recipe (3 seeds), then on the 5 CV folds.
- **Result:** DINOv2 +0.529; **DINOv3-L +0.130 (SE 0.030, 3/3, adopted)**; CV: A4 +0.0028 (SE 0.0014) at epoch 33,
  score +0.164 (SE 0.209) at epoch 60 (D061).
<!-- arms: v2s_w9_tversky v2s_w9_tversky_lr5e4_hole2_v3l -->
| arm | what changed vs its control (config) | control | encoder | epochs/stop | seeds | score mean (sd) | Δ vs control | verdict | ran by |
|---|---|---|---|---|---:|---|---:|---|---|
| `v2s_w9_tversky` | tversky.alpha: None→0.3; tversky.beta: None→0.7; tversky.w: None→1.0 | `v2s_w5g_prog16` | DINOv2 | 60/33 | 3 | 53.123 (0.142) | +0.529 | change adopted | Philipp |
| `v2s_w9_tversky_lr5e4_hole2_v3l` | tversky.alpha: None→0.3; tversky.beta: None→0.7; tversky.w: None→1.0 | `v2s_w6_lr5e4_hole2_v3l` | DINOv3-L | 60/33 | 3 | 54.301 (0.171) | +0.130 | adopted | Philipp |
<!-- /arms -->
- **Conclusion:** adopted as the last step of the recipe; a small and weak gain: about 2 SE on CV A4, under 1 SE on the
  CV score.
- **What to try next:** tune alpha and beta, or weight it by road width.

#### I2. 5-fold cross-validation of the frozen recipe

- **What it is:** the held-out estimate (Part 2): 5 rounds, each trained on four neighbourhood folds and scored on the
  fifth with the staff evaluator.
- **What changed:** the data split: each round trains on 4 folds and is scored on the fifth.
- **Why we tried it:** an honest held-out estimate after dev was reused for every choice (Part 2).
- **How we tested it:** 5 rounds of the frozen recipe, seed 11, staff evaluator on the held-out fold, epoch-60 checkpoint; A4 logged after every epoch.
- **Result:** score per fold 59.3 / 57.0 / 57.5 / 57.9 / 57.9, **mean 57.926 (sd 0.866)** at epoch 60; A4 0.582. Against
  the DINOv2 wave-4 recipe of D040 (RGB readout, colour enrichment, stop 45) on the same folds: +1.625 score (SE 0.379), A4 +0.0164, 5/5 folds.
- **Conclusion:** the recipe scores about 58 on held-out folds. It is a post-selection estimate: the loss and stop
  epoch were chosen on these folds, and the folds contain the dev tiles used for every other choice (KL-147). CV scores
  are 3-4 points above dev scores of the same recipe; the reason is not measured, so do not compare them.
- **What to try next:** a truly untouched test number exists only on the staff leaderboard.

#### I3. Stop epoch of the final model

- **What it is:** where to stop the 60-epoch schedule for the final model (D062).
- **What changed:** the stop epoch of the 60-epoch schedule.
- **Why we tried it:** stopping too late or too early costs accuracy; the choice had to be made on held-out folds.
- **How we tested it:** per-epoch A4 on the CV folds: best mean at epoch 36 (0.5890), plateau 21-53; the paired
  one-standard-error rule picks 21 by a hair (gap 0.0048 vs SE 0.0050). Epoch 33 has gap 0.0008.
- **Result:** the owner chose 33 (the stop of every dev result). Epoch 33 vs 60 on CV: +0.0058 A4 (SE 0.0071, 2/5 folds
  negative).
- **Conclusion:** 33 and 60 do not differ measurably; 33 is an owner override of the pre-registered rule, to be stated.
- **Update 10 Dec (KL-160):** the owner reversed the override: the final model stops at **epoch 21**. Epoch 21 vs 33
  on CV: -0.0040 A4 (SE 0.0038, 3/5 folds lower), so A4 still slightly favours 33; the held-out fold loss is lowest
  near epochs 15-20 and rises after about 25 (mean 1.438 at 21, 1.676 at 33, 2.903 at 60), and the epoch-33 model
  scored below the midway model on the class leaderboard (Part 8). Not a measured gain; a judgement call.
- **What to try next:** compare the leaderboard scores of the 6th (epoch 21) and 2nd (epoch 33) submissions.

#### I4. The final model

- **What it is:** the frozen recipe trained on all 4191 tiles, seed 11, with the all-data H0. Final model since
  10 Dec: stopped at **epoch 21** (`cv5_w12_final_tversky_e60s21_hedge_s11`, 4.1 GPU-h, 6th submission, KL-160).
  Handed in first (29 Nov, 2nd submission) stopped at epoch 33 (`cv5_w10_final_tversky_e60s33_final`, job 8993428,
  6.9 h; D063). The two configs differ only in the stop epoch.
- **What changed:** training data: all labelled tiles; first guess: the all-data head.
- **Why we tried it:** the hand-in model.
- **How we tested it:** no score possible (no held-out data); the package was checked to reproduce the evaluator pixel for pixel (3.9).
- **Result:** no out-of-sample score of its own (dev is in its training set; its dev score is in-sample and must not be
  quoted). Its estimate is the CV score of its recipe (I2). The package reproduces the evaluator exactly (3.9).
- **Conclusion:** epoch-33 version handed in 29 Nov (leaderboard 43.57, below the midway model's 45.32; Part 8);
  epoch-21 version uploaded 10 Dec as the final model (package `analysis_2026-12-06_rrquiroz_hedge_candidate`,
  PACKAGE_OK job 9121208; in-sample dev 66.941, not a result).
- **What to try next:** the 6th submission's leaderboard score.

---

## Part 6. Does the loop really work? The controls on the final recipe

**Background.** By 26 Nov the recipe was frozen. The October controls (chapter A) had shown that looping did not beat
one step. These tests repeat the key controls on the frozen recipe (`v2s_w9_tversky_lr5e4_hole2_v3l`, DINOv3-L, 3
seeds). They use the Train-only first-guess head (A0 = 0.4883), because the final model's all-data head has seen dev.
All numbers: `docs/REPORT_FACTS.md` 0.4 (re-derived 29 Nov); copies of the reports in `docs/results/final_recipe_w9/`.

Two caveats apply to every card here: each control is one training run per seed, compared with the winner selected
on the same dev tiles among about 200 arms (winner's curse, KL-159); and the controls J2-J5 were chosen after the freeze, not
pre-registered (D065); J1's prediction was registered first (D060).

#### J1. Matched one-step control

- **Who:** Rocio (D060; prediction registered first), at Philipp's request.
- **What it is:** the frozen recipe trained to do its whole job in one step (K = 1), keeping Tversky, the hole loss and
  the learning rate. The progress loss is off, because it would train deeper loops.
- **What changed:** the exact setting of each arm is in the config column of the table below (control -> arm).
- **Why we tried it:** the report's central claim is that looping adds value. In October it did not (A2). This is the
  same test on the shipped recipe.
- **How we tested it:** final recipe at K4 vs control at its own K1, per seed. The control's staff score is not
  meaningful: it collapses past K1 (A4 0.42 / 0.27 / 0.39, below y0's 0.488).
- **Result:** final A4 - control A1 = +0.0163 / +0.0167 / +0.0182, mean **+0.0171 (SE 0.0006), 3/3**. The control's A1
  (0.5313) is about the final recipe's A1 (0.5299): one trained step is as good as the loop's first step, and the loop's
  later steps add the rest.
<!-- arms: v2s_w9_tversky_lr5e4_hole2_k1_v3l -->
| arm | what changed vs its control (config) | control | encoder | epochs/stop | seeds | score mean (sd) | Δ vs control | verdict | ran by |
|---|---|---|---|---|---:|---|---:|---|---|
| `v2s_w9_tversky_lr5e4_hole2_k1_v3l` | p_k6: 0.1→0.0; progress.alpha: 0.5→None; progress.m: 16→None; progress.window: 4→None; step_we… | `v2s_w9_tversky_lr5e4_hole2_v3l` | DINOv3-L | 60/33 | 3 | 41.225 (5.369) | -13.076 | not adopted | Rocio |
<!-- /arms -->
- **Conclusion:** looping now beats a matched single step: strong. Two caveats: the control cannot move a logit more
  than 4 (the loop can move 16 by K4), so part of the gain may be reach (Control B on this recipe was not run, D060);
  and the progress loss differs between the two.
- **What to try next:** Control B on the final recipe (one step, cap 16): the most useful missing control.

#### J2. Retrained no-feedback control

- **Who:** Philipp (D065, PR #58).
- **What it is:** the frozen recipe trained and evaluated with y0 fed to every step instead of the latest mask; same
  4 core calls, memory carried, progress loss on. The only config difference is `feedback: initial`.
- **What changed:** the exact setting of each arm is in the config column of the table below (control -> arm).
- **Why we tried it:** to measure what feeding back the mask is worth, with a model that learned to live without it (the
  staff intervention J4 removes feedback from a model trained with it, which is unfair to it).
- **How we tested it:** A per K and stress A4, 3 seeds; metric components; skeleton statistics.
- **Result:** A4 vs final recipe **-0.0119 / -0.0124 / -0.0131 (mean -0.0125, 3/3)**; stress A4 -0.0118 to -0.0146. Its curve is
  flat after K1 (K1 -> K4 +0.0025 to +0.0048 vs the final recipe's +0.0176 to +0.0199), although its A1 is slightly
  higher (+0.0005 to +0.0032). By component, 92% of the gap is clDice; the predicted skeleton is 2.1 times the true
  skeleton length with feedback and 1.2 times without. It has no staff score (an ablation flag is set), so the table
  lists it as pending.
<!-- arms: v2s_w11_nofb_tversky_lr5e4_hole2_v3l -->
| arm | what changed vs its control (config) | control | encoder | epochs/stop | seeds | score mean (sd) | Δ vs control | verdict | ran by |
|---|---|---|---|---|---:|---|---:|---|---|
| `v2s_w11_nofb_tversky_lr5e4_hole2_v3l` | feedback: None→initial | `v2s_w9_tversky_lr5e4_hole2_v3l` | DINOv3-L | 60/33 | 0 | pending | no staff score | pending | Philipp |
<!-- /arms -->
- **Conclusion:** feedback matters: without it, steps 2-4 add almost nothing. But the gain is mostly clDice, and the
  doubled skeleton points to the pinhole lattice, which J5 checks.
- **What to try next:** the same comparison on the CV folds (no control was run on CV).

#### J3. Untied control (four separate cores)

- **Who:** Philipp (D065, PR #58).
- **What it is:** 4 different cores, one per step (core parameters 6.01 M vs 1.50 M, same compute per step).
- **What changed:** the exact setting of each arm is in the config column of the table below (control -> arm).
- **Why we tried it:** is weight sharing itself useful, or would an ordinary 4-stage network do as well?
- **How we tested it:** 3 seeds; the comparison is unpaired, because seed numbers do not pair across architectures.
- **Result:** score -0.195 / -0.199 / -0.457 (mean -0.284, Welch SE 0.119); A4 -0.0024 / -0.0024 / -0.0054. But the
  untied model also lacks the progress loss (it cannot run 16 steps) and the 6-step batches; the progress loss alone is
  worth +0.660 score on the tied model (G2), more than the whole gap.
<!-- arms: v2s_w11_untied_tversky_lr5e4_hole2_v3l -->
| arm | what changed vs its control (config) | control | encoder | epochs/stop | seeds | score mean (sd) | Δ vs control | verdict | ran by |
|---|---|---|---|---|---:|---|---:|---|---|
| `v2s_w11_untied_tversky_lr5e4_hole2_v3l` | p_k6: 0.1→0; progress.alpha: 0.5→None; progress.m: 16→None; progress.window: 4→None; variant: … | `v2s_w9_tversky_lr5e4_hole2_v3l` | DINOv3-L | 60/33 | 3 | 54.017 (0.115) | -0.284 | not adopted | Philipp |
<!-- /arms -->
- **Conclusion:** the direction of the weight-sharing effect is **not determined** (KL-158). Do not claim "sharing
  helps".
- **What to try next:** an untied model trained with a matched depth signal (for example the tied model's prog16
  fine-tuned into untied copies), or a tied model without prog16 as the comparison.

#### J4. Staff interventions on the final recipe

- **What it is:** the two staff tests on the trained model (Part 1).
- **What changed:** nothing in training; the staff test-time interventions.
- **Why we tried it:** staff diagnostics, and to compare with the retrained control J2.
- **How we tested it:** staff runner `--ablation`, 3 seeds, K2, K4, K8.
- **Result:** *no-mask-feedback* A4 -0.0212 / -0.0189 / -0.0226 (mean -0.0209); K2 -0.014, K8 -0.023. *reset-state* A4
  +0.0012 / -0.0020 / -0.0031 (mean -0.0013, sign mixed); at K8 -0.0036 / -0.0063 / -0.0078 (3/3 below).
- **Conclusion:** the no-feedback drop (-0.021) is larger than the retrained value of feedback (-0.0125, J2): about 40%
  of it is the shock of seeing inputs it never trained on. Quote J2 as the value of feedback. The memory matters little
  at K4 and somewhat at K8.
- **What to try next:** nothing.

#### J5. The pinhole test: is the feedback gain real or a metric artefact?

- **Who:** Philipp (job 9022346, `scripts/pinholes.py`).
- **What it is:** fill every enclosed hole of at most 16 px in the K4 masks, then re-score with the staff metrics, for
  the final recipe, the no-feedback control and the untied control.
- **What changed:** the K4 masks are post-processed (holes of at most 16 px filled) before scoring; models unchanged.
- **Why we tried it:** J2 showed the feedback gain is mostly clDice and the skeleton is twice too long; the lattice
  (3.6) could explain both.
- **How we tested it:** `scripts/pinholes.py` on 9 runs (final recipe, no-feedback, untied; 3 seeds each) with the staff metric code; the raw counts were checked equal to each run's report.
- **Result:** feedback-trained models leave about 49,000 holes of at most 16 px on the 1112 dev tiles (no-feedback model:
  about 10,000); 96-97% of the final recipe's hole pixels sit at 4 of the 256 positions in a block. Filling them lowers
  every model's A (the metric rewards the holes, KL-152) and brings the skeleton ratio from 2.1 down to 0.90-0.95. The
  feedback gap shrinks from 0.0119 / 0.0124 / 0.0131 to **0.0070 / 0.0071 / 0.0089 (mean 0.0077, 3/3)**, now spread
  evenly over IoU, clDice and boundary IoU.
- **Conclusion:** about 39% of the raw feedback gain is the metric rewarding the lattice; the remaining 0.0077 is a real
  gain in all three terms (strong). Quote feedback as worth about 0.008-0.013 A, of which about 0.005 is the artefact.
- **What to try next:** find the cause of the lattice (Part 7, item 2), remove it, then measure feedback again.

#### J6. Where the gain arrives, and long loops

- **What it is:** A at each K for the final recipe, and a long sweep to K16.
- **What changed:** nothing; an analysis.
- **Why we tried it:** where does the gain arrive, and does the loop stay stable for many steps?
- **How we tested it:** the eval reports at K0-K8 (3 seeds); D057 sweep K0-K16 on the D053 recipe.
- **Result:** A0 (y0) 0.4883 -> A1 0.5299 -> A4 0.5483 (means): 69% of the gain over y0 arrives at step 1 (per seed
  0.697 / 0.705 / 0.679); K4 - K1 = +0.0184. K8 - K4 = +0.0005 / +0.0015 / +0.0013 (3/3 not negative). Long sweep to K16
  (D053 recipe, D057, Rocio): peak at K4, K5 or K7; A16 - peak = -0.0038 / -0.0088 / -0.0069; no collapse.
- **Conclusion:** most of the work happens at step 1, but steps 2-4 add a solid +0.018 and later steps no longer damage
  the answer (compare October, A1).
- **What to try next:** nothing.

#### J7. Stress regions: does the loop repair damage locally?

- **Who:** Philipp (E2 instrument, re-run on the final recipe).
- **What it is:** the E2 instrument (card A8) on the final recipe.
- **What changed:** nothing; an analysis.
- **Why we tried it:** does the loop repair damaged regions locally?
- **How we tested it:** IoU inside and outside each stress box at K0, K1, K2, K4; difference-in-differences against the clean image; paired tile bootstrap, 95% CI per seed.
- **Result:**
  - *Occlusion* (56 tiles with road under the box): box IoU K0 0.131 -> K1 0.25 -> K2 0.35 -> K4 0.52-0.53; the same boxes
    on the clean image go 0.713 -> 0.77-0.78. Referenced to the clean image, K4 - K0 = +0.350 / +0.325 / +0.328 (95% CI
    excludes 0 on 3/3); K4 - K1 = +0.27 to +0.29, so most of the fill happens after step 1. Still rising at K4.
  - *Shadow* (141 tiles): shadows cost y0 only 0.019 box IoU, too little to test locality (+0.008 to +0.016, CI excludes
    0 on 2/3).
  - *False positives* in road-free boxes: +0.0014 to +0.0023 FP rate from K0 to K4.
- **Conclusion:** strong: the loop fills occluded roads, step by step, much more than one step does. This is the
  clearest picture of "iterative refinement" in the project. The shadow case is undecided (no room to repair).
- **What to try next:** measure beyond K4; a qualitative panel of occlusion tiles at K0/K1/K2/K4 for the report.

#### J8. Who gains and who does not (strata)

- **What it is:** dev tiles split by domain, by whether the first guess is empty, and by whether the truth has road.
- **What changed:** nothing; an analysis.
- **Why we tried it:** to see which tiles gain and which do not.
- **How we tested it:** `scripts/strata.py`, A pooled per stratum, 3 seeds.
- **Result:** H0 is empty on 438 dev tiles. 207 of them have road: 196 rural (A 0 -> 0.05-0.08 at K4; skeleton recall
  0.06-0.10) and 11 urban (A 0 -> 0.19-0.21). These missed rural tiles hold 13.8% of all dev road centreline. The other 231
  have no road at all: there A is 1 only if not one pixel of false road is predicted, and the loop adds false road on
  them (A 1.0 -> 0.0); the cause (missing labels, loop drift, or both) is not determined. Tiles where H0 found road gain
  most: urban 0.548 -> about 0.60, rural 0.489 -> about 0.57.
- **Conclusion:** the loop improves what H0 found; it cannot find what H0 missed (consistent with F8), and it draws some
  false road on empty tiles.
- **What to try next:** check labels on the empty tiles with false road; hard-example replay of missed rural tiles.

#### J9. Cost of looping

- **What it is:** inference time per tile by K.
- **What changed:** nothing; an analysis.
- **Why we tried it:** the cost of each extra step.
- **How we tested it:** median per-tile time of the staff runner, mean of 3 seeds.
- **Result:** median time per tile with the staff runner: K0 0.039 s, K1 0.044 s, K2 0.050 s, K4 0.062 s, K8 0.084 s (mean
  of 3 seeds; GPU type not recorded in the file). Stress A is about 0.003 below clean A at K1-K4.
- **Conclusion:** each step costs about 6 ms per tile; four steps add about 60% to the time of y0 alone.
- **What to try next:** nothing.

---

## Part 7. Honest limits, open questions and what to try next

### 7.1 Limits to state with the numbers

| limit | what it means for a claim | register |
|---|---|---|
| Dev was reused for about 200 choices | dev gains are optimistic (winner's curse); small ones may vanish | KL-147, KL-159 |
| The final model has no held-out score | quote the recipe's CV estimate (57.9), labelled post-selection | KL-124 |
| CV chose the loss and stop epoch and contains dev | CV is a post-selection estimate too | 0.2 of `REPORT_FACTS.md` |
| GPU training is not reproducible | a single-seed difference below about 0.6 score cannot be attributed | KL-150 (Tony) |
| The metric rewards the pinhole lattice | clDice gains and the feedback gain are partly artefact (about 39% of feedback's) | KL-094, KL-152 |
| Missed rural roads stay missed | 196 dev tiles, 13.8% of dev road centreline, skeleton recall 0.06-0.10 | KL-018, J8 |
| False road on road-free tiles | cause (missing labels or loop drift) not determined | J8 |
| Control B not run on the final recipe | part of the looping gain may be reach | D060, J1 |
| Untied control not matched | weight-sharing direction not determined | KL-158, J3 |
| Final stop epoch 21 chosen against a slight CV preference for 33 | state it; 21 vs 33 does not differ measurably (-0.0040 A4, SE 0.0038) | D062, KL-160 |
| Holdout tiles neighbour dev tiles | not an independent-site test | KL-004 |
| Hand-in needs network or the encoder file | grading without network needs `--encoder-weights` | KL-157 |

### 7.2 What to try next (ranked by what it would teach us)

1. **Control B on the final recipe** (one step with cap 16): tells whether the +0.017 looping gain is iteration or
   reach. One recipe, 3 seeds, about 22 GPU-hours.
2. **Find the cause of the pinhole lattice.** It appears with mask feedback and grows with K, and its spot differs by
   seed (3.6), so the readout alone is not a proven cause. Test, for example, a readout that sees neighbouring tokens
   and a variant that feeds back a smoothed mask; judge on raw and hole-filled scores, then measure feedback again.
3. **Missed rural roads:** an H0 with higher recall (Tversky or recall-weighted loss in H0), hard-example replay of
   missed tiles, or a way for the refiner to seed road where y0 is empty (F8 shows it cannot today).
4. **False road on empty tiles:** first a label check of those tiles (are roads missing from the labels?), then a
   targeted loss if the false road is real.
5. **Untied control with a matched depth signal**, to settle the weight-sharing question.
6. **More seeds or deterministic training** for any claim below about 0.3-0.6 score.
7. **Encoder:** light fine-tuning (LoRA), intermediate-layer features, or the raw 128 x 128 grid at 2048 px.
8. **Stress robustness:** TrivialAugment-style views or an AugMix consistency loss; measure occlusion repair beyond K4.

---

## Part 8. After the leaderboard: the all-data decision revisited

The class leaderboard (posted 5-6 Dec) scored our shipped final (`cv5_w10_final_tversky_e60s33_final`,
the **2nd** of five real submission events) at 43.57, *below* our own midway submission (**1st**, 45.32)
- on every ordinary-condition metric component, not just the pooled score. This section covers what was
checked afterward. It is written after the freeze (Part 7 above still describes the shipped model as the
final recipe); nothing here changes what was submitted without a separate team decision.

Fixed submission numbering (D067, `docs/HANDIN_CANDIDATES_COMPARISON.md` "Submission history"): 1st
midway, 2nd the current/shipped final, 3rd candidate 1's original package (**already submitted** -
mistakenly built from `v2s_w5g_prog16_v3l_s11`, missing Tversky/hole-loss, not the model K2 below
describes), 4th candidate 1 corrected, 5th candidate 3 (submitted before 10 Dec), 6th the all-data model
stopped at epoch 21 (candidate 2 revived, submitted 10 Dec, **the team's final model**; card K4).

#### K1. The class leaderboard regression: re-verified, not a packaging bug

- **What it is:** a direct rerun of both the midway and final hand-in packages' own `infer.py`, unmodified,
  over the full 1112-tile dev split, to check whether the leaderboard reversal could be a packaging mistake
  (wrong checkpoint, wrong config, a silent encoder substitution) rather than a real finding.
- **What changed:** nothing in either package; this is a verification, not a new arm.
- **Why we tried it:** the leaderboard numbers (final below midway) contradict every internal number we
  have for these two models (dev, CV), so the first question was whether the packages themselves were
  built correctly.
- **How we tested it:** both packages' `infer.py`, offline, K=4, full dev split; quality A computed with
  the staff's own `cli/metrics.py` (`image_counts`/`summarize`), pooled the same way the staff score is
  built (D066).
- **What came out:** on our own dev set, final beats midway on every metric component (pooled A 0.7018 vs
  0.5031) - confirming the packages are not broken or swapped. The leaderboard regression is real and not
  explained by a packaging error, a mask-encoding mismatch (`infer.py` saves masks as `{0,1}`, not
  `{0,255}` - a mix-up that would independently produce a false "both broken" reading, checked and ruled
  out), or lack of network access for the encoder download (confirmed by the owner).
- **What we conclude:** the leading explanation is a genuine generalization gap, not a bug: the final
  recipe was chosen via dev-based screening of about 200 arms (KL-159, "winner's-curse bias of unknown
  size"), then trained on every labelled tile including the former holdout (D030) - leaving no data on our
  side that is simultaneously unseen by training and unseen by recipe selection, so a case where the
  heavily-tuned final recipe generalizes worse than the far-less-tuned midway model would not have been
  caught by anything we could measure ourselves.
- **What to try next:** cards K2 and K3 below.

#### K2. Candidate 1: the frozen recipe without CV

- **What it is:** `v2s_w9_tversky_lr5e4_hole2_v3l`, seeds 11/12/13 - the exact final recipe (same
  architecture, loss, schedule shape, DINOv3-L encoder), but trained the "old" way: on the plain `train`
  split, with the train-only H0 head (`baseline_h0_v1`), not the CV/all-data scheme. All three seeds
  already existed (built for the Tversky/stop-epoch validation work before the freeze, with a full 3-seed
  replication already in place); none were retrained for this check.
- **What changed:** data only (`train` split vs. all labelled tiles) and the H0 head that follows from it.
  Recipe, loss, schedule, encoder: unchanged.
- **Why we tried it:** the shipped final has no genuine held-out number at all. This run gives an honest,
  if data-starved, estimate of the same recipe's generalization.
- **How we tested it:** scored each seed's existing `eval_dev/report.json` (dev genuinely unseen by any of
  these checkpoints); rebuilt and verified seed 11's hand-in package fresh this session (`PACKAGE_OK`, job
  9119258: 0 differing pixels at K 0/1/2/4/8 against both the staff evaluator and a live `run_predict`
  rerun).
- **What came out:** dev 54.113 / 54.342 / 54.447 (seeds 11/12/13), mean 54.30, genuinely held-out - a
  tight 3-seed spread, same standard as the rest of the project. Long-K sweep (K0-16, seed 11 only, job
  9145377, guard-verified): peaks at K7 (A=0.5480), decays gently to K16 (A=0.5439, -0.0041) - no
  collapse.
- **What we conclude:** a clean, if lower, 3-seed-backed number than anything the all-data models can
  honestly claim. Chosen (with K3) as a resubmission candidate.
- **Correction (8 Dec):** the package first built for this check was mistakenly sourced from a
  different, earlier run (`v2s_w5g_prog16_v3l_s11` - DINOv3-L + prog16 only, missing Tversky and
  hole-loss) rather than `v2s_w9_tversky_lr5e4_hole2_v3l_s11` itself - caught by cross-checking
  `package.json`'s `source.run` against the intended model, not assuming the build picked the right
  one. That wrong package is the **3rd submission** and has already been sent out for real, not just a
  local error; the rebuilt, correct package is the **4th submission** (D067,
  `docs/HANDIN_CANDIDATES_COMPARISON.md`).
- **What to try next:** see K3; also worth a TA question on what the leaderboard's "correctness of loop
  (out of 12)" check measures per sub-item, since both our midway and final submissions land on an
  identical 6/12 despite being very different models - more consistent with a shared property of the
  packaging/runtime code (confirmed byte-identical `infer.py` across every package built this session,
  sha256 `792aa3e0...`) than with either model's quality.

#### K3. Candidate 3: the reserved-fold hedge

- **What it is:** `cv5_w13_tversky_hole2_prog16_r0_e21_reserved_s11` - the same recipe again, trained on
  `cv5_v1` CV folds 1-4 only (about 80% of the data); fold 0 (829 tiles, a well-balanced fold, urban share
  0.420) is reserved - never seen by the refiner's gradients, and its first-guess head during training/
  validation (`h0_cv5_v1_x0`) was itself trained excluding fold 0, so there is no leakage through H0
  either. Stop epoch 21 (vs. the shipped final's 33) - a deliberate hedge, not something our own CV curves
  specifically mandate (the worst-held-out-fold A4 metric keeps improving past epoch 33, peaking near 45).
- **What changed:** data (folds 1-4 vs. all data), the H0 head used during training/validation, and the
  stop epoch (21 vs. 33). Production H0 head reverts to `baseline_h0_v1` (the fold-exclusion head is a
  validation-only artefact, not meant for deployment).
- **Why we tried it:** reused the existing `cv5_v1` CV infrastructure (`cv_round: 0` already means "train
  on every fold but 0, validate on fold 0 with the x0-excluding head," verified by reading
  `scripts/train_refiner.py:dev_validator`) rather than building a new split, to get a genuinely
  uncontaminated generalization number without inventing new machinery.
- **How we tested it:** trained to `stop_epoch: 21` at seeds 11 (job 9121057, 4.10 GPU-h), 12 (job
  9157064) and 13 (job 9157065); scored on fold 0's own staff manifest
  (`splits/manifests/cv5_v1_fold0.json`) with the x0-excluding baseline (jobs 9123695, 9161278, 9161279);
  seed 11 packaged and verified `PACKAGE_OK` (job 9127452); long-K sweep K0-16, seed 11 only (job
  9145378, guard-verified); fold 1-4 domain balance checked directly (urban share 0.4417, within 0.4
  points of the full pool's 0.4374 - not a confound).
- **What came out:** fold 0 (genuine held-out), 3 seeds: **SCORE 56.517 / 56.357 / 56.874, mean 56.58**
  (A4 0.5704 / 0.5672 / 0.5736). SD ~0.26 - inside the project's own established 3-seed noise band
  (0.06-0.27, Part 0) - not a single-seed fluke. `eval_dev` (partly in-sample, folds 1-4 include some
  originally-"dev" tiles, seed 11 only): 60.864 - not a clean number, kept only for the
  package-verification step. Long-K (seed 11 only): peaks at K7 (A=0.6381 on `eval_dev`), decays to
  A=0.6304 by K16 (-0.0077) - same non-collapsing shape as every other arm in this project. Figures:
  `docs/figures/candidate3/a_by_k_candidate3.png`, `score_comparison_candidate3.png`.
- **What we conclude:** the 3-seed mean (56.58) sits just under the shipped recipe's own 5-fold CV range
  (59.343 / 57.036 / 57.482 / 57.909 / 57.862, `docs/REPORT_FACTS.md` section 0.2), consistent with less
  data (80%) and fewer epochs (21) than those reference runs - not a surprise, not a collapse. It is the
  only number in the project, for any model, that is both on data the specific scored model never
  trained on and not part of the tiles used to pick the recipe for *this* fold specifically, and it is
  now backed by the same 3-seed standard the rest of the project holds itself to. It does not explain
  the leaderboard regression (K1) - that remains an open hypothesis, not something this candidate's own
  held-out number can confirm or rule out.
- **What to try next:** submitted as the 5th submission; the final model is the 6th (K4).
  Full write-up: `docs/CANDIDATE3_SUMMARY.md`. Comparison of all four models (midway, final, candidates 1
  and 3): `docs/HANDIN_CANDIDATES_COMPARISON.md`.

#### K4. The final model: all data, stopped at epoch 21 (6th submission)

- **What it is:** `cv5_w12_final_tversky_e60s21_hedge_s11` - the 2nd submission's run with one change: stop epoch 21
  instead of 33 (same seed 11, same 60-epoch schedule, all 4191 tiles, all-data H0 `008a02a4...`). Built 6 Dec as
  "candidate 2", first set aside because it has no held-out number of its own, then chosen on 10 Dec as the final
  model (KL-160).
- **What changed:** stop epoch only (33 -> 21).
- **Why we tried it:** the pre-registered one-SE rule gives 21 (I3); the held-out fold loss rises after about epoch
  25; the epoch-33 all-data model scored below the midway model on the leaderboard (K1); and unlike K3 it keeps all
  the data and the all-data first-guess head.
- **How we tested it:** package `analysis_2026-12-06_rrquiroz_hedge_candidate/package.zip`: PACKAGE_OK (job 9121208,
  0 differing pixels at K 0/1/2/4/8 on 10 dev tiles); re-checked 10 Dec: `SHA256SUMS` verify and the packaged
  refiner weights equal the run's EMA weights (81 tensors, max difference 0.0).
- **What came out:** no held-out score (KL-124). Its estimate is the 5-fold CV of the recipe at epoch 21: A4 0.5842
  (vs 0.5882 at 33; paired -0.0040, SE 0.0038). In-sample dev 66.941 (not a result).
- **What we conclude:** the final model; whether epoch 21 generalises better than 33 is not measured.
- **What to try next:** record its leaderboard score and compare it with the 2nd and 5th submissions.

## Part 9. Figure map and glossary

### 9.1 Which figure shows what

Current figures (final recipe, `docs/figures/final/`, made by `scripts/final_recipe_figures.py`; method diagram by
`scripts/method_diagram.py --model final`):

| figure | shows | cards |
|---|---|---|
| `method_diagram_final.png` | the final architecture with its parameter counts | Part 3 |
| `final/a_by_k.png` | A by K for the frozen recipe and its controls (with a zoom panel) | J1, J2, J6 |
| `final/feedback_components.png` | the feedback gap by metric term, skeleton ratio, and the gap after hole filling | J2, J5 |
| `final/occlusion_by_k.png` | box IoU by K inside occlusion boxes vs the clean image | J7 |
| `final/strata_gt_road.png` | A by stratum (empty or found first guess, with or without road) | J8 |
| `final/cv_epoch.png` | CV A4 per epoch, stop epoch 33 vs 60 | I2, I3 |
| `final/time_per_tile.png` | time per tile by K | J9 |
| `report/ch1_*` to `report/ch5_*` | the 205 arms by chapter: tested changes and adopted recipes | Part 5 |

Historical figures (October and midway model, DINOv2; do not use them for the final model): `docs/figures/k_curve*.png`,
`k_quality_time.png`, `k_time.png`, `midway_kcurve.png`, `screen_overview.png`, `step_diagnostics.png`,
`method_diagram.png`, `method_diagram_submission.png`.

Still missing (the figure audit, 29 Nov): example tiles where the true mask has road (the existing galleries are
mostly road-free tiles), and per-fold CV results.

### 9.2 Glossary

| term | meaning |
|---|---|
| A | staff quality: 0.5 IoU + 0.3 clDice + 0.2 boundary IoU, 0 to 1 |
| A1, A2, A4, A8 | A after 1, 2, 4, 8 refinement steps; A0 is the first guess |
| ablated model | a model run with a part switched off or removed |
| ablation / intervention | running a trained model with a part switched off (reset-state, no-mask-feedback) |
| arm | one training configuration, trained with up to 3 seeds |
| boundary IoU | IoU on thin bands along the mask edges; rewards exact edges |
| clDice | agreement of the road centrelines (skeletons) of prediction and truth; rewards connected roads |
| control | the arm a change is compared with |
| CV (cross-validation) | train on 4 of 5 folds, score on the fifth, 5 times |
| dev / holdout | the two parts of Val (1112 / 557 tiles); dev was used for all choices |
| EMA | an exponential moving average of the weights during training; the saved model |
| encoder (E) | the frozen DINOv3-L network that turns the photo into features |
| epoch | one pass over all training tiles |
| feedback | feeding the latest mask back into the next step |
| first guess (y0, H0) | the mask from the small head H0 before any refinement (K = 0) |
| fold | one of the 5 groups of neighbouring tiles in the CV |
| global token | a learned vector that is not tied to a place and summarises the whole tile |
| IoU | intersection over union of predicted and true road pixels |
| K | the number of refinement steps |
| logit | the raw per-pixel output; positive means road |
| loop gain G | A4 - A1: what steps 2-4 add |
| out-of-fold | produced by a model that did not train on that tile |
| paired Δ | arm minus control with the same seed, averaged over seeds |
| pinhole lattice | tiny holes at fixed positions in every 16 px block of the mask (3.6) |
| placebo arm | a run with a change that should do nothing; measures noise |
| prog16 | the progress loss that trains the loop at depths up to 16 |
| reach | how far a logit can move from y0 after K steps (4 per step) |
| score | staff score: 100 (0.2 A1 + 0.2 A2 + 0.4 A4 + 0.2 stress A4) |
| SE | standard error of a mean |
| seed | the random number that fixes initial weights and data order |
| state / memory z | the core's output tokens, carried from step to step |
| stress set | test tiles corrupted by occlusion, shadow or blur (staff `make_stress`: blur sigma 1-2 px; shadow box of 4-12% of the tile darkened to 30-60%; occlusion box of 0.5-2% filled with the median colour) |
| token | a 192-number vector for one 16 x 16-pixel patch |
| Tversky loss | an overlap loss that weights missed road (0.7) more than false road (0.3) |
| wave | a batch of experiments run together (w2 ... w11 in arm names) |
| winner's curse | the best of many arms on one test set looks better there than it really is |
