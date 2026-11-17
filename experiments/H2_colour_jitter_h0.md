# H2 — Colour-jitter H0 augmentation, re-encoded (Rocio's H0 track)

**Author:** rrquiroz
**Written:** 2026-11-14
**Status:** Preregistration; not yet evaluated

Follow-up to H1 (D042, merged), which fixed most of the dev-rural empty-first-guess problem by adding
real Val-origin tiles to H0 training. H2 (`docs/H0_ENCODER_TASKS.md` §2, rank 2) tests the *same*
suspected cause — dev-rural tiles show a bluer colour cast Train never does — **without touching any
Val label**: colour-shift Train images toward Val's measured statistics, re-encode, train H0 on
originals + the shifted copy. Independently re-measured the cited statistic first
(`scripts/measure_bluered_shift.py`, job 8672942): Train-rural-road mean (blue − red) 0.0106, dev
0.0436, dev share above 0.04 is 49.5% — reproduces the external report almost exactly. Calibrated the
shift delta (0.03) against this measured gap, not the external report's unexplained "+0.17" figure
(`roadseg/enrich.py:blue_red_shift`, `COLOUR_VARIANTS = {"aug_bluered": 0.03}`).

Unlike H1 step B, this head is genuinely Train-only — no real Val pixels enter training at all, only a
synthetic colour-shifted copy of Train's own images — so the D036 bar (K0 dev A mean over seeds
11/12/13 > 0.4778) directly applies, and dev stays a clean held-out set throughout.

## Scope

`scripts/train_h0_colour.py --out-dir $TEAM/runs/h0_colour_rrquiroz --variant aug_bluered`: trains H0 on
Train originals (2522 tiles) + the `aug_bluered` colour copy (2522 tiles, same labels) at 3 seeds
(11/12/13), scores each on dev (overall + rural), and reports metric (a) recall on the 198 dev road
tiles the production head misses entirely and metric (c) false-road cost on the 224 correctly-empty
dev tiles — same metrics H1 used, so the two are directly comparable.

## Prediction

| Quantity | Predicted value | Plausible range | Verdict |
|---|---:|---|---|
| `dev_A_mean` (overall, 3 seeds) | **0.465** | **0.455 – 0.480** | Does **not** clearly clear the D036 bar (0.4778) — a small, uncertain movement, not a confirmed pass |
| `dev_A_mean_rural` (3 seeds) | **0.39** | **0.37 – 0.41** | No strong directional claim; reported descriptively |

**Reasoning:** this is a meaningfully weaker intervention than H1. H1 added *real* other-region tiles,
carrying every difference between Train and Val (texture, content, acquisition conditions) along with
the colour statistic; H2 corrects only the one measured statistic (mean blue-red) on Train's own
existing images, leaving every other Train-vs-Val difference untouched. H1's own step-A finding that
"the Train-like colour tercile still misses 20.5% of road, about 10x the Train OOF rate" shows colour is
not the whole story even when combined with real tiles — on its own, it should move the needle much
less. The task doc's own risk flag (wave-4 "extra copies per tile gave no gain for the refiner") is a
different mechanism (refiner, not H0) but is a general caution against assuming synthetic copies help.

**Secondary metrics, predicted directionally (no numeric bar, per the task doc):**
- (a) recall on the 198 missed tiles: some tiles likely recover (**predicted 10–30%**, well below H1's
  78.3%), since the shift pushes some Train-trained decision boundary toward bluer tiles, but with much
  less information than a real tile carries.
- (c) false-road cost on the 224 correctly-empty tiles: a modest increase is plausible (**predicted
  10–25 tiles**, well below H1's 81/224), since any softening of the "no road" prior trades some
  precision for recall.

**What would count against this prediction:** a `dev_A_mean` clearly above 0.49 (clearing the bar with
room to spare) would mean colour alone is a bigger lever than expected and should prompt revisiting
whether H1's gain was mostly colour-driven after all. A `dev_A_mean` below 0.45, or a recall gain under
5%, would mean the shift is too weak or miscalibrated (worth re-checking the delta against the
measurement in `scripts/measure_bluered_shift.py`'s artifact). A false-road cost far above 25 tiles for
a recall gain under 15% would mean this trade is a net loss, not worth pursuing further than this one
test.

## Cost

Cache build (`aug_bluered`, Train tiles only): job 8687008, 149s, 2522 tiles — matches the measured
`stress1001` precedent exactly (`docs/MEMORY_TABLE.md`). H0 training on cached features, 3 seeds: light,
a few minutes expected (same order as H1's ~7 min/seed on a larger 2608-2162-tile combined set).

---

## Result

(Filled in after the qsub job runs — not edited into the prediction above.)
