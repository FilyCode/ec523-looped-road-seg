# D044 — Combine D042's val_like H0 fix with the team's best recipe (Rocio's H0 track)

**Author:** rrquiroz
**Written:** 2026-11-17
**Status:** Preregistration; not yet evaluated

D042 (H1, merged) fixed most of the dev-rural empty-first-guess problem by training H0 on Train+86
Val-like-component-safe tiles, with matched OOF fold heads (`val_like_fold0/1`) and a matching bundled
baseline (`baseline_val_like.safetensors`) so train/eval y0 agree. On a *plain* `refiner_v1` architecture
(no RGB readout, no colour enrichment, no feature-grid flips) this alone lifted K4 dev A by +0.0198 (mean
0.5184 vs main's 0.4986), landing at a score (~51.79) already comparable to the team's best-known
architecture recipe, `w4_rgb_enrich_color` (RGB readout + colour/grid-flip enrichment; historical 3-seed
dev scores 51.693 / 51.611 / 51.724, mean ~51.676, D032). The two gains come from independent mechanisms
— an H0-level data fix vs a refiner-level architecture/enrichment change — and have never been tested
together. D044 retrains `w4_rgb_enrich_color` unchanged except `fold_heads` pointed at the `val_like_fold`
heads (`scripts/make_w4_rgb_enrich_color_val_like_config.py`, committed) and evaluates with `--baseline`
pointed at `baseline_val_like.safetensors`, to see whether the gains stack.

## Scope

3 seeds (11/12/13), `configs/w4_rgb_enrich_color_val_like.json`, via the generic
`scripts/qsub/train_refiner.qsub` + `scripts/qsub/run_eval.qsub` templates (`VARIANT=v2`,
`TRAIN_RUN=<run.json>`, `BASELINE=.../h0_val_like_rrquiroz/baseline_val_like.safetensors`). Same metric as
every prior entry on this track: K4 dev A mean over 3 seeds, compared against both single-arm reference
points above.

## Prediction

| Quantity | Predicted value | Plausible range | Verdict |
|---|---:|---|---|
| K4 dev A mean (3 seeds) | **0.527** (score ≈ **52.7**) | **0.525 – 0.530** (score 52.5 – 53.0) | Stacks mostly additively — clearly above *both* single-arm results (D042-alone 0.5184 / 51.79, recipe-alone ~51.68), not just the better of the two |

**Reasoning:** the two improvements plausibly attack different, largely non-overlapping failure modes.
D042's gain comes from fixing H0's first guess on dev-rural tiles it previously missed entirely (empty
first guess → the loop has nothing to refine); `w4_rgb_enrich_color`'s gain comes from the refiner's own
architecture and training-time colour/flip robustness, which should help refine *whatever* y0 it is
handed, including a better one. Nothing about the recipe's RGB-readout or enrichment mechanism depends on
the specific head that produced y0 — both already show direct, independent gains over their respective
baselines (D032's +0.104 vs the RGB pool; D042's +0.0198 vs main), with no shared training signal between
them. Own-spread precedent (D042's max−min at K4 was 0.0036; the recipe's 3-seed spread is similarly
tight, 51.611–51.724) suggests a real combined gain should be easy to detect against noise if it is as
large as predicted.

**What would count against this prediction:** a combined score clearly *below* ~52.0 (i.e., less than half
of D042's own gain survives once stacked onto the recipe) would mean the two mechanisms substantially
overlap — the recipe's enrichment/RGB-readout training may already be partially compensating for the same
dev-rural weakness D042 targets, so adding a better y0 gives diminishing returns. A score indistinguishable
from the better single arm (~51.7–51.9, inside noise of either) would mean the val_like heads interact
badly with this recipe's training dynamics (first time these heads have been co-trained with RGB-readout/
enrichment) — a genuine negative surprise, not just a smaller-than-hoped positive one. A score **above**
53.0 would be a larger stack than expected and worth double-checking for a bug (e.g. an eval accidentally
double-counting the gain, or a baseline/checkpoint mismatch) before taking at face value.

## Cost

3 training jobs (`scripts/qsub/train_refiner.qsub`, same cost class as any `w4_rgb_enrich_color` run per
D032/D033 precedent, ~2.2 GPU-h each) + 3 eval jobs (`scripts/qsub/run_eval.qsub`, light). No new cache
build (enrichment re-encodes on the fly, D023; `val_like_fold` heads already exist on disk from D042).

---

## Result (measured 2026-11-18, jobs 8732819-21 train, 8749452-54 eval)

| seed | A(0) | A(1) | A(2) | A(4) | A(6) | A(8) | official score |
|---|---:|---:|---:|---:|---:|---:|---:|
| 11 | 0.4873 | 0.5268 | 0.5324 | 0.5326 | 0.5272 | 0.5221 | 53.102 |
| 12 | 0.4873 | 0.5251 | 0.5340 | 0.5344 | 0.5301 | 0.5238 | 53.173 |
| 13 | 0.4873 | 0.5250 | 0.5347 | 0.5367 | 0.5312 | 0.5253 | 53.299 |
| **mean** | 0.4873 | 0.5256 | 0.5337 | **0.5346** | 0.5295 | 0.5237 | **53.191** |

| Quantity | Predicted | Measured | In range? |
|---|---:|---:|---|
| K4 dev A mean | 0.527 [0.525, 0.530] | 0.5346 | **No -- above range** |
| Score | ~52.7 [52.5, 53.0] | 53.191 | **No -- above range** |

**Exceeds the prediction, on the optimistic side.** Per this file's own "what would count against this"
paragraph, a score above 53.0 was flagged as needing a bug check before trusting it: verified each seed's
`report.json` carries its own matching checkpoint and `run.json`, the shared `baseline_val_like.safetensors`
path, `rgb_features: true`, and `v2_options` exactly matching the recipe -- no mismatch found. A(0) is
bit-identical across all three seeds and matches D042's own A(0) exactly, confirming no train/eval y0
mismatch. Own spread (score, max-min) is 0.197, dwarfed by the delta against both single-arm references
(+1.515 vs the recipe alone, +1.40 vs D042 alone) -- positive and far outside noise on 3 of 3 seeds.

**Verdict: the two mechanisms are closer to fully additive than "mostly additive."** RGB-readout and
enrichment training improve how the refiner loop processes whatever first guess it is handed, independent
of which head produced that guess, so a better H0 and a better refiner architecture compound rather than
trade off or overlap. This is the best dev score on record for this project at the time of writing. Full
writeup: `DECISIONS.md` D044.
