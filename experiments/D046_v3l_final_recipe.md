# D046 — DINOv3-L/16 on the final recipe (w4_rgb_enrich_color_e60s33) (Rocio's H0/encoder track)

**Author:** rrquiroz
**Written:** 2026-11-19
**Status:** Preregistration; not yet evaluated

Owner assignment (`docs/TEAM_TODO.md`, 18 Nov): test DINOv3-L/16 on the team's actual final recipe,
compared against the DINOv2 final-schedule numbers (reference 52.447; long-progress-loss candidate
52.594, out of scope for this pass). T8/D041 already measured DINOv3-L/16 beating DINOv2 at the H0
level (+0.0237 dev_A) and on a *plain*, stripped-down `refiner_v1` architecture (K4 +0.0099, 3/3 seeds).
This entry extends that to the team's actual locked-in final recipe (`w4_rgb_enrich_color_e60s33`,
D040: RGB readout + colour/grid-flip enrichment, 60-epoch cosine stopped at epoch 33) -- the same
architecture/schedule the DINOv2 reference score (52.447) was measured on.

## Scope

3 seeds (11/12/13), `configs/w4_rgb_enrich_color_e60s33.json` (committed, unchanged from
`make_config`), via `scripts/qsub/train_refiner.qsub` / `run_eval.qsub` with
`ROADSEG_ENCODER_MODULE=roadseg.encoders.side_v3l` added to each job's `-v` list (same pattern as T8),
`--baseline` pointed at `/projectnb/ec523kb/students/rrquiroz/weights/dinov3_l16_1024/baseline_h0_v1.safetensors`.
Only the reference arm (not the long-progress-loss candidate, `w5g_prog16` -- a cheap follow-up once
this result is in, confirmed with the user).

## Prediction

| Quantity | Predicted value | Plausible range | Verdict |
|---|---:|---|---|
| Official score (3-seed mean) | **53.4** | **52.8 – 54.0** | Beats the DINOv2 reference (52.447) by a real, non-trivial margin |

**Reasoning, grounded in real numbers from this track, not just the plain-refiner deltas:**

| | DINOv2 | DINOv3-L/16 | delta |
|---|---:|---:|---:|
| Plain `refiner_v1` (T8/D041, same architecture both encoders) | 49.421 (49.713/49.384/49.164) | 50.919 (50.762/50.873/51.122) | **+1.498** |
| `w4_rgb_enrich_color_e60s33` (D040, DINOv2 measured; DINOv3-L this entry) | 52.447 (52.634/52.326/52.380) | **this run** | ? |

The encoder-level gain on a matched, simple architecture is +1.498 score points (own spread 0.360,
clearly exceeding it, 3/3 seeds -- same sign-consistency standard as D035/D041). The question is how
much of that carries through once the richer recipe's own architecture/enrichment gain is already
present. Two readings pull in different directions:

- **Full additivity** (D044's own finding: an H0-level fix and an architecture-level gain compounded
  *more* than naively expected when stacked) would predict roughly 52.447 + 1.498 ≈ 53.95.
- **Attenuation under a fixed architecture** (D041's own H0-to-K4 pass-through: +0.0237 at H0 narrowed
  to +0.0099 at K4, a ratio of about 0.42) would predict a much smaller carry-through, since the richer
  recipe may already be closer to whatever quality ceiling the project's cross-experiment pattern shows
  (K4 scores clustering in a narrow band across very different architectures/inputs).

D044's combination was encoder-*independent* (an H0 data fix + an architecture change, genuinely
separate mechanisms); this one combines an encoder swap with an architecture that was *designed and
tuned* around the DINOv2 feature space (RGB readout dimensions, enrichment calibrated on DINOv2
features) -- plausibly less cleanly additive than D044's case. The point estimate (53.4) sits roughly
60% of the way from the DINOv2 reference to the naive-full-additivity figure, reflecting a real but
partial carry-through -- a compromise between the two readings above, not a confident pick of either.

**What would count against this prediction:** a score at or below 52.447 would mean the encoder gain
does not survive at all once this specific architecture is in the loop -- a genuinely different outcome
than every other measurement on this track, worth real scrutiny (wiring check first, per the T8
sanity-check pattern: confirm `report.json`'s baseline path and A(0) match the known v3l values before
concluding anything). A score **above 54.0** (exceeding the naive full-additivity figure) would be a
larger-than-expected stack, similar to D044's own surprise, and should get the same wiring check before
trusting it. A score inside [52.8, 53.95] in line with the point estimate supports the "partial but
real carry-through" reading above.

## Sanity checks (before trusting the result, per T8's own checklist)

- [x] `report.json`'s `baseline` path is the v3l file (`.../dinov3_l16_1024/baseline_h0_v1.safetensors`),
      not the DINOv2 one -- every seed.
- [x] A(0) matches D041 Stage 1's measured `dev_A` (0.4883) exactly -- bit-identical across all 3 seeds
      (0.48830750907373255).
- [x] `git_dirty: False` for every seed's run; each `checkpoint`/`train_run` path matches its own seed.

## Cost

3 training jobs at roughly 3.4-4 GPU-h each (DINOv2's own e60s33 cost, +1024 vs 768 channels adds a
small one-time `fproj` cost, not the attention body) + 3 light eval jobs. No new cache build (the v3l
`clean` cache already covers train/dev/holdout).

---

## Result (measured 2026-11-19, jobs 8772248-50 train, 8791830-32 eval)

| seed | A(0) | A(1) | A(2) | A(4) | A(6) | A(8) | official score |
|---|---:|---:|---:|---:|---:|---:|---:|
| 11 | 0.4883 | 0.5235 | 0.5329 | 0.5343 | 0.5304 | 0.5262 | 53.121 |
| 12 | 0.4883 | 0.5235 | 0.5349 | 0.5387 | 0.5356 | 0.5324 | 53.459 |
| 13 | 0.4883 | 0.5226 | 0.5345 | 0.5365 | 0.5355 | 0.5346 | 53.256 |
| **mean** | 0.4883 | 0.5232 | 0.5341 | **0.5365** | 0.5338 | 0.5311 | **53.279** |

| Quantity | Predicted | Measured | In range? |
|---|---:|---:|---|
| Official score | 53.4 [52.8, 54.0] | 53.279 | **Yes** |

**Inside the registered range**, closer to the "partial attenuation" reading than "full additivity":
the naive full-additivity estimate (52.447 + 1.498 ≈ 53.95) overshoots by about 0.67; the matched-
architecture encoder gain (+1.498 on plain `refiner_v1`) carries through at roughly a 0.56 ratio onto
the richer recipe -- between D041's own H0-to-K4 ratio (0.42) and full carry-through (1.0). Own spread
(score) 0.339, far smaller than the delta vs the DINOv2 reference (+0.832) -- positive, 3 of 3 seeds.

**Verdict: DINOv3-L/16 beats the DINOv2 final recipe by a real, replicated margin** (+0.832 score),
measured on the team's actual architecture and schedule, not a stripped-down control. Does not clear
D035's switch-rule conditions (2)/(3) (licence/multi-layer-features still genuinely unasked) and does
not reopen the owner's final-recipe decision by itself. Full writeup: `DECISIONS.md` D046.
