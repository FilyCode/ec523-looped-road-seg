# D047 — DINOv3-L/16 on the long-progress-loss candidate (w5g_prog16) (Rocio's H0/encoder track)

**Author:** rrquiroz
**Written:** 2026-11-20
**Status:** Preregistration; not yet evaluated

Follow-up to D046 (DINOv3-L/16 beats the DINOv2 final-recipe reference by +0.832, 3/3 seeds). D046 left
one of the owner's two comparison points untested: `w5g_prog16` (Philipp's long-progress-loss candidate,
PR #29, merged), the "leading candidate" for the final recipe per `docs/TEAM_TODO.md` (18 Nov) -- not
yet a formally adopted recipe (no `DECISIONS.md` entry of its own), but measured with a real 3-seed gain
over the plain reference on the DINOv2 encoder (52.754 / 52.322 / 52.706, mean 52.594, +0.147 vs
52.447). This entry tests the same DINOv3-L/16 encoder swap on this arm.

No new code: confirmed directly (`make_config` diff) that `w5g_prog16` differs from
`w4_rgb_enrich_color_e60s33` (D046) only in `progress` (`{"m": 16, "window": 4}` vs `{"m": 6}`) and
`name` -- same `enrich`, same `rgb_readout`, same schedule. `progress_loss` (`roadseg/train.py`) is a
pure loss-shaping function over model outputs/features, with no encoder-specific code path, so D046's
`frozen_encode` fix is the only redirect-awareness this arm needs too, and it's already in place.

## Scope

3 seeds (11/12/13), `configs/w5g_prog16.json` (committed, unchanged from `make_config`), same qsub
pattern as D046 (`ROADSEG_ENCODER_MODULE=roadseg.encoders.side_v3l`, `--baseline` pointed at
`.../dinov3_l16_1024/baseline_h0_v1.safetensors`).

## Prediction

| Quantity | Predicted value | Plausible range | Verdict |
|---|---:|---|---|
| Official score (3-seed mean) | **53.43** | **53.0 – 53.9** | Beats the DINOv2 `w5g_prog16` reference (52.594) by a real margin, similar order to D046's own encoder-level gain |

**Reasoning:** `w5g_prog16`'s own gain over the plain reference on DINOv2 is +0.147 (52.594 vs 52.447).
If this gain applies on top of D046's DINOv3-L/16 base (53.279) at a similar ratio, the naive estimate
is 53.279 + 0.147 ≈ 53.43 -- the point estimate here, unlike D046's own prediction, leans toward closer
to full additivity rather than hedging between two readings. Reasoning for that: `w5g_prog16`'s
mechanism is a loss-shaping change over the *loop's own dynamics* (supervising more steps, a window
over gradient-bearing iterations) -- it does not touch feature representation or architecture
dimensions tuned to a specific encoder's channel count the way RGB-readout/enrichment arguably are.
A loop-dynamics fix plausibly transfers more cleanly across encoders than an architecture gain does,
so less attenuation is expected here than D046's own 0.56 pass-through ratio.

**What would count against this prediction:** a score at or below 53.279 (D046's own result, no arm) would
mean the progress-loss gain does not transfer to DINOv3-L/16 at all -- a genuinely different outcome from
every other measurement on this track, worth a wiring check (same T8/D046 checklist: baseline path, A(0)
match) before trusting it. A score above 53.9 would be a larger-than-naive-additive stack, similar to
D044's own surprise, and also worth double-checking before trusting.

## Sanity checks (same T8/D046 checklist)

- [x] `report.json`'s `baseline` path is the v3l file -- every seed.
- [x] A(0) matches D041/D046's known value (0.4883) exactly, bit-identical across all 3 seeds.
- [x] `git_dirty: False`, checkpoint/train_run match per seed; `v2_options` exactly matches the recipe;
      training config's `progress` block confirmed `{"m": 16, "window": 4, "alpha": 0.5}`.

## Cost

3 training jobs at roughly the same cost as D046 (~3.4-4 GPU-h each, same schedule/architecture, only
the loss weighting differs) + 3 light eval jobs. No new cache build.

---

## Result (measured 2026-11-20, jobs 8810863-65 train, 8820883-85 eval)

| seed | A(0) | A(1) | A(2) | A(4) | A(6) | A(8) | official score |
|---|---:|---:|---:|---:|---:|---:|---:|
| 11 | 0.4883 | 0.5261 | 0.5397 | 0.5398 | 0.5393 | 0.5389 | 53.647 |
| 12 | 0.4883 | 0.5251 | 0.5408 | 0.5453 | 0.5453 | 0.5447 | 53.980 |
| 13 | 0.4883 | 0.5260 | 0.5404 | 0.5489 | 0.5511 | 0.5513 | 54.190 |
| **mean** | 0.4883 | 0.5257 | 0.5403 | **0.5447** | 0.5452 | 0.5450 | **53.939** |

| Quantity | Predicted | Measured | In range? |
|---|---:|---:|---|
| Official score | 53.43 [53.0, 53.9] | 53.939 | **No -- above range** |

**Exceeds the prediction, on the optimistic side -- above the "would count against" bug-check
threshold named in this file.** Checked directly: every seed's `report.json`/`run.json` carries the
correct checkpoint, baseline, `v2_options`, and `progress` config -- no mismatch. The long-progress-loss
gain is about **4.5x larger** on DINOv3-L/16 (+0.660 vs D046's plain-recipe base) than its own DINOv2-only
gain (+0.147). Visible mechanism in the K-curve: A(6)/A(8) are flat-to-rising relative to A(4) here
(s13: 0.5489 -> 0.5513), unlike D046's own falling K8-K4 pattern on the same encoder -- the richer
DINOv3-L features combined with 16-step supervision let the loop keep improving past K4 rather than
decay, more pronounced than `w5g_prog16`'s documented DINOv2-level effect.

**Verdict: best dev score on record for this project.** Own spread 0.543, far smaller than either
delta (+1.345 vs the DINOv2 reference, +0.660 vs D046), positive on 3/3 seeds. Does not adopt
`w5g_prog16` as the final recipe by itself -- owner decision, now with a second, stronger data point in
its favour on DINOv3-L specifically. Worth a longer K-sweep (`scripts/eval_long_k.py`) on this run
before concluding where its quality ceiling sits, given the rising-not-falling K8 pattern. Full
writeup: `DECISIONS.md` D047.
