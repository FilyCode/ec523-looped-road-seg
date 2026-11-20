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

- [ ] `report.json`'s `baseline` path is the v3l file.
- [ ] A(0) matches D041/D046's known value (0.4883) exactly, every seed.
- [ ] `git_dirty: False`, checkpoint/train_run match per seed.

## Cost

3 training jobs at roughly the same cost as D046 (~3.4-4 GPU-h each, same schedule/architecture, only
the loss weighting differs) + 3 light eval jobs. No new cache build.
