# D049 — val_like H0 + the final recipe, on the actual final schedule (Rocio's H0 track)

**Author:** rrquiroz
**Written:** 2026-11-21
**Status:** Preregistration; not yet evaluated

Requested by the research-wave audit (PR #33, `docs/RESEARCH_WAVE_2026-11-20.md` §4): the matching
DINOv2 control for the DINOv3-L × val_like cell (D050) -- D044 already proved val_like H0 stacks with
the team's recipe architecture (score 53.191, 30-epoch base), but never tested on the actual final
schedule (`w4_rgb_enrich_color_e60s33`, D040: 60-epoch cosine, stopped at 33). Without this control, a
DINOv3-L comparison on the same schedule has nothing DINOv2-side to be paired against.

No new H0 training: reuses D042's existing `val_like_fold0/1` heads and bundled
`baseline_val_like.safetensors` unchanged. Only new piece: `configs/w4_rgb_enrich_color_e60s33_val_like.json`
(committed), identical to D044's own config except the schedule.

## Scope

3 seeds (11/12/13), generic `train_refiner.qsub`/`run_eval.qsub`, `--baseline` pointed at the existing
`$TEAM/runs/h0_val_like_rrquiroz/baseline_val_like.safetensors` (D042, unchanged).

## Prediction

| Quantity | Predicted value | Plausible range | Verdict |
|---|---:|---|---|
| Official score (3-seed mean) | **53.9** | **53.4 – 54.4** | Beats D044's own 30-epoch result (53.191) by roughly the same schedule effect D040 measured on the plain recipe |

**Reasoning:** D040's own schedule change (30 epochs -> 60 epochs/stop 33) on the *plain*
`w4_rgb_enrich_color` recipe moved the score from 51.676 to 52.447 (or 52.353 using only the two real
stopped runs, per the audit's correction of the mixed-measurement reference) -- a gain of about
+0.68-0.77. If this schedule effect applies similarly on top of D044's already-boosted val_like result
(53.191), the naive estimate is 53.191 + ~0.7 ≈ 53.9, the point estimate here. This assumes the
schedule effect and the H0-level effect are roughly independent (plausible: one is a training-length/LR
question, the other is a data-quality question) -- same qualitative reasoning as D044's own stacking
argument, now applied to a third lever (schedule) rather than two.

**What would count against this prediction:** a score at or below 53.191 (D044's own 30-epoch result)
would mean the schedule gain does not transfer once H0 is already fixed -- a genuinely different
pattern from every other combination on this track. A score matching D047's own result (53.939, same
schedule, same architecture, but prog16 instead of val_like H0) within noise would suggest the two H0
fixes (val_like data vs prog16 loss-shaping) land at a similar ceiling by different routes, worth
flagging explicitly if seen. A score below the plain-recipe e60s33 reference (52.447) would be a strong
red flag worth a wiring check before trusting (same checklist as D046/D047/D048: baseline path, A(0)
match, git clean).

## Sanity checks (same T8/D046-D048 checklist)

- [x] `report.json`'s `baseline` path is `baseline_val_like.safetensors` (D042's file) -- every seed.
- [x] A(0) matches D042's own val_like H0 value (0.4873) exactly, bit-identical across all 3 seeds.
- [x] `git_dirty: False`, checkpoint/train_run match per seed.

## Cost

3 training jobs at roughly the same cost as D046/D047 (~3.4-4 GPU-h each, same schedule/architecture) +
3 light eval jobs. No new H0 training, no new cache build.

---

## Result (measured 2026-11-21, jobs 8845290-92 train, 8848895/897/899 eval)

| seed | A(0) | A(1) | A(2) | A(4) | A(6) | A(8) | official score |
|---|---:|---:|---:|---:|---:|---:|---:|
| 11 | 0.4873 | 0.5292 | 0.5390 | 0.5406 | 0.5368 | 0.5335 | 53.725 |
| 12 | 0.4873 | 0.5277 | 0.5394 | 0.5416 | 0.5383 | 0.5338 | 53.771 |
| 13 | 0.4873 | 0.5307 | 0.5397 | 0.5433 | 0.5390 | 0.5339 | 53.932 |
| **mean** | 0.4873 | 0.5292 | 0.5394 | **0.5418** | 0.5380 | 0.5337 | **53.809** |

| Quantity | Predicted | Measured | In range? |
|---|---:|---:|---|
| Official score | 53.9 [53.4, 54.4] | 53.809 | **Yes** |

**Inside the registered range.** Delta vs D044's own 30-epoch result (53.191): +0.618, roughly D040's
own schedule effect, as predicted. Own spread 0.208, far smaller. Loop gain G = A4-A1: 0.0113 / 0.0139 /
0.0126, mean **0.0126** -- the number D050 must beat (not just the score) for the audit's switch
criterion. Notably close to D047's own result (53.939, DINOv3-L + prog16) -- flagged in the prediction
as worth watching, now observed: two different H0/loss fixes on different encoders land within 0.13 of
each other on this schedule.

**Verdict: confirms the gap D044 itself flagged.** Full writeup: `DECISIONS.md` D049.
