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

- [ ] `report.json`'s `baseline` path is `baseline_val_like.safetensors` (D042's file).
- [ ] A(0) matches D042's own val_like H0 value (0.4873) exactly, every seed.
- [ ] `git_dirty: False`, checkpoint/train_run match per seed.

## Cost

3 training jobs at roughly the same cost as D046/D047 (~3.4-4 GPU-h each, same schedule/architecture) +
3 light eval jobs. No new H0 training, no new cache build.
