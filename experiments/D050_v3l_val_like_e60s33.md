# D050 — DINOv3-L/16 val_like H0 + the final recipe, on the final schedule (Rocio's H0/encoder track)

**Author:** rrquiroz
**Written:** 2026-11-21
**Status:** Preregistration; not yet evaluated

Requested by the research-wave audit (PR #33, `docs/RESEARCH_WAVE_2026-11-20.md` §4): the likely final
model's own cell -- DINOv3-L/16 (D046/D047, Train-only H0) combined with D042's val_like H0 fix (never
tested on the DINOv3-L cache), on the actual final schedule. Paired against D049 (the matching DINOv2
control, same config, same schedule).

**Stage-1 gate (before this prediction; a training-side check, not a dev-touching evaluation):**
val_like H0 built on the DINOv3-L cache (`scripts/train_h0_val_like.py`/`train_h0_val_like_fold.py`,
already redirect-aware, no code change). Still-missed count after val_like: 36 of 207 (well under the
audit's own kill threshold of 60) -- gate passes. False-road cost: 98 of 231 (42.4%), notably higher
than DINOv2's own val_like rate (81/224, 36.2%, D042) -- not itself a kill criterion per the audit's
text, but a real, higher trade-off worth weighing against the recall gain when the owner decides.

## Scope

3 seeds (11/12/13), **the same config file as D049** (`configs/w4_rgb_enrich_color_e60s33_val_like.json`
-- `fold_heads: val_like_fold` is an encoder-independent string), `ROADSEG_ENCODER_MODULE=roadseg.encoders.side_v3l`
added to each qsub job, `--baseline` pointed at the new
`$TEAM/runs/h0_val_like_v3l_rrquiroz/baseline_val_like.safetensors` (this entry's own Stage-1 artifact).

## Prediction

| Quantity | Predicted value | Plausible range | Verdict |
|---|---:|---|---|
| Official score (3-seed mean) | **54.7** | **54.0 – 55.4** | Beats D049 (the paired DINOv2 control) by roughly D046's own encoder-level gain (~+0.8) |

**Reasoning:** this cell stacks three levers already measured independently on this track: the recipe
architecture/enrichment gain, the schedule gain (D040), the val_like H0 gain (D042/D049), and the
DINOv3-L encoder gain (D046/D047). D049's own predicted/likely score (~53.9) plus D046's measured
encoder-level gain on the *same* architecture+schedule (+0.832, D046 vs the DINOv2 e60s33 reference)
gives a naive additive estimate of about 53.9 + 0.8 ≈ 54.7, the point estimate here -- following D044's
own precedent that an H0-level gain and an architecture/encoder-level gain tend to compound rather than
wash out, though D046 itself showed a partial (0.56) pass-through for the architecture lever, so some
discount from full additivity is already baked into the range's lower end.

**The audit's own decision rule applies here directly:** switch encoders only if 3/3 seeds beat the
paired D049 control **and** loop gain (G = A4-A1) is not lower. D046's own G was already slightly lower
than the plain-recipe DINOv2 G (0.0133 vs 0.0155) -- this entry reports both numbers for D050 vs D049
explicitly, not just the score delta, since that is the actual criterion the owner's switch decision
rests on.

**What would count against this prediction:** a score at or below D049's own result would mean the
DINOv3-L encoder gain does not survive once val_like H0 is already providing most of the recall benefit
-- i.e. the two H0-level/encoder-level fixes substantially overlap rather than compound, a genuinely
different pattern from D044's own finding (which combined H0-level + architecture-level, not two
different H0/encoder levers). A higher-than-54.0 false-road cost pattern persisting at the full-recipe
level (not just the H0-only Stage-1 gate) would reinforce the Stage-1 gate's own caveat about precision
trade-off. A loop gain G lower than D049's own G would mean this cell fails the audit's own switch
criterion even if the score itself is higher -- report explicitly regardless of the score outcome.

## Sanity checks (same T8/D046-D049 checklist)

- [ ] `report.json`'s `baseline` path is the new v3l val_like file (this entry's own Stage-1 artifact).
- [ ] A(0) matches this entry's own measured val_like H0 dev_A (0.5164) exactly, every seed.
- [ ] `git_dirty: False`, checkpoint/train_run match per seed.

## Cost

Stage-1 (already done): 2 cheap H0 jobs, well under 1 GPU-h combined. 3 training jobs at roughly the
same cost as D046/D047/D049 (~3.4-4 GPU-h each) + 3 light eval jobs.
