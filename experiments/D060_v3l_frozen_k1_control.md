# D060 — Matched one-step control (D006 Control A) on the frozen final recipe (Rocio's H0/encoder track)

**Author:** rrquiroz
**Written:** 2026-11-26
**Status:** Preregistration; not yet evaluated

Philipp's 26 Nov request, offered as an optional task: a direct control on the model actually being
shipped (D053 + Tversky, `w9_tversky_lr5e4_hole2`, the recipe now in the 5-fold CV) for the report's main
claim -- that looping adds genuine value, not just that a deeper/bigger-capacity model trained the same
way would have scored this well anyway. Mirrors D006's original Control A
(`configs/refiner_v1.json` -> `configs/refiner_v1_k1.json`): same recipe, trained allowed only one
refinement step.

## Scope and one judgement call, flagged explicitly

3 seeds (11/12/13), `configs/w9_tversky_lr5e4_hole2_k1.json` (committed,
`scripts/make_v3l_frozen_k1_config.py`): `make_config("w9_tversky_lr5e4_hole2")` with `step_weights:
[1.0]`, `p_k6: 0.0`, and **`progress` (prog16) removed entirely** -- not just left in place. Reasoning
(also in the config maker's own docstring): `progress_loss` draws its own n ~ U{0..15} steps without
gradient then k ~ U{1..4} more steps WITH gradient, independent of `step_weights`. Leaving it active
would still forward-unroll the model to random depths up to 16 during training (just gradient-truncated
past the last few steps) -- not a model "trained with only one refinement step" in any meaningful sense,
and exactly the kind of deep-unrolling exposure this control exists to rule out as an explanation for a
K4-vs-K1 gain. If the team intended `progress` to stay active despite this, this entry should be rebuilt
without the removal -- flagging the choice rather than deciding it silently.

Everything else (architecture, Tversky, `lr: 5e-4`, `interior_w`, DINOv3-L, the final 60-epoch/stop-33
schedule) is unchanged from the frozen recipe. `ROADSEG_ENCODER_MODULE=roadseg.encoders.side_v3l`,
Train-only H0 (same baseline as the frozen recipe). Small `-tc` on submission per Philipp's request, so
the running 5-fold CV keeps its GPUs.

**Not built in this entry:** Control B (one-step with cap 16, removing the cap confound) -- D006's own
sequencing was "A first, then B as a heavier run if A warrants it"; same approach here, revisit once A's
result is in.

## Prediction

The frozen recipe's own A(1)/A(4) are already measured (`v2s_w9_tversky_lr5e4_hole2_v3l_s1{1,2,3}`):
mean A(1) = 0.5299, mean A(4) = 0.5483 (loop gain +0.0184, consistent with D053's own +0.0193 and every
other DINOv3-L recipe on this track).

| Quantity | Predicted value | Plausible range | Verdict |
|---|---:|---|---|
| This control's own A(1) (3-seed mean) | **0.527** | **0.518 – 0.534** | Close to, maybe slightly below, the frozen model's own A(1) (0.5299) |
| Frozen A(4) (0.5483) minus this control's A(1) | **+0.021** | **+0.010 – +0.032** | A real, positive gap: looping adds value beyond single-step training alone |

**Reasoning:** the two A(1) numbers (frozen-model-trained-multi-step-but-scored-at-K1, vs this
control-trained-only-for-K1) test whether multi-step training itself already improves single-step
behaviour (if so, this control's A(1) would be *lower* than the frozen model's own A(1), since the
frozen model got extra supervision signal the control never sees) or whether they land about the same
(if single-step capability saturates regardless of training regime). No strong prior either way on this
specific recipe, hence the wide range centered just below the frozen model's own A(1) -- multi-step
training exposes the model to corrective signal a pure-K1 regime cannot replicate, so a small disadvantage
for the control seems more likely than an advantage, but not by a large margin. The second quantity (frozen
A4 minus control A1) is the one that actually answers "does looping help": a clearly positive gap, well
above the seed-to-seed noise this track typically sees (own-spread on comparable cells has run
0.1-0.5 points on the official-score scale, translating to roughly 0.002-0.01 on the 0-1 quality scale),
would support the report's main claim directly.

**What would count against this prediction:** this control's A(1) matching or exceeding the frozen
model's own A(4) would be a genuinely surprising result -- it would mean a single well-trained step
already captures the full gain the final recipe gets from looping, undermining the "looping helps" claim
this control was built to support. A negative or near-zero (frozen A4 - control A1) gap would be the
clearest form of that surprise and should be checked for a wiring error (baseline path, A(0) match, same
checklist as every other entry) before being read as a real finding.

## Sanity checks (same T8/D046-D059 checklist)

- [ ] `report.json`'s `baseline` path is the v3l Train-only file (`baseline_h0_v1.safetensors`) -- every seed.
- [ ] A(0) matches the frozen recipe's own known value (0.4883) exactly, bit-identical across all 3 seeds.
- [ ] `git_dirty` noted; checkpoint/train_run match per seed; training config confirmed exactly
      `step_weights == [1.0]`, `p_k6 == 0.0`, `progress` absent, `lr == 0.0005`, `interior_w == {"lam":
      2.0, "r": 2}`, `tversky == {"w": 1.0, "alpha": 0.3, "beta": 0.7}`.

## Cost

3 training jobs (~3.4-4 GPU-h each, same schedule/architecture as the frozen recipe, just a different
step-training regime) + 3 light eval jobs. No new H0 training, no new cache build. Submitted with a small
task-concurrency limit so the running 5-fold CV (array jobs 8966029/8966496) keeps its GPU priority.
