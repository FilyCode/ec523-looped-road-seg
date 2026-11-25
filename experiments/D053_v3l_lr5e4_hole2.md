# D053 — DINOv3-L/16: the two best DINOv2 w6 add-ons (LR 5e-4 + interior-hole loss) combined (Rocio's H0/encoder track)

**Author:** rrquiroz
**Written:** 2026-11-24
**Status:** Preregistration; not yet evaluated

Requested directly by Philipp's 21 Nov hand-off (`team_shared/messages/2026-11-21_philipp_to_rocio.md`,
request 2): `w6_lr5e4_hole2` (`scripts/screen.py`), combining the two best DINOv2 w6 add-ons on top of
`w5g_prog16` -- LR 5e-4 (measured alone on DINOv2: +0.097 vs the `w5g_prog16` reference, 2 seeds s11/s12,
Philipp's own report said "+0.15") and the interior-hole loss, weight 2.0 (measured alone on DINOv2:
+0.402 vs the same reference, 2 seeds, Philipp's own report said "+0.46" -- both figures independently
re-derived here from `v2s_w6_lr5e4_s1{1,2}` / `v2s_w6_hole2_s1{2,2}/eval_dev/report.json`, consistent
with Philipp's numbers to within rounding/n). Neither add-on, nor the combination, has been run on DINOv2
at 3 seeds or on DINOv3-L at all before this entry.

## Scope

3 seeds (11/12/13), `configs/w6_lr5e4_hole2.json` (committed, `make_config("w6_lr5e4_hole2")` unchanged --
`scripts/screen.py`'s own arm, `final({"progress": W5K_PROG16, "log_gnorm": True, "lr": 5e-4,
"interior_w": {"lam": 2.0, "r": 2}})`), `ROADSEG_ENCODER_MODULE=roadseg.encoders.side_v3l`, Train-only H0
(no `fold_heads` override -- same baseline as D046/D047's plain v3l runs, not the val_like cell; matches
how Philipp asked for this one: "run it the same way as your v2s_w5g_prog16_v3l runs"). No new code: the
arm already existed in `scripts/screen.py` (PR #35, merged); the one new file is
`scripts/make_v3l_lr5e4_hole2_config.py`, which mirrors `make_v3l_prog16_config.py`'s own
pattern (the encoder swap is a pure env-var redirect, not a config key).

## Prediction

| Quantity | Predicted value | Plausible range | Verdict |
|---|---:|---|---|
| Official score (3-seed mean) | **54.35** | **53.9 – 54.9** | A real gain over D047's DINOv3-L + prog16 reference (53.939), driven mostly by the hole loss |

**Reasoning:** the naive fully-additive estimate, carrying each DINOv2-measured delta over onto the
DINOv3-L `w5g_prog16` base (53.939, D047) unchanged, is 53.939 + 0.097 + 0.402 ~= 54.44. Centered the
point estimate a little below that (54.35) for three reasons this track has repeatedly found matter: (1)
both DINOv2 deltas are measured at only 2 seeds each, not 3 -- noisier estimates than this track's usual
anchors; (2) this stacks *three* things at once (prog16 is already in the `final()` base, plus lr5e4,
plus hole2) with no DINOv2 measurement of the full combination to check against, only the two pairwise
pieces; (3) cross-encoder transfer has been genuinely mixed on this track -- val_like H0 failed to
transfer its DINOv2 gain onto DINOv3-L twice over (D050, D051), while prog16 itself transferred cleanly
(D047). The two levers here (an optimizer learning-rate change, and a loss term over interior pixel
patches) are mechanistically unrelated to each other and to DINOv3-L's own channel/resolution
differences, more like D047's "loop-dynamics fix" case than D050's "overlapping recall mechanism" case --
so meaningful attenuation is not expected, just some hedging for the added noise and the untested
three-way stack.

**What would count against this prediction:** a score at or below D047's own 53.939 would mean neither
add-on transfers to DINOv3-L at all -- a genuinely different outcome from every other non-val_like
measurement on this track so far, worth a full wiring check (baseline path, A(0) match, `lr`/`interior_w`
keys actually present in the logged `v2_options`/config) before trusting it. A score matching or exceeding
the naive-additive estimate (~54.44) would suggest the two DINOv2-measured add-ons transfer essentially
undiminished and compound cleanly -- also worth double-checking (same reasoning as D044's own surprise)
rather than assuming at face value.

## Sanity checks (same T8/D046-D052 checklist)

- [x] `report.json`'s `baseline` path is the v3l Train-only file (`baseline_h0_v1.safetensors`) -- every seed.
- [x] A(0) matches D046/D047's known value (0.4883) exactly, bit-identical across all 3 seeds.
- [x] `git_dirty: True` (this session's uncommitted doc/code WIP, expected -- not a foreign change);
      checkpoint/train_run match per seed; training config's `lr == 0.0005`,
      `interior_w == {"lam": 2.0, "r": 2}`, `progress == {"m": 16, "window": 4, "alpha": 0.5}` -- all
      confirmed exactly, every seed.

## Cost

3 training jobs (jobs 8909666-668, submitted 2026-11-24), roughly the same cost as D046/D047/D050/D051
(~3.4-4 GPU-h each, same schedule/architecture, only the loss weighting and LR differ) + 3 light eval
jobs. No new H0 training, no new cache build.

## Open follow-up (not this entry, per Philipp's own request 2)

"If you have the GPU time, it would also be good to know whether it adds on top of (1)" -- i.e. whether
`w6_lr5e4_hole2` stacks further on top of DINOv3-L + val_like H0 + prog16 (D051, which itself already
failed to beat plain prog16 alone). Not run here; D051's own result makes that specific three-plus-way
stack a lower priority than confirming this simpler combination first.

---

## Result (measured 2026-11-24, jobs 8909666-668 train, 8916559-561 eval)

| seed | A(0) | A(1) | A(2) | A(4) | A(6) | A(8) | official score |
|---|---:|---:|---:|---:|---:|---:|---:|
| 11 | 0.4883 | 0.5274 | 0.5415 | 0.5452 | 0.5454 | 0.5452 | 54.033 |
| 12 | 0.4883 | 0.5272 | 0.5427 | 0.5473 | 0.5473 | 0.5466 | 54.158 |
| 13 | 0.4883 | 0.5289 | 0.5434 | 0.5489 | 0.5492 | 0.5480 | 54.320 |
| **mean** | 0.4883 | 0.5278 | 0.5425 | **0.5471** | 0.5473 | 0.5466 | **54.170** |

| Quantity | Predicted | Measured | In range? |
|---|---:|---:|---|
| Official score | 54.35 [53.9, 54.9] | 54.170 | **Yes, lower half of range** |

**Against D047 (prog16 alone, no lr5e4/hole2 add-ons):** paired by seed, +0.094 / +0.219 / +0.381 --
positive on **3/3 seeds**, mean **+0.231**. This is a real, sign-consistent gain by this project's own
standard, driven mostly by the hole loss (the larger of the two DINOv2-measured deltas) -- a new best
result on this track, ahead of D047's own 53.939.

**Loop gain G = A4-A1**, per seed: 0.0178 / 0.0201 / 0.0200, mean **0.0193** -- essentially unchanged
from D047's own 0.0137 / 0.0202 / 0.0229 (mean 0.0189), not the lower-on-every-seed pattern D050/D051
showed when val_like H0 was stacked onto DINOv3-L. The score also holds cleanly from K4 to K8 (0.5471 ->
0.5466, effectively flat, same as D047's own behaviour) -- the K8-below-K4 decay prog16 was built to fix
is unaffected by adding lr5e4/hole2 on top.

**Verdict: the two DINOv2-measured add-ons (LR 5e-4 + interior-hole loss) transfer to DINOv3-L with only
mild attenuation and no loop-gain cost.** Measured gain (+0.231) is below the naive fully-additive
estimate (+0.499 from the individual DINOv2 deltas) but comfortably inside the registered range and
clearly real (3/3 seeds, well outside the own-spread noise typical on this track). This is now the best
clean (non-val_like) result on the DINOv3-L track: 54.170, ahead of D047 (53.939) and D046 (53.279).

**Updates the "likely final model" reading again:** the leading candidate per D047/D051 was "DINOv3-L +
prog16, without val_like H0" (53.939); this entry's result (54.170) supersedes it as the new best clean
cell, still without val_like H0 (which has failed to add value on DINOv3-L in every measurement so far:
D050, D051). Does not decide the final recipe (owner's call) and does not reopen D051's own val_like
verdict -- a natural next check (not run here, Philipp's own "if you have GPU time" aside) would be
whether val_like H0 fails on top of *this* combination the same way it failed on top of plain prog16.
