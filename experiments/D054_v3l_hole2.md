# D054 — DINOv3-L/16: interior-hole loss alone, decomposing D053 (Rocio's H0/encoder track)

**Author:** rrquiroz
**Written:** 2026-11-24
**Status:** Preregistration; not yet evaluated

Philipp's 24 Nov owner decision (`team_shared/messages/2026-11-23_philipp_to_rocio.md`, "Update (24 Nov,
10:30)"): D053 (`w6_lr5e4_hole2`) changed two things against D047 at once (LR 5e-4 and the interior-hole
loss) and can't say which one helped. The final CV recipe is chosen from three DINOv3-L cells, all
against D047 (53.939): prog16 alone (D047), +hole (this entry, `w6_hole2`), +hole+lr5e4 (D053, 54.170).
This entry isolates the hole loss alone.

## Scope

3 seeds (11/12/13), `configs/w6_hole2.json` (committed, `make_config("w6_hole2")` unchanged -- `lr`
stays at the default 0.0003, only `interior_w: {"lam": 2.0, "r": 2}` added on top of `w5g_prog16`),
`ROADSEG_ENCODER_MODULE=roadseg.encoders.side_v3l`, Train-only H0 (same baseline as D046/D047/D053).
No new code: the arm already existed in `scripts/screen.py`; the one new file is
`scripts/make_v3l_hole2_config.py`, mirrors `scripts/make_v3l_lr5e4_hole2_config.py`'s own pattern.

## Prediction

| Quantity | Predicted value | Plausible range | Verdict |
|---|---:|---|---|
| Official score (3-seed mean) | **54.05** | **53.9 – 54.3** | A real gain over D047 (53.939), likely accounting for most of D053's own +0.231 |

**Reasoning:** on DINOv2, the hole loss alone gave +0.402 (own re-derivation, 2 seeds) vs LR 5e-4 alone's
+0.097 -- the hole loss is clearly the larger individual lever. D053's combined result on DINOv3-L
(+0.231 vs D047, below the DINOv2-measured naive-additive estimate of +0.499) already shows attenuation
when both levers transfer together; if the hole loss does most of that work (consistent with its larger
DINOv2-alone effect and Philipp's own note that "on DINOv2 the hole loss recovers most of what prog16
costs at K4"), this entry's own result should land close to, but very likely at or below, D053's 54.170 --
little room for the LR change to be stacking much additional lift on top. Centered a little below D053's
own result (54.05) with a range that stays mostly between D047 and D053, since a result *above* D053
would mean LR 5e-4 actively hurts when combined with the hole loss (a genuinely different, more surprising
outcome worth double-checking before trusting).

**What would count against this prediction:** a score at or below D047 (53.939) would mean the hole loss
itself doesn't transfer to DINOv3-L at all -- surprising given D053's own clean 3/3-seed gain already
required at least one of the two levers to work, and worth a full wiring check before trusting. A score
above D053 (54.170) would mean LR 5e-4 is actively *subtracting* from the combination -- also surprising,
and would flip this track's practical recommendation (hole alone, not hole+lr5e4, as the better recipe).

## Sanity checks (same T8/D046-D053 checklist)

- [x] `report.json`'s `baseline` path is the v3l Train-only file (`baseline_h0_v1.safetensors`), now
      resolved via the team-readable `$TEAM/weights/dinov3_l16_1024/` path (D052/item-6 redirect) --
      every seed.
- [x] A(0) matches D046/D047/D053's known value (0.4883) exactly, bit-identical across all 3 seeds.
- [x] `git_dirty: False`, every seed (training started after the D052/D053 commits landed); checkpoint/
      train_run match per seed; training config confirmed exactly `lr == 0.0003` (unchanged default,
      NOT D053's 0.0005), `interior_w == {"lam": 2.0, "r": 2}`, `progress == {"m": 16, "window": 4,
      "alpha": 0.5}` -- every seed.

## Cost

3 training jobs (jobs 8928612-614, submitted 2026-11-24), roughly the same cost as D046/D047/D053
(~3.4-4 GPU-h each) + 3 light eval jobs (8935774-776). No new H0 training, no new cache build.

---

## Result (measured 2026-11-24/25, jobs 8928612-614 train, 8935774-776 eval)

| seed | A(0) | A(1) | A(2) | A(4) | A(6) | A(8) | official score |
|---|---:|---:|---:|---:|---:|---:|---:|
| 11 | 0.4883 | 0.5256 | 0.5382 | 0.5428 | 0.5424 | 0.5413 | 53.768 |
| 12 | 0.4883 | 0.5275 | 0.5391 | 0.5418 | 0.5427 | 0.5429 | 53.799 |
| 13 | 0.4883 | 0.5268 | 0.5390 | 0.5452 | 0.5457 | 0.5459 | 53.959 |
| **mean** | 0.4883 | 0.5266 | 0.5388 | **0.5433** | 0.5436 | 0.5434 | **53.842** |

| Quantity | Predicted | Measured | In range? |
|---|---:|---:|---|
| Official score | 54.05 [53.9, 54.3] | 53.842 | **No -- below the predicted range** |

**Against D047 (prog16 alone, no hole loss, no LR change):** paired by seed, **-0.171 / -0.140 / +0.020**
-- negative on **2/3 seeds**, mean **-0.097**. The hole loss alone does **not** reliably beat D047 on
DINOv3-L; if anything it is a mild, inconsistent wash, not the "large lever" analogy from DINOv2 (+0.402
alone there) suggested. Loop gain G=A4-A1: 0.0172 / 0.0143 / 0.0184, mean **0.0166** -- close to D047's
own 0.0137/0.0202/0.0229 (mean 0.0189), no clear pattern either way.

**This directly contradicts the registered prediction, which assumed the hole loss (the larger DINOv2-
alone lever) would account for most of D053's combined gain.** The data says the opposite: since D053
(hole+lr5e4 together) was +0.231 on 3/3 seeds, and hole-alone here is roughly a wash (-0.097, 2/3 seeds
negative), **LR 5e-4 -- not the hole loss -- is the lever actually doing the work on DINOv3-L.** This is
the reverse of the DINOv2 pattern (hole +0.402 alone vs LR +0.097 alone), and the registered "what would
count against this prediction" paragraph's less-expected branch ("LR 5e-4 actively subtracting... a more
surprising outcome") is close to, though not quite, what happened -- the hole loss itself simply doesn't
transfer to DINOv3-L the way it does to DINOv2, rather than LR being actively harmful on its own (no
DINOv3-L lr5e4-alone cell exists yet to confirm that directly).

**Verdict: on DINOv3-L, the three-cell comparison now reads D047 (53.939, prog16 alone) ~ D054
(53.842, +hole, a wash) < D053 (54.170, +hole+lr5e4, the only cell with a real 3/3-seed gain).** The
practical recommendation for the final CV recipe is **DINOv3-L + prog16 + LR 5e-4 + interior-hole loss
(D053's exact recipe)** -- not because the hole loss earns its own keep here, but because the combined
recipe is still the best measured cell, and no DINOv3-L lr5e4-alone cell exists to show whether the hole
loss is doing any positive work at all inside that combination (it could be net-neutral there too; only
the full three-cell comparison asked for has been run, as specified). Flagging this surprise prominently
since it reverses the DINOv2-derived intuition Philipp's hand-off was built on, and the final CV recipe
choice depends on it.

**Not run (would resolve the remaining ambiguity, not requested):** DINOv3-L + LR 5e-4 alone (no hole
loss) -- would show directly whether LR 5e-4 by itself already captures D053's full gain, or whether hole
and LR have a positive interaction only when combined (D054 alone being a wash doesn't rule out the latter
-- it only rules out hole loss being independently sufficient).
