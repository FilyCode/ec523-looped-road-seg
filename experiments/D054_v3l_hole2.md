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

- [ ] `report.json`'s `baseline` path is the v3l Train-only file (`baseline_h0_v1.safetensors`) -- every seed.
- [ ] A(0) matches D046/D047/D053's known value (0.4883) exactly, bit-identical across all 3 seeds.
- [ ] `git_dirty` noted (expected true/false depending on commit timing); checkpoint/train_run match per
      seed; training config's `lr == 0.0003` (unchanged default, NOT D053's 0.0005),
      `interior_w == {"lam": 2.0, "r": 2}`, `progress == {"m": 16, "window": 4, "alpha": 0.5}`.

## Cost

3 training jobs (jobs 8928612-614, submitted 2026-11-24), roughly the same cost as D046/D047/D053
(~3.4-4 GPU-h each) + 3 light eval jobs. No new H0 training, no new cache build.
