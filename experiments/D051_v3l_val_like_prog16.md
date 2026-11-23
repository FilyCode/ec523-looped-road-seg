# D051 — DINOv3-L/16: val_like H0 + prog16 together, on the final schedule (Rocio's H0/encoder track)

**Author:** rrquiroz
**Written:** 2026-11-23
**Status:** Preregistration; not yet evaluated

Requested directly by Philipp's 21 Nov hand-off (`team_shared/messages/2026-11-21_philipp_to_rocio.md`,
request 1): the "likely final model" -- D050 only tested val_like H0 without `prog16`; this entry adds
`prog16` on top. Both D050 (fails the switch criterion without prog16) and D047 (DINOv3-L + prog16
alone, 53.939, best result so far) are now real reference points for how prog16 and val_like each
behave on DINOv3-L individually; this is the first test of both together.

**Gap worth flagging:** the analogous DINOv2 three-way control (DINOv2 + val_like + prog16) has not been
run either -- D049 only tested val_like without prog16 on DINOv2. So unlike D049/D050's clean pairing,
this entry's result cannot yet be checked against the audit's own switch criterion (score **and** loop
gain vs a *matched* DINOv2 cell) until that control exists too. This prediction compares against the
closest available single-lever references instead.

## Scope

3 seeds (11/12/13), `configs/w5g_prog16_val_like.json` (committed, = `make_config("w5g_prog16")` +
`fold_heads: val_like_fold`, confirmed identical to `configs/w6b_vl_prog16_hole2.json` minus that
config's additional `interior_w`/`log_gnorm` keys), `ROADSEG_ENCODER_MODULE=roadseg.encoders.side_v3l`,
`--baseline` pointed at the already-built `$TEAM/runs/h0_val_like_v3l_rrquiroz/baseline_val_like.safetensors`
(D050's Stage-1 artifact, correctly bundled after the preprocess fix -- no new H0 training needed).

## Prediction

| Quantity | Predicted value | Plausible range | Verdict |
|---|---:|---|---|
| Official score (3-seed mean) | **54.2** | **53.7 – 54.8** | A real but moderate gain over D047 alone (53.939), not necessarily the full naive-additive estimate |

**Reasoning:** two single-lever deltas are now measured on DINOv3-L: val_like H0 alone added +0.480
(D050's 53.759 vs D046's 53.279), prog16 alone added +0.660 (D047's 53.939 vs D046's 53.279). The naive
fully-additive estimate from either direction is 53.279 + 0.480 + 0.660 ≈ 54.42. This session's own
precedent cuts both ways on whether combinations land above or below naive additivity: D044 (val_like +
architecture, different mechanisms) landed *above* naive additivity; D050 (val_like + DINOv3-L encoder,
overlapping mechanisms -- both target dev-rural recall) landed *below* it. Val_like and prog16 are
different mechanisms again (H0 data fix vs loop-supervision loss shape), closer in spirit to D044's
case than D050's, so some positive interaction is plausible -- but D050's own result is a fresh reminder
not to assume stacking by default. The range is wide and centred a little below the naive estimate to
reflect this genuine, unresolved uncertainty.

**What would count against this prediction:** a score at or below D047's own result (53.939) would mean
val_like H0 adds nothing once prog16 is already improving the loop's own recall/decay behaviour -- plausible
given D050 already showed val_like's DINOv3-L-specific gain is smaller than its DINOv2 gain, and worth
checking directly against D047's own loop-gain and K8-K4 numbers if seen. A score matching or exceeding
the naive-additive estimate (~54.42) would support treating val_like and prog16 as genuinely independent
levers on this encoder. Either way, same wiring checklist as every prior entry (baseline path, A(0)
match, git clean) before trusting the number.

## Sanity checks (same T8/D046-D050 checklist)

- [ ] `report.json`'s `baseline` path is D050's val_like v3l file.
- [ ] A(0) matches D050's own measured val_like H0 dev_A (0.5164) exactly, every seed.
- [ ] `git_dirty: False`, checkpoint/train_run match per seed; `v2_options`/`progress` match the config.

## Cost

3 training jobs at roughly the same cost as D046/D047/D049/D050 (~3.4-4 GPU-h each) + 3 light eval jobs.
No new H0 training (reuses D050's Stage-1 baseline), no new cache build.

## Open follow-up (not this entry)

The matching DINOv2 control (val_like + prog16, no encoder change) has never been run. Needed before
the audit's own switch criterion can be properly checked for this specific combination -- flagged, not
built here, since the user's request was scoped to the DINOv3-L cell specifically.
