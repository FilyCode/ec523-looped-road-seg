# T8 — DINOv3-L/16 full-length H0 + refiner (Rocio's encoder track)

**Author:** rrquiroz
**Written:** 2026-11-12
**Status:** Preregistration (Stage 1 only); not yet evaluated

Follow-up to D035 (W3 encoder A/B, 5-epoch H0 shard screen) and KL-125, whose own "Fix trigger"
column names the next step: *"Re-run at full length first (a 5-epoch shard screen, same caveat as
the other arms)."* D035 measured DINOv3-L/16 (`v3l`, Meta "other"-licensed web weights) beating the
DINOv2-B/14 control by +0.0163 mean K0 dev-shard A (3/3 seeds), clearing the pinned switch bar —
condition (1) of the switch rule only. Conditions (2)/(3) (staff Q3 licence/multi-layer-features
answer; licence disclosure) remain open, and the team's separate decision to ship DINOv2 this wave
(KL-125) is logistics-driven and unaffected by this track's result either way.

This file does not reopen the shipped recipe. It is Rocio's own track (D035's framing), isolated
from the main cache via `roadseg/encoder_select.py` + `roadseg/encoders/side_v3l.py` — see
`DECISIONS.md` for the indirection mechanism once it's logged there.

## Scope

**Stage 1 (this preregistration):** train H0 (`scripts/train_h0.py --fold-scheme id64`) on the new
DINOv3-L/16 feature cache (`$TEAM/features/dinov3_l16_1024-02b19d2521fc/`, built job 8591948, 4191
clean + 2522 stress1001 tiles, isolated from the DINOv2 cache by encoder+weights-hash keying), scored
on the real dev split — not the 997-tile W3 shard D035 used. This is the first real-data screen point
beyond the shard.

**Stage 2 (separate preregistration, before its own dev evaluation):** train the reference refiner
(`configs/refiner_v1.json`) on this cache and run the full K-curve (`scripts/run_eval.py` +
`scripts/step_diagnostics.py`). Not predicted here — D009 gates evaluation, not training, so the
refiner training itself is unconstrained by this file; its own prediction will be registered in a
follow-up commit before `run_eval.py`/`step_diagnostics.py` touch dev.

## Prediction (Stage 1: H0 dev_A)

| Quantity | Predicted value | Plausible range | Verdict |
|---|---:|---|---|
| `dev_A` (v3l full-Train H0, id64 scheme, scored on real dev) | **0.478** | **0.47 – 0.49** | Beats the standing DINOv2 H0 baseline (`dev_A` 0.4646) by more than noise |

**Reasoning:** D035's 5-epoch shard screen showed v3l beating the DINOv2 control by +0.0163 (3/3
seeds, shard dev_A 0.4679 vs E-ctl's 0.4517). Full-Train training (more data, the production id64
fold scheme rather than a 5-epoch shard run) on the real dev split should land in a similar or
slightly better range — modulo shard-vs-full-dev distribution differences not yet measured, which is
exactly what this run is for.

**What would count against this prediction:** a measured `dev_A` at or below 0.4646 (no improvement
over the shipped baseline) would contradict the direction of D035's result outright, the same way
E-v3L's own D035 result contradicted its pre-registered shard prediction. A value inside
[0.47, 0.49] but at the low end would still support the direction while suggesting the shard screen
overstated the gain once a real H0 fit (not a 5-epoch one) is trained.

## Cost

H0 training on real Train (4191 tiles) is expected to cost roughly the same as the shipped recipe's
H0 training (~0.54 GPU-h on record) — channel count (1024 vs 768) barely moves H0-head FLOPs.

## Sanity checks (before trusting `dev_A`)

- [ ] `ROADSEG_ENCODER_MODULE=roadseg.encoders.side_v3l` set for the job (confirm in the qsub `-v` or job env, not inferred from output alone).
- [ ] Cache key in the run's logged metadata matches `dinov3_l16_1024-02b19d2521fc...` — confirms the DINOv2 cache was not silently read instead.
- [ ] `FOLD_SIZES` printed by `train_h0.py` matches the production id64 split sizes (sanity against a corrupted or partial cache).
