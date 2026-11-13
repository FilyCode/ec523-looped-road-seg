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

**Measured:** job 8593120, `ru_wallclock` 1605s (~0.45 GPU-h), `maxvmem` 47.1G. Consistent with the
prediction above.

## Sanity checks (before trusting `dev_A`)

- [x] `ROADSEG_ENCODER_MODULE=roadseg.encoders.side_v3l` set for the job (qsub `-v`, job 8593120).
- [x] Cache built and keyed `dinov3_l16_1024-02b19d2521fc...` (job 8591948); `train_h0.py` reads
      `ae.cache_key()` from the redirected module, so a cache-read success implies the key matched.
- [x] `FOLD_SIZES [1280, 1242]` — consistent with the production id64 split (same scheme as the
      shipped recipe, no shard involved).

## Result (measured 2026-11-12, job 8593120)

`H0_DONE dev_A=0.4883 dev_A_mix=0.4953 ece_oof=[0.0105, 0.011] ece_dev=0.0154`

| Quantity | Predicted | Measured | Range | In range? |
|---|---:|---:|---|---|
| `dev_A` (full head) | 0.478 | **0.4883** | [0.47, 0.49] | **Yes** |

Delta vs the standing DINOv2 H0 baseline (`dev_A` 0.4646): **+0.0237**. Direction and magnitude both
match the prediction; the measured value sits toward the upper end of the registered range rather than
at the point estimate, consistent with D035's shard screen (+0.0163) understating the full-data gain
rather than overstating it. `dev_A_mix` (the H0' head trained with refiner-loss mixing) is higher
still at 0.4953 — not predicted here, kept as a descriptive secondary number only; Stage 2 trains the
refiner against the full head, not the mix head, so `dev_A_mix` does not bear on Stage 2's own
prediction.

**Stage 1 verdict: prediction confirmed.** This does not reopen the shipped recipe (KL-125's logistics
reasoning is unaffected by any H0-level result) and does not itself clear conditions (2)/(3) of D035's
switch rule (staff Q3, licence disclosure still open). It only answers KL-125's own fix-trigger
question for the H0 stage: yes, the full-data real-dev measurement reproduces D035's shard-level
direction, at a larger magnitude.

## Stage 2: full refiner + K-curve (preregistration)

`refiner_v1_v3l_s11` trained (`configs/refiner_v1.json`, unmodified, seed 11; job 8595624,
`TRAIN_DONE` first-loss 0.8135 last-loss 0.7206, `ru_wallclock` 2309s ≈ 0.64 GPU-h). This section
registers the prediction before `scripts/run_eval.py`/`scripts/step_diagnostics.py` touch dev — D009
gates evaluation, not training, so the training run above was unconstrained by this file.

### Prediction (K4 quality A, dev split)

| Quantity | Predicted | Range | Verdict |
|---|---:|---|---|
| A(4), `refiner_v1_v3l_s11` vs. standing DINOv2 main run (A(4)=0.4986) | **0.51** | **[0.495, 0.525]** | Beats the standing K4 by a modest, real margin — well short of the full H0-level gain (+0.0237) passing through linearly |

**Reasoning:** `docs/REPORT_FACTS.md` §8f (P3) shows this refiner body does not preserve y0 quality
under iteration even when the injected y0 is near-perfect: A decays from 1.0 at K1 to roughly 0.70 by
K4 (on the refiner's own Train-tile scale). Separately, essentially every refiner variant on record in
this project (the main run, E3's `cap16k4`, `w3_gridd4`, etc.) converges to a K4 quality somewhere in
the 0.49–0.52 band regardless of architecture or input tweaks — a pattern that looks more like a
training/capacity-driven plateau than a linear pass-through of first-guess quality. This run differs
from the P3 probe mechanistically (the refiner was *trained* on the richer DINOv3-L features, not
handed a frozen refiner an injected y0), so the direction of the effect is less certain than Stage 1's,
and the range reflects that.

**What would count against this prediction:** a measured A(4) at or below the standing DINOv2 main
run's 0.4986 would contradict the predicted direction entirely — i.e. a better H0 failing to carry any
advantage through K=4 steps once the refiner is retrained on it. A measured A(4) well above 0.525
(e.g. approaching 0.4883 + 0.034 ≈ 0.522 already sits near the top of the range) would suggest the H0
gain passes through more cleanly than the plateau pattern predicts, and would be worth flagging as
evidence against the "universal 0.49–0.52 plateau" reading of the cross-experiment data above.

### Sanity checks (before trusting the K-curve)

- [x] `report.json`'s `baseline` path is `/projectnb/.../rrquiroz/weights/dinov3_l16_1024/baseline_h0_v1.safetensors`
      (`baseline_sha256 843e2828...`) — confirms dev was scored against the `side_v3l` baseline, not
      the DINOv2 one. `git_dirty: false`, `git_head: 92b244b` (the Stage 2 prediction commit).
- [x] A(0) = 0.4883, exact match to Stage 1's measured `dev_A` — the staff runner returns the
      untouched first guess at K=0, so this is a direct, passing consistency check between the stages.
- [x] Prefix consistency is a structural property of the shared-core architecture (unchanged here;
      only the encoder/channel count differs) and is covered by the staff suite's generic contract
      test, which passed (`SUITE_OK`, commit 8b733c0) before this checkpoint was trained. Not
      re-verified per-checkpoint here.

### Result (measured 2026-11-12, job 8597983)

K-curve (dev, 1112 tiles, `ablation=none`): `{0: 0.4883, 1: 0.5107, 2: 0.5107, 4: 0.5068, 6: 0.5022, 8: 0.4986}`.
Stress K4: 0.5032.

| Quantity | Predicted | Measured | Range | In range? |
|---|---:|---:|---|---|
| A(4) | 0.51 | **0.5068** | [0.495, 0.525] | **Yes** |

Delta vs. the standing DINOv2 main run's A(4)=0.4986: **+0.0082**. Direction matches the prediction
(beats standing K4), but the margin is somewhat more washed-out than predicted: the point estimate of
0.51 implied a gain of +0.0114, measured gain is +0.0082 — smaller, and far under Stage 1's H0-level
gain of +0.0237. The K-curve shape (early peak at K1-2, gradual decay to K8) matches the main run's
own qualitative pattern.

**Caveat — single seed.** This project's own standard is a 3-seed check (D014), and +0.0082 is the
same order of magnitude as single-seed noise documented elsewhere in this project (`experiments/
E3_cap_x_steps_rocio.md`'s single-term seed-sensitivity check: swapping only the main-run seed moved a
comparably-sized ~0.004-0.008 effect past its own value, including across the zero boundary).
**This result should not be read as a confirmed win over the standing recipe until seeds 12/13 are run
and the margin is checked against a measured seed spread**, the same discipline D035 applied to the
H0-level arms.

**Stage 2 verdict (seed 11 only): prediction confirmed (point estimate close, direction and magnitude
both in range), but not yet a statistically supported claim.** Still does not reopen the shipped
recipe or clear D035's switch-rule conditions (2)/(3).

## Three-seed replication (2026-11-12, jobs 8598467/8598468 train, 8598705/8598707 eval)

Per D014/D035's own standard, seeds 12 and 13 were trained (`refiner_v1_v3l_s12`,
`refiner_v1_v3l_s13`, same `configs/refiner_v1.json`, only `--seed` differs) and evaluated on dev,
identically to seed 11, to check whether the single-seed +0.0082 margin is a real effect or seed noise.

| seed | A(0) | A(1) | A(2) | A(4) | A(6) | A(8) | A(4) vs main (0.4986) |
|---|---:|---:|---:|---:|---:|---:|---:|
| s11 | 0.4883 | 0.5107 | 0.5107 | 0.5068 | 0.5022 | 0.4986 | +0.0082 |
| s12 | 0.4883 | 0.5114 | 0.5118 | 0.5081 | 0.5037 | 0.5014 | +0.0095 |
| s13 | 0.4883 | 0.5156 | 0.5142 | 0.5105 | 0.5038 | 0.4975 | +0.0119 |
| **mean** | 0.4883 | 0.5126 | 0.5122 | **0.5085** | 0.5032 | 0.4992 | **+0.0099** |

Own spread (max − min of the 3 seeds' A(4)): **0.0037**.

### Verdict

**Positive on 3 of 3 seeds, each individual delta (+0.0082 to +0.0119) exceeding the arm's own
spread (0.0037).** This is the same sign-consistency-plus-spread-comparison standard D035 required for
the H0-level arms before treating a result as more than single-seed noise, applied here at the
full-refiner K4 level. The earlier single-seed caveat is resolved: this is now a real, repeatable
effect across independent training runs, not noise from one lucky seed.

**What this does and does not establish:**
- It confirms, at the full-refiner level and with replication, what Stage 1 and the single-seed Stage
  2 result suggested: DINOv3-L/16 carries a modest but consistent K4 quality advantage over the
  shipped DINOv2-B/14 recipe, after both the H0 and the refiner are retrained on it.
- It does **not** reopen the shipped recipe. KL-125's reasoning for staying on DINOv2 this wave is
  logistics-driven (new cache, screen, CV) and explicitly independent of any arm's score — the same
  non-reopening logic D035 already applied when E-v3L passed the H0-level switch bar.
- It does **not** clear D035's switch-rule conditions (2)/(3): staff Q3 (DINOv3 licence, multi-layer
  features) is still unasked, and the Meta "other" licence still needs disclosure before any shipping
  decision.
- The washout pattern holds up under replication too: mean K4 gain (+0.0099) is well under Stage 1's
  H0-level gain (+0.0237) — consistent, across all three seeds, with the refiner not passing through
  the full first-guess advantage.
