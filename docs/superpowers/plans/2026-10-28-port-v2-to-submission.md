# Port the wave-2 recipe into `cli/submission/` (plan, 2026-10-28; closes KL-100)

Status: Done 2026-11-02 (24f4994, merge 5054c83); bit-exact job 8396638 pending.
Original status: DRAFT. Start only after the midway hand-in (Nov 2): until then `cli/submission/` is the midway model
(refiner v1, `docs/REPORT_FACTS.md` §8d) and stays unchanged. Recipe input: the wave-2 verdicts
(`docs/SCREEN_RESULTS.md` §3, D018 amendment 2).

## 1. What has to move

- The staff loader calls `build_refiner(feature_channels)` (`cli/submission/model.py`) with no config, and the
  staff source hash covers only `cli/submission/`. A v2 recipe is built today by `roadseg.v2.build_v2(fc, model,
  opts)` from a training config, outside that directory (KL-100).
- Only inference parts move. Training-only signals (y0 noise, progress loss, edge loss, orientation head) change
  the weights, not the model: the EMA checkpoint holds no auxiliary-head keys (checked on
  `v2s_kitchen_s11/refiner_ema.safetensors`: top-level keys core, fproj, gate, global_tokens, readout, smooth,
  ytok).
- Code to move: from `roadseg/v2.py` only the classes the frozen recipe uses (for kitchen: `V2Options`,
  `_MixFFN`, `_LocalMix`, `V2Block`, `V2Core`, `V2Refiner`; not `_ConvexReadout`, `_TwoStageReadout` or the axial
  path unless the recipe keeps them).

## 2. Design

- New file `cli/submission/v2.py` with those classes; `roadseg/v2.py` imports them from there instead of
  defining them (one copy of the code; the screen keeps working).
- `build_refiner(feature_channels)` returns `V2Refiner(feature_channels, **RECIPE)`, where `RECIPE` is a
  module-level constant in `cli/submission/model.py`, copied from the winning arm's config (`model` and `v2`
  keys) and checked against it by a test.
- Unused options are dropped from the shipped file (lean submission; everyone must be able to explain every
  line, handout).

## 3. Tasks (each test-first)

1. Move the classes; `roadseg/v2.py` re-imports. Test: every screen arm still builds with identical state-dict
   keys and shapes, and `V2Refiner()` with defaults equals `LoopRefiner` (the existing bit-identity tests).
2. `build_refiner` with `RECIPE`. Test: `RECIPE` equals the winner config's model/v2 keys; the winner's
   `refiner_ema.safetensors` loads with `strict=True`.
3. Bit-identity: for 4 dev tiles at K 1, 2, 4, logits from `build_refiner` equal those from
   `roadseg.v2.build_v2` with the same weights (max abs diff 0).
4. Staff suite (`cd cli && python -m unittest discover -s tests`) and our suite, in a job.
5. Full dev re-evaluation through the staff runner with `scripts/run_eval.py` (default `looped` variant, i.e.
   the staff loader path): the score equals the winner's `report.json` score; record the new
   `submission_source_sha256`.
6. Holdout once, winner vs v1 (D003, D018 amendment), then hand-in packaging as in §8d (weights copied to
   `cli/submission/model.safetensors`, not in git).

## 4. Risks

- A recipe with `readout` other than linear needs its readout class moved too (task 1 scope grows).
- Bit-identity can fail on GPU nondeterminism; then compare on CPU for task 3 and on GPU only by score (task 5).
- Encoder switch (D002) before the final: retrain first, port after; the port code is unchanged.
