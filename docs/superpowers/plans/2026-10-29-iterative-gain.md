# Iterative gain: implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Measure how far the setup can go (ceiling probes), then test two loop redesigns (step roles, denoising)
on the edge-loss base B, judged by pooled controls, with the K-curve shape reported.

**Architecture:** Everything is a config arm of the existing screen machinery:

- `scripts/screen.py` gets an "ig" arm table on base B = `WAVE2["k_nogate"]`;
- `roadseg/train.py` and `roadseg/signals.py` get two training-only signals, `step_roles` and `denoise`;
- `scripts/step_diagnostics.py` gets two evaluation-only probes, `trainfit` and `oracle`;
- `scripts/screen_table.py` reuses the wave-3 pooled-control verdicts for a new §5, with K-curve columns.

No change to `cli/`. No inference-path change: both signals are training-only, so the port is the existing
LocalRefiner path.

**Tech Stack:** Python 3, PyTorch, the repo env at `/projectnb/ec523kb/students/phitro/envs/ec523-roadseg/bin/python`
(`$PY`), pytest, SGE.

**Spec:** `docs/superpowers/specs/2026-10-29-iterative-gain-design.md` (APPROVED 2026-10-29).

## Global Constraints

- Base B = `WAVE2["k_nogate"]`, i.e. k_final + edge loss (edge_w 30). Its runs `v2s_k_nogate_s{11,12,13}` exist and
  are the reference. B is not retrained.
- No step counter and no step-index input to the model (owner ruling; `CLAUDE.md` contract). Both new signals are
  training-only: with them off, the training loss must stay bit-identical to before (pin tests).
- Judging: the D021 rules, unchanged, with controls = B s11–13 + `ig_placebo_draw` + `ig_placebo_param` s11–13
  (n = 9). The K-curve columns are report-only. Pre-registered in DECISIONS (D022) before any ig eval (D009).
- Runs are named `v2s_<arm>_s<seed>`. Configs are written by `screen.py make-configs`. The caller owns every
  qsub; jobs run from a pinned worktree, and no commits go into a tree a job reads.
- `qsub -v` splits on commas: lists go colon-separated.
- Seed 523 is the staff stress seed and is never used (`paths.assert_not_staff_seed`).
- Dev only. Holdout is refused by every probe (as `refuse_holdout`).
- Queue order: wave-3 r2 first, unless the owner says otherwise. ig runs use `-tc` so that wave 3 plus ig use at
  most 6 GPUs.

## Calibration

- **Vision context:** this plan serves the refiner-loop layer only. Inside the frozen-encoder setup (DINOv2-B/14,
  our H0; D002) it aims for a higher dev score and a K-curve that does not fall to K8. It is not responsible for:
  - the encoder choice (Nov 2);
  - the Train + Dev final model;
  - stacking the wave-3 passers (wave 4);
  - the 80% owner target. Phase 0 measures how far the setup can go; this plan does not promise it.
- **Realistic target:** at most one or two arms pass D021 against the pooled controls (m − C > 0.25). UNMEASURED,
  based on the precedent that single changes moved the s11 score by at most about +0.6 (wave 3 r1, gridd4 51.36 vs
  k_final s11 50.75). The K-curve stays monotone to K8 (B does this on 3/3 seeds; quality K4 → K8 s11 .5097 → .5118,
  s12 .5047 → .5055, s13 .5081 → .5136, `v2s_k_nogate_s1*/eval_dev/eval_k*.json`). The share of the gain at K1
  falls below the current 80% (k_final s11). Reaching the owner's 40–60% band is UNMEASURED and not assumed.
- **General limits vs ours:** no field-wide limit is claimed; every limit below is OURS until P1/P2 measure it.
  - Features at 1/16 resolution: ours (encoder choice, D002).
  - The boundary metric: a property of the staff metric (`cli/metrics.py`, 3 px bands; our synthetic check found a
    1 px shift costs 0.24 BIoU, `docs/IMPROVEMENT_IDEAS.md` §2), not of the field.
  - The readout decode side: not the limit (KL-053, PCA upper bound only).
  - Road IoU near 0.65–0.70 for strong published models is a recollection, uncited, and NOT used as a limit.
- **Standard:** SegRefiner (https://arxiv.org/abs/2312.12425, Table 5a as summarised by our research pass in
  `docs/IMPROVEMENT_IDEAS.md` §1): naive feedback ≈ one pass, while a stochastic refinement process improves over
  steps. That is the bar the denoise arm borrows. Numbers in that table were not re-read for this plan:
  UNVERIFIED.
- **Does the standard already do this?** SegRefiner is a separate model that takes the RGB image and a coarse mask,
  with a known diffusion step index. It cannot be used as-is under our contract: no RGB input, no step index, one
  shared core. Only its training principle (learn to undo graded damage) is borrowed. The progress loss (Bansal
  2022) and y0 noise already in the recipe are partial versions of the same idea.
- **Thresholds:**
  - margin 0.25: dataset-specific (D018, from base seed spread);
  - ROLES and DENOISE constants: declared single untuned choices, dataset-specific, recorded in D022;
  - n = 9 controls: a design constant (D021).

## Review Focus

1. **A tile with no road pixel**, in `corrupt_mask` and in the oracle probe. Expected: no crash. `corrupt_mask`
   only adds false segments; oracle injects an all-background y. Test in Tasks 2 and 4.
2. **Ignore pixels** (label 0) in `trainfit` and `oracle`. Expected: scored by the staff `image_counts`, which
   ignores them; the oracle treats them as background in the injected y. Test in Task 2.
3. **`step_roles` list shorter than the unrolled K** (K6 schedule, progress chains). Expected: steps past the list
   use its last entry. Test in Task 3.
4. **`denoise` together with grad_accum, progress and grid flips.** Expected: the denoise term is built after the
   flips, on the same flipped labels, and is scaled per micro-batch like progress. Test in Task 4.
5. **A run of an ig arm is missing or unreadable** at render time. Expected: verdict INCOMPLETE and K-curve cells
   UNKNOWN, never 0. Test in Task 5.

---

### Task 1: ig arm table, P2 one-shot probe arm, D022 pre-registration

**Files:**
- Modify: `scripts/screen.py`: after `WAVE3, KINDS3 = build_wave3(W3_REF)`; `ALL_ARMS` / `ALL_KINDS`; `_wave_arms`;
  every `--wave` option in `main`.
- Modify: `DECISIONS.md`: append D022.
- Test: `tests/test_screen.py`.

**Interfaces:**
- Produces:
  - `screen.IG_REF = "k_nogate"`;
  - `screen.IG: dict[str, dict]` and `screen.KINDS_IG: dict[str, str]`;
  - `_wave_arms("ig")`;
  - CLI `--wave` accepts `1`, `2`, `3`, `ig` (a string parsed by one helper, `_wave_arg`).
- Arms in `IG`, each `_merge(WAVE2[IG_REF], change)`:
  - `ig_placebo_draw` = `{"placebo_draw": True}`, kind `placebo`;
  - `ig_placebo_param` = `{"v2": {"placebo_param": True}}`, kind `placebo`;
  - `ig_roles` = `{"step_roles": ROLES}`, kind `addition` (`ROLES` defined in Task 3; until then this arm is added
    in Task 3);
  - `ig_denoise` = `{"denoise": DENOISE}`, kind `addition` (added in Task 4);
  - `ig_oneshot_big` = `{"model": {"d": 256, "heads": 8, "depth": 6, "n_global": 16}, "v2": {"axial": True},
    "step_weights": [1.0], "p_k6": 0.0}` with `progress` removed (`_without`), kind `probe`.

- [ ] **Step 1: Write the failing tests** in `tests/test_screen.py`:
  - `test_ig_arms_are_base_plus_one_change`: for each ig arm except `ig_oneshot_big`, the config minus its change
    key equals `make_config("k_nogate")`; `"edge_w" in IG["ig_placebo_draw"]` and `"gate" not in` its `v2`.
  - `test_ig_oneshot_big_trains_one_step`: `make_config("ig_oneshot_big")["step_weights"] == [1.0]`,
    `["p_k6"] == 0.0`, `"progress" not in` it.
  - `test_wave_arg_ig`: `main(["list-arms", "--wave", "ig"])` prints exactly the `IG` keys; `--wave 4` exits with
    an argparse error.
  - `test_promote_ig_threshold`: on fake runs, `promote(runs, wave="ig")` uses mean(k_nogate s11–13) − margin;
    kinds placebo and probe are always promoted (`probe` added to `RULE_KINDS`).
- [ ] **Step 2: Run** `$PY -m pytest tests/test_screen.py -q`. Expected: the 4 new tests FAIL.
- [ ] **Step 3: Implement** the table, `_wave_arg` and the `promote` reference lookup by wave: `{3: W3_REF,
  "ig": IG_REF}`.
- [ ] **Step 4: Run** `$PY -m pytest tests/test_screen.py -q`. Expected: all pass.
- [ ] **Step 5: Append D022 to DECISIONS.md** (the design approval covers it).
  - What: §5.4 of the spec, verbatim rules: controls, n = 9, the D021 thresholds, K-curve columns report-only.
  - Why: KL-104.
  - Alternatives: seed-paired d vs B.
  - Best practice: Bouthillier et al. 2021, as D014.
  - Revisit: if the encoder switches.
- [ ] **Step 6: Commit** `scripts/screen.py tests/test_screen.py DECISIONS.md`: "screen: ig arm table on the edge-loss
  base, one-shot probe arm; D022".

### Task 2: ceiling probes P1 (trainfit) and P3 (oracle)

**Files:**
- Modify: `scripts/step_diagnostics.py`: new subcommands next to `perturb`; module docstring.
- Modify: `scripts/qsub/step_diagnostics.qsub`: `MODE=trainfit|oracle`.
- Test: `tests/test_step_diagnostics.py`.

**Interfaces:**
- Consumes: `step_masks`, `_staff_counts`, `_quality`, `refuse_holdout`; `train.TileSet`, `train.oof_y0`; the
  fold-head loading in `scripts/train_refiner.py:main` (factor it into
  `roadseg.train.load_fold_heads(device) -> list[H0Head]` and call it from both places).
- Produces:
  - `oracle_masks(model, f, y0, road, inject_at: int, ks) -> dict[int, Tensor]`: steps 1..inject_at−1 run
    normally. The y fed to step `inject_at` is replaced by `4 * (2 * road - 1)`, and the state is not reset.
    Masks are returned for every k in ks with k ≥ inject_at.
  - `run_trainfit(run_dir, limit, ks, device) -> dict` and `run_oracle(run_dir, manifest, inject_ats, ks, limit,
    device) -> dict`, both with `git_state()` and the same `A` layout as `run_perturb`.

- [ ] **Step 1: Write the failing tests** (CPU, with the tiny fake model and fake tiles already used by
  `test_step_diagnostics.py`):
  - `test_oracle_identity_model_keeps_gt`: a model whose step returns its input y → A = 1.0 at every k ≥ inject_at.
  - `test_oracle_no_road_tile`: a road-free label → no exception; the injected y is all −4.
  - `test_oracle_ignore_pixels_not_scored`: label 0 pixels change neither count.
  - `test_trainfit_uses_oof_y0`: with fold heads that return constants +1 / −1, a fold-0 tile gets the fold-1 head's
    y0.
  - `test_trainfit_refuses_stress`: TileSet is built with `stress_root=None`, `stress_fraction=0.0`, and no
    flip/rot cache.
- [ ] **Step 2: Run** `$PY -m pytest tests/test_step_diagnostics.py -q`. Expected: the new tests FAIL.
- [ ] **Step 3: Implement.**
  - trainfit tiles: the first `limit` (default 600) id-sorted Train tiles from `splits/roadseg_v1.csv`.
  - Labels: TileSet's raw mask, label 3 = road, 0 = ignore.
  - K: `--ks` default 1,2,4,8, plus K0 (y0 ≥ 0).
  - oracle: dev manifest, `--inject-at` default 1,2,4.
  - qsub: `MODE=trainfit RUN=…` and `MODE=oracle RUN=…`, 1 L40S each, colon-separated lists.
- [ ] **Step 4: Run** the test file (pass), then `$PY -m ruff check scripts/step_diagnostics.py roadseg/train.py`
  (clean).
- [ ] **Step 5: Commit**: "step_diagnostics: trainfit (P1) and oracle (P3) ceiling probes".

### Task 3: R-roles, the training signal `step_roles`

**Files:**
- Modify: `roadseg/train.py`: `unroll_loss` (the weighted-step block); `check_signals`; the signal key list near
  line 25; `_SIGNAL_KEYS`, near line 50.
- Modify: `roadseg/losses.py`: `step_loss` gets no change; roles scale its three terms through `w`.
- Modify: `scripts/screen.py`: `ROLES` and the `ig_roles` arm.
- Test: `tests/test_wave3_signals.py`.

**Interfaces:**
- Produces: config key `step_roles = [{"area": a, "conn": c, "edge": e}, …]`, one entry per unrolled step; step i
  uses entry `min(i, len - 1)`. In the weighted-step block of `unroll_loss`:
  - the step term becomes `step_loss(y, gt, valid, iters, (loss_w[0]*a, loss_w[1]*a, loss_w[2]*c))`;
  - plus `c * skel_w_roles * skel_recall_loss`, with `skel_w_roles = cfg["step_roles_skel_w"]`, default 0.5;
  - the edge term is multiplied by `e`.
  - The progress loss is unchanged.
- `ROLES` (pinned values; the spec leaves them to the builder, record them in D022):
  - step 1: `{"area": 1.0, "conn": 0.25, "edge": 0.25}`;
  - steps 2–3: `{"area": 0.25, "conn": 1.0, "edge": 0.25}`;
  - step 4 and later: `{"area": 0.25, "conn": 0.25, "edge": 1.0}`.

- [ ] **Step 1: Write the failing tests:**
  - `test_step_roles_off_is_bit_identical`: the pinned pre-change `unroll_loss` values (the existing pin fixture
    from 7a9b235) are unchanged with no `step_roles` key.
  - `test_step_roles_all_ones_equals_off_plus_skel`: roles of all 1.0 with `step_roles_skel_w` 0 → equal to off.
  - `test_step_roles_short_list_reuses_last`: a 6-step weight list with a 2-entry role list → steps 3–6 use entry 2
    (check through `parts`).
  - `test_check_signals_rejects_bad_roles`: a missing key, a negative value or an empty list → ValueError.
- [ ] **Step 2: Run** `$PY -m pytest tests/test_wave3_signals.py -q`. Expected: the new tests FAIL.
- [ ] **Step 3: Implement**, and add `ig_roles` to `IG` with kind `addition`.
- [ ] **Step 4: Run** `$PY -m pytest tests/test_wave3_signals.py tests/test_train.py tests/test_screen.py -q`. Expected:
  pass.
- [ ] **Step 5: Commit**: "train: step_roles (R-roles, training only); ig_roles arm".

### Task 4: R-denoise, nested mask corruption and the `denoise` loss

**Files:**
- Modify: `roadseg/signals.py`: new `corrupt_mask`.
- Modify: `roadseg/train.py`: new `denoise_loss`; wired in `forward_backward` like progress (separate backward per
  micro-batch); `check_signals`; signal key lists.
- Modify: `scripts/screen.py`: `DENOISE` and the `ig_denoise` arm.
- Test: `tests/test_wave3_signals.py`.

**Interfaces:**
- Produces:
  - `signals.corrupt_mask(gt: Tensor[B,1,H,W] {0,1}, gen, level: float | Tensor[B]) -> (logits Tensor[B,1,H,W],
    mask Tensor[B,1,H,W] bool)`. It is nested: the elements of a sample are drawn once from `gen`, each with a
    threshold u ~ U(0,1), and element j is active iff u_j < level. Elements:
    - up to 6 erasures of road pieces (`_road_pieces` machinery, one piece set per element);
    - up to 6 false segments (`_segment`);
    - one boundary shift of radius `round(4 * level)` px, erode or dilate (sign drawn once);
    - logit noise `2 * level * N(0,1)` (one field per sample, scaled by level).
    `mask` is the damaged binary mask without the noise. `logits = 4 * (2 * mask - 1) + noise`. At level 0,
    mask == gt and logits == `4 * (2 * gt - 1)`.
  - `train.denoise_loss(model, f, gt, valid, iters, loss_w, gen, levels: int = 2, delta: float = 1/3) -> Tensor`:
    - draw s ~ U(delta, 1] per sample;
    - `state = model.initialize(f, logits_s)`, `y = logits_s`;
    - for j in 1..levels: `state, y = model.step(f, state, y)`; target_j = `corrupt_mask(gt, same draws, max(s - j *
      delta, 0)).mask`; the loss term is `step_loss(y, target_j, valid, iters, loss_w)`;
    - return the mean over j.
    The "same draws" requirement means `corrupt_mask` takes a pre-drawn element spec. Split it into
    `draw_corruption(gt, gen) -> spec` and `apply_corruption(gt, spec, level)`.
- Config `denoise = {"beta": 0.5, "levels": 2, "delta": 0.3333}` (= `DENOISE`). The total is
  `(1 - beta) * L_rest + beta * L_denoise`, applied like progress's alpha. With progress also on, the weights are
  `(1 - alpha - beta)`, `alpha`, `beta`; check_signals requires alpha + beta < 1.

- [ ] **Step 1: Write the failing tests:**
  - `test_corruption_nested`: for random levels a < b from one spec, the elements active at a are a subset of
    those at b, and the damaged pixels at a ⊆ the damaged pixels at b, ignoring the boundary shift, which is
    monotone in radius.
  - `test_corruption_level0_is_gt`: level 0 → mask == gt, and logits == 4·(2·gt−1) exactly.
  - `test_corruption_no_road_tile`: an all-zero gt → no crash; damage = false segments only.
  - `test_corruption_deterministic`: the same gen seed → identical spec and output.
  - `test_denoise_off_is_bit_identical`: the pinned `unroll_loss` / `forward_backward` values are unchanged without
    `denoise`.
  - `test_denoise_with_gridflip_and_grad_accum`: with `grid_flip` p = 1 and grad_accum 2, the denoise targets are
    built from the flipped labels (check through a spy on `draw_corruption`'s gt argument), and the gradient equals
    the sum of the micro-batch backward passes (as the existing progress test).
  - `test_check_signals_rejects_alpha_plus_beta`: alpha + beta ≥ 1 → ValueError.
- [ ] **Step 2: Run** `$PY -m pytest tests/test_wave3_signals.py -q`. Expected: the new tests FAIL.
- [ ] **Step 3: Implement**, and add `ig_denoise` to `IG` with kind `addition`.
- [ ] **Step 4: Run** `$PY -m pytest tests/test_wave3_signals.py tests/test_train.py tests/test_signals.py
  tests/test_screen.py -q`. Expected: pass.
- [ ] **Step 5: Commit**: "signals/train: nested mask corruption and denoise loss (R-denoise, training only);
  ig_denoise arm".

### Task 4b: combined augmentation arm `ig_augall` (owner ruling 2026-10-30)

**Files:**
- Modify: `roadseg/train.py`: `check_signals` (the flip_cache / rot_cache exclusion) and `TileSet.__getitem__`.
- Modify: `scripts/screen.py`: the `ig_augall` arm.
- Test: `tests/test_wave3_signals.py`.

**Interfaces:**
- Produces config key `aug_cache = {"p": float}`. With prob p, a sample is drawn uniformly from all re-encoded
  variants (`sorted(FLIP_VARIANTS | ROT_VARIANTS)`), with labels through the same `signals.dihedral`. It is
  mutually exclusive with flip_cache and rot_cache: check_signals refuses `aug_cache` together with either.
  `fit` sets `TileSet.aug_p` the way it sets `flip_p`.
- `ig_augall` = `{"grid_flip": {"p": 0.5, "group": "d4"}, "aug_cache": {"p": 0.5}, "stress_fraction": 0.4}`, kind
  `addition`.

- [ ] **Step 1: Write the failing tests:**
  - `test_aug_cache_draws_all_variants`: over 400 indices with p = 1, every one of the 5 variants appears, and
    labels equal `dihedral(label, AUG_VARIANTS[v])`.
  - `test_aug_cache_off_is_bit_identical`: without the key, the TileSet item sequence is unchanged; this pins
    the rng draw order.
  - `test_check_signals_refuses_aug_with_flip_or_rot`.
- [ ] **Step 2: Run** the tests; they FAIL. **Step 3: Implement.** **Step 4: Run** `$PY -m pytest
  tests/test_wave3_signals.py tests/test_train.py tests/test_screen.py -q`; they pass.
- [ ] **Step 5: Commit**: "train: aug_cache draws from all re-encoded variants; ig_augall arm".

### Task 5: screen_table §5 (ig verdicts and K-curve columns)

**Files:**
- Modify: `scripts/screen_table.py`:
  - generalise `build_wave3(runs, margin)` into `build_pooled(runs, margin, ref, arms_kinds, placebos)`;
    `build_wave3` becomes a thin call to it;
  - new `ig_section`;
  - `render` appends it.
- Test: `tests/test_screen_table.py`.

**Interfaces:**
- Consumes: `screen.IG_REF`, `screen.KINDS_IG`, `verdict_wave3` (kind `probe` → new `Wave3Verdict.PROBE`, "probe:
  no verdict").
- Produces: `kcurve(runs, arm, seed) -> {"A": {k: float | UNKNOWN for k in (0, 1, 2, 4, 8)}, "monotone": bool |
  UNKNOWN, "share_k1": float | UNKNOWN, "k8_minus_k4": float | UNKNOWN}`:
  - read from `v2s_<arm>_s<seed>/eval_dev/eval_k{k}.json["overall"]["quality"]`;
  - `share_k1 = (A1 − A0) / (A4 − A0)`, UNKNOWN if A4 ≤ A0;
  - `monotone = A1 ≤ A2 ≤ A4 ≤ A8`.

- [ ] **Step 1: Write the failing tests:**
  - `test_wave3_rows_unchanged_after_refactor`: on the existing wave-3 fixture, `build_wave3` output is equal
    before and after.
  - `test_kcurve_values`: a fake run with A = .465/.50/.51/.52/.53 → share_k1 = 0.636 (to 3 decimals),
    monotone True, k8_minus_k4 = .01.
  - `test_kcurve_missing_k8_unknown`: no eval_k8.json → `monotone` and `k8_minus_k4` are UNKNOWN; the rendered cell
    is "?", never 0.
  - `test_ig_missing_run_incomplete`: a missing `v2s_ig_roles_s12` → verdict INCOMPLETE.
  - `test_ig_controls_are_k_nogate_plus_placebos`: n_C = 9 and the mean equals the hand-computed mean of the 9
    fixture scores.
- [ ] **Step 2: Run** `$PY -m pytest tests/test_screen_table.py -q`. Expected: the new tests FAIL.
- [ ] **Step 3: Implement.** §5 table columns:
  - arm, kind, seeds, score per seed, m, s, SE, m − C, verdict;
  - A0/A1/A2/A4/A8 (mean over seeds);
  - monotone (n of 3 seeds), share_k1 (mean), K8 − K4 (mean);
  - for kind probe, A1 is the cell to read.
- [ ] **Step 4: Run** the whole suite as a job (caller: `scripts/qsub` suite pattern used for 8339026). Expected:
  all pass, ruff clean.
- [ ] **Step 5: Commit**: "screen_table: §5 iterative-gain verdicts with K-curve columns".

### Task 6: smoke and launch (caller-owned jobs)

- [ ] **Step 1:** Pin a worktree at the Task-5 commit (`worktrees/ig-<sha>`). Run `screen.py make-configs --wave
  ig`; expect 6 configs.
- [ ] **Step 2: Probes now.** These need only Task 2 and existing checkpoints.
  - `MODE=trainfit RUN=v2s_k_nogate_s11` and `RUN=v2s_k_final_s11`;
  - `MODE=oracle RUN=v2s_k_nogate_s11` and `RUN=v2s_k_final_s11`;
  - outputs go to `$TEAM/runs/analysis_<date>/`;
  - artifact check: the JSON exists with mtime after submit, and the K1/K2/K4/K8 values of the trainfit dev
    comparison come from `eval_k*.json`.
- [ ] **Step 3: Smoke** `ARMS=ig_roles:ig_denoise:ig_augall:ig_oneshot_big SKIP_M5=1 qsub -V scripts/qsub/screen_smoke.qsub`.
  Expected: SMOKE_OK for 4 of 4, with the probe peak under 40 GiB.
- [ ] **Step 4: Launch** seeds 11–13 for ig_placebo_draw, ig_placebo_param, ig_roles, ig_denoise, ig_augall (15 runs), and
  ig_oneshot_big s11 only. Manifest `manifest_ig.tsv`; `qsub -t 1-16 -tc <6 − running wave-3 tasks>`. This runs
  after the wave-3 r2 submission, unless the owner says otherwise.
- [ ] **Step 5: Render** §5 when complete. Report the probes and the §5 table to the owner; numbers are quoted with
  n, column and artifact.
- [ ] **Step 6: Record** KL rows:
  - P2 is a probe, not a submission (it breaks the loop rule);
  - R-mono's hinge arm is not built, because B rises to K8 on 3/3 seeds (spec §9; k_nogate quality K4 → K8 s11
    .5097 → .5118, s12 .5047 → .5055, s13 .5081 → .5136);
  - the denoise and role constants are untuned single choices.

## Not in this plan (spec items deferred, by condition)

- Final model on Train + Dev (owner ruling 2026-10-30): after wave 4 freezes the recipe; its own plan (H0 folds
  and refiner retrained on 3634 tiles, one holdout check against the Train-only model).

- R-mono hinge / K-to-8 arm: spec §9 condition not met (B rises to K8 on 3/3). Revisit if a redesign arm falls at
  K8.
- A step-counter variant: only if staff allow it (email draft `$TEAM/staff_question_2026-10-29.md`).
- Rerun on another encoder: after the Nov 2 decision, for the winners only.
- Stacking wave-3 passers onto B: wave 4.
