Status: Archived 2026-11-02: partly done, superseded by docs/superpowers/plans/2026-11-02-wave4.md (Tasks 1b, 3, 4, 4b, 5, 6 not built, see Outcome below). Spec: docs/history/specs/2026-10-29-iterative-gain-design.md.

# Iterative gain: implementation plan

**Outcome (2026-10-31).** Tasks 1a, 2 and 2-run are done (D022, 57c56be; probes in
`$TEAM/runs/analysis_2026-10-30/`). Gate G1 read branches (a) and (d): Train A4 − dev A4 is 0.14–0.17 on seed 11
(Train .646 k_noedge, .681 k_nogate vs dev .510), far above 0.03; injected ground truth decays to A .698 / .692 at
K4 on both bases. The owner then chose to skip Task 3 (roles), and D023 stopped refiner architecture screening,
so Tasks 1b, 3, 4, 4b, 5 and 6 are not built. The work moves to
`docs/superpowers/specs/2026-10-31-data-h0-encoder-design.md` (first guess, region folds, encoder A/B).

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Revision 2 (2026-10-30), after the plan-critique wave.** Findings files:
`architect-setup-overlapping-claude-copilot-useage/.superpowers/findings/2026-10-30/ec523-ig-plan-{inventory,lean,critic,domain,pragmatism}.md`.
Owner rulings 2026-10-30 (interactive):
- **OD1 base:** run the arms on both bases as a paired check, B = `k_nogate` and N = `k_noedge`.
- **OD2 encoder:** the team sends the staff email; no encoder work in this plan.
- **OD3 gating:** probes first, then decide. Tasks 3 and 4 are built only if gate G1 says so.
- **OD4 K-curve shape:** report only; arms are judged on score.

**Goal:** Measure how far the setup can go (ceiling probes), then, only where gate G1 allows, test loop redesigns
and one augmentation arm on two bases, judged by pooled controls, with the K-curve shape reported.

**Architecture:** Everything is a config arm of the existing screen machinery:

- `scripts/step_diagnostics.py` gets two evaluation-only probes, `trainfit` (P1) and `gt_injection` (P3, a
  stability probe);
- `scripts/screen.py` gets an "ig" arm table on two bases;
- `roadseg/train.py` gets `aug_cache` (or a relaxed cache exclusion), and, if gated in, `step_roles` / `denoise`;
- `scripts/screen_table.py` reuses `load_run` and a parameterised `build_wave3` for a new §5.

No change to `cli/`. No inference-path change: every signal is training-only, so the port is the existing
LocalRefiner path.

**Tech Stack:** Python 3, PyTorch, the repo env at `/projectnb/ec523kb/students/phitro/envs/ec523-roadseg/bin/python`
(`$PY`), pytest, SGE.

**Spec:** `docs/history/specs/2026-10-29-iterative-gain-design.md` (APPROVED 2026-10-29). Where this revision
and the spec disagree, this revision holds (owner rulings above).

## Global Constraints

- Two bases (OD1). B = `WAVE2["k_nogate"]` (k_final + edge loss, edge_w 30); N = `WAVE2["k_noedge"]`
  (`scripts/screen.py:159`). Their runs `v2s_k_nogate_s{11,12,13}` and `v2s_k_noedge_s{11,12,13}` exist and are
  the references. Neither is retrained.
- Arm names: `ig_<x>` on B, `ign_<x>` on N. Each arm is `_merge(WAVE2[base], change)`.
- No step counter and no step-index input to the model (owner ruling; `CLAUDE.md` contract). Every new signal is
  training-only: with it off, the training loss must stay bit-identical to before (pin tests).
- Judging: the D021 rules, unchanged, per base. Controls for base X = X s11–13 + its two placebos s11–13 (n = 9).
  An arm is judged only against its own base's pool. The K-curve columns are report-only (OD4). Pre-registered in
  DECISIONS (D022) before any ig eval (D009).
- Runs are named `v2s_<arm>_s<seed>`. Configs are written by `screen.py make-configs`. The caller owns every
  qsub; jobs run from a pinned worktree, and no commits go into a tree a job reads.
- `qsub -v` splits on commas, so lists passed through `-v` go colon-separated. `screen_smoke.qsub` is called
  with `-V` and passes `$ARMS` unchanged to `screen.py`, which splits on commas (`scripts/screen.py:506`): its
  `ARMS` are comma-separated.
- Seed 523 is the staff stress seed and is never used (`paths.assert_not_staff_seed`).
- Dev only for scoring. Holdout is refused by every probe (as `refuse_holdout`). P1 reads Train tiles, never
  holdout.
- Queue order: wave-3 r2 (array 8356228) first. ig runs use `-tc` so that wave 3 plus ig use at most 6 GPUs.

## Calibration

- **Vision context:** this plan serves the refiner-loop layer only, inside the frozen-encoder setup (DINOv2-B/14,
  our H0; D002). It is not responsible for:
  - the encoder choice or an RGB edge branch (OD2; staff email `$TEAM/staff_question_2026-10-29.md`);
  - the Train + Dev final model;
  - stacking the wave-3 passers (wave 4);
  - the owner's 80% target.
- **What limits the score, measured:**
  - **Token-resolution ceiling (D1).** A predictor that knows the exact road fraction of every 16-px token,
    decoded bilinearly, scores A = 0.8097 (IoU .9086, clDice .8786, BIoU .4593) on all 1112 dev tiles; a 2-px
    dilation of the ground truth scores A = 0.7847 (BIoU .1999). Staff metric code, job 8356570,
    `$TEAM/probes/ceil_token_full.txt` (script `$TEAM/probes/ceil_token.py`). So the 1/16 feature grid allows about
    81, not 51: our gap is not the grid.
  - **Our errors are at token scale (domain D7).** Pooling B's own K4/K8 masks to 16-px blocks and back leaves IoU
    unchanged and BIoU within .009 (120 dev tiles, B s11; `$TEAM/probes/predpool.py`; UNVERIFIED by the
    controller, n = 1 run). BIoU ≈ .08 comes from wrong roads and widths off by ≥ 2 px, not from sub-pixel edges.
  - **The loop adds computation, not information.** y0 = H0(f), so every step is a function of the frozen
    features. Bigger refiners did not help on s11: `w3_big` 50.658, `w3_d256` 50.598 vs k_final s11 50.749
    (`v2s_*_s11/eval_dev/report.json` `score`, n = 1 each).
  - **Base scores (OD1 evidence):** mean dev `score` over s11–13: N (k_noedge) 50.769, k_final 50.520, B 50.395.
    N beats B on 3/3 paired seeds. `report.json` `score` uses K1, K2, K4 and stress K4, not K8.
  - **B's K8 rise is quality only (domain D2).** Quality K4 → K8: s11 .5097 → .5118, s12 .5047 → .5055, s13
    .5081 → .5136; BIoU falls K4 → K8 on 3/3 seeds (domain-reviewer, not re-derived by the controller).
- **Signals that already failed here** (inventory F1/F2): y0 noise, answer subset, fixed_point_w, late weights
  (`docs/SCREEN_RESULTS.md`); wave-3 `w3_y0strong` and `w3_subsetroad` did not beat k_final at s11. The denoise
  arm's target is close to these; `gt_injection` at step 1 evaluates what `fixed_point_w` trained
  (`roadseg/train.py:230`).
- **Realistic target:** at most one or two arms pass D021 (m − C > 0.25) per base. UNMEASURED; the precedent is
  that single changes moved the s11 score by at most about +0.6 (wave 3 r1, gridd4 51.356 vs k_final s11
  50.749). Even if all arms pass, the score moves by under about 1 point; the 80% target needs the encoder side
  (OD2), which this plan does not touch.
- **General limits vs ours:** every limit is OURS except the staff metric's 3-px exact-pixel boundary band
  (`cli/metrics.py`), which is a property of the metric. Field claims: FeatUp (arXiv 2403.10516, abstract read by
  domain-reviewer) says deep features "often lack the spatial resolution" for dense prediction; D1 shows that is
  not our binding limit at 1/16.
- **Standard:** SegRefiner (arXiv 2312.12425) and CascadePSP, both read by domain-reviewer. Both get their per-step
  gain by re-reading the full-resolution image; SegRefiner trains x0-prediction with a known step index. Neither
  is usable under our contract (no RGB, no step index). Table 5a of SegRefiner: read by domain-reviewer
  2026-10-30, controller has not re-read it.
- **Does the standard already do this?** No: the standard's gain source (the image) is exactly what our contract
  forbids. The redesign arms borrow only a training principle, whose closest local versions failed (above).
- **Thresholds:**
  - margin 0.25: dataset-specific (D018, from base seed spread);
  - n = 9 controls per base: a design constant (D021);
  - G1 gap 0.03 A: a declared single choice (domain D5), dataset-specific, recorded in D022; ambiguous near the
    cut, and the grey-zone default is "build 4b only";
  - ROLES and DENOISE constants: declared single untuned choices, recorded in D022 only if Tasks 3/4 are built.

## Review Focus

1. **A tile with no road pixel**, in `gt_injection` (and in `corrupt_mask` if Task 4 is built). Expected: no
   crash; the injected y is all background. Test in Task 2.
2. **Ignore pixels** (label 0) in `trainfit` and `gt_injection`. Expected: scored by the staff `image_counts`,
   which ignores them; `gt_injection` treats them as background. Test in Task 2.
3. **The trainfit positive control:** `trainfit --split dev` must reproduce `report.json`
   `ordinary.<K>.overall.quality`, or exit 1. Test in Task 2.
4. **`aug_cache` vs the existing cache pins:** `tests/test_train.py` flip_cache pins must pass unmodified.
   Test in Task 4b.
5. **A run of an ig arm is missing or unreadable** at render time. Expected: verdict INCOMPLETE and K-curve cells
   UNKNOWN, never 0. Test in Task 5.

---

### Task 1a: D022 pre-registration (now)

**Files:** Modify `DECISIONS.md` (append D022). The approved design plus the owner rulings of 2026-10-30 cover it.

- [ ] **Step 1: Append D022.**
  - What: the spec's §5.4 judging rules with the changes of this revision: two bases with their own pools (OD1),
    n = 9 per base, the D021 thresholds, verdicts per base. K-curve columns report-only (OD4): A0..A8, share_k1
    (a diagnostic, not a quality signal), the K1 + K2 score contribution, per-term (IoU, clDice, BIoU) K8 − K4
    signs (n positive of 3). Gate G1 below, verbatim, with its branch table.
  - Why: KL-104; the critique wave (findings files above).
  - Alternatives: seed-paired d vs base; one base only (B or N); a `monotone` column (dropped: K4 → K8 gains are
    inside seed noise).
  - Best practice: Bouthillier et al. 2021, as D014.
  - Revisit: if the encoder switches, or if P1 lands in the grey zone.
- [ ] **Step 2: Commit** `DECISIONS.md`: "D022: iterative-gain pre-registration (two bases, gate G1)".

### Task 2: ceiling probes P1 (trainfit) and P3 (gt_injection)

**Files:**
- Modify: `scripts/step_diagnostics.py`: new subcommands `trainfit` and `gt_injection` next to `perturb`; an
  optional `inject` argument on `step_masks`; module docstring.
- Modify: `scripts/qsub/step_diagnostics.qsub`: `MODE=trainfit|gt_injection`.
- Test: `tests/test_step_diagnostics.py`.

**Interfaces:**
- Consumes: `step_masks`, `_staff_counts`, `_quality`, `refuse_holdout`; `train.TileSet`, `train.oof_y0`; the
  existing shared fold-head loader `scripts.gpu_checks._fold_heads(device)` (`scripts/gpu_checks.py:316`, already
  imported by `memory_profile.py` and `gpu_checks_capb.py`). No new loader and no edit to `train_refiner.py`.
- Produces:
  - `step_masks(..., inject: dict[int, Tensor] | None = None)`: when `inject` has key j, the y fed to step j is
    replaced by `inject[j]`; the state is not reset. Default None leaves behaviour unchanged.
  - `run_trainfit(run_dir, split, limit, ks, device) -> dict`, `split` in {train, dev}. Train uses `oof_y0`
    (each tile's y0 from the fold head that did not see it); dev uses the full-Train H0 as `run_eval` does. The
    output records the y0 source per side, A per K overall and per domain (rural/urban from
    `splits/roadseg_v1.csv`), and `git_state()`.
  - `run_gt_injection(run_dir, manifest, inject_ats, lambdas, ks, limit, device) -> dict`: for inject_at in
    {1, 2, 4} and lambda in {0.25, 0.5, 1.0}, the injected y is `(1 − lambda) * y + lambda * 4 * (2 * road − 1)`;
    plus one setting at the tile's own y0 logit scale. Records A of the injected input and A after the following
    steps up to K8.

- [ ] **Step 1: Write the failing tests** (CPU, with the tiny fake model and fake tiles already used by
  `test_step_diagnostics.py`):
  - `test_step_masks_inject_none_unchanged`: `inject=None` gives the same masks as before.
  - `test_gt_injection_identity_model_keeps_gt`: a model whose step returns its input y, lambda 1 → A = 1.0 at
    every k ≥ inject_at.
  - `test_gt_injection_no_road_tile`: a road-free label → no exception; the injected y at lambda 1 is all −4.
  - `test_gt_injection_ignore_pixels_not_scored`: label 0 pixels change neither count.
  - `test_trainfit_uses_oof_y0`: with fold heads that return constants +1 / −1, a fold-0 tile gets the fold-1
    head's y0.
  - `test_trainfit_refuses_stress`: TileSet is built with `stress_root=None`, `stress_fraction=0.0`, and no
    flip/rot cache.
  - `test_trainfit_dev_positive_control`: `--split dev` against a fake `report.json` whose quality differs by more
    than the tolerance → exit 1 with a message naming the K and both values; within tolerance → exit 0.
- [ ] **Step 2: Run** `$PY -m pytest tests/test_step_diagnostics.py -q`. Expected: the new tests FAIL.
- [ ] **Step 3: Implement.**
  - trainfit tiles: all 2522 Train tiles by default (`--limit` for tests only); report overall and per domain.
  - Positive-control tolerance: 0.002 A absolute per K (state it in the docstring). If dev cannot reproduce
    `report.json`, the train number is not reported.
  - Labels: TileSet's raw mask, label 3 = road, 0 = ignore.
  - K: `--ks` default 1,2,4,8, plus K0 (y0 ≥ 0).
  - gt_injection: dev manifest, `--inject-at` default 1,2,4, `--lambdas` default .25,.5,1.
  - qsub: `MODE=trainfit RUN=… SPLIT=train|dev` and `MODE=gt_injection RUN=…`, 1 L40S each, colon-separated lists
    translated with `tr : ,` in the new modes, as the `transitions` mode does (`step_diagnostics.qsub:29`).
- [ ] **Step 4: Run** the test file (pass), then `$PY -m ruff check scripts/step_diagnostics.py` (clean).
- [ ] **Step 5: Commit**: "step_diagnostics: trainfit (P1) and gt_injection (P3) probes".

### Task 2-run: probe jobs (caller-owned)

Pin a worktree at the Task-2 commit (`worktrees/ig-probe-<sha>`). Outputs go to `$TEAM/runs/analysis_<date>/`.

- [ ] `MODE=trainfit SPLIT=dev` on `v2s_k_nogate_s11` first (positive control). Only if it passes:
- [ ] `MODE=trainfit SPLIT=train` on `v2s_k_nogate_s11`, `v2s_k_noedge_s11`, `v2s_k_final_s11` and the existing
  `v2s_w3_big_s11` (bigger core, in place of building P2).
- [ ] `MODE=gt_injection` on `v2s_k_nogate_s11` and `v2s_k_noedge_s11`.
- [ ] Artifact check: each JSON exists with mtime after submit; the dev control's values match `report.json`.

### Gate G1 (pre-registered in D022; read after Task 2-run)

Inputs: D1 (A 0.8097 token ceiling, n = 1112) and P1 (train A vs dev A at K4, per base, per domain).

| Branch | Condition | Then |
|---|---|---|
| (a) generalisation gap | train A4 − dev A4 > 0.03 on both bases | build Task 4b; build Task 3 only if the owner still wants it; Task 4 only after its register fixes (R-T4) |
| (b) fit limit | gap ≤ 0.03 and train A4 far below 0.81 | cut Tasks 3 and 4; build 4b only; report to the owner that the refiner on these features cannot fit its own training tiles (encoder question, OD2) |
| (c) grey zone | gap between 0.02 and 0.04, or bases disagree | build 4b only; owner decides the rest |
| (d) basin | P3: A after the steps < A of the injected input at lambda 1 on both bases | Task 4's premise (the loop pulls toward a cleaner mask) fails; cut Task 4 |

Bring G1 to the owner with the numbers (n, column, artifact) before Task 1b.

### Task 1b: ig arm table (after G1)

**Files:**
- Modify: `scripts/screen.py`: after `WAVE3, KINDS3 = build_wave3(W3_REF)`; `ALL_ARMS` / `ALL_KINDS`;
  `_wave_arms`; every `--wave` option in `main`.
- Test: `tests/test_screen.py`.

**Interfaces:**
- Produces: `screen.IG_BASES = {"ig": "k_nogate", "ign": "k_noedge"}`; `screen.IG` and `screen.KINDS_IG`;
  `_wave_arms("ig")`; CLI `--wave` accepts `1`, `2`, `3`, `ig` (one helper, `_wave_arg`). No promote threshold
  for ig (all seeds launch at once) and no `probe` kind.
- Arms per base prefix p in {ig, ign}:
  - `p_placebo_draw` = `{"placebo_draw": True}`, kind `placebo`;
  - `p_placebo_param` = `{"v2": {"placebo_param": True}}`, kind `placebo`;
  - `p_augall` (Task 4b), and `p_roles` / `p_denoise` only if G1 kept them, kind `addition`.

- [ ] **Step 1: Write the failing tests** in `tests/test_screen.py`:
  - `test_ig_arms_are_base_plus_change`: for each arm, the config minus its change keys equals
    `make_config(base)`. The change keys are one key, except `*_augall`, which changes `grid_flip`, the cache
    key(s) and `stress_fraction` (a stacked arm by owner ruling).
  - `test_ig_placebos_keep_base_signals`: `"edge_w" in IG["ig_placebo_draw"]`, `"edge_w" not in
    IG["ign_placebo_draw"]`; `"gate" not in` either's `v2`.
  - `test_wave_arg_ig`: `main(["list-arms", "--wave", "ig"])` prints exactly the `IG` keys; `--wave 4` exits with
    an argparse error.
- [ ] **Step 2: Run** `$PY -m pytest tests/test_screen.py -q`. Expected: the new tests FAIL.
- [ ] **Step 3: Implement.** **Step 4: Run** the same; all pass.
- [ ] **Step 5: Commit** `scripts/screen.py tests/test_screen.py`: "screen: ig arm table on two bases".

### Task 3: R-roles, the training signal `step_roles` (GATED by G1)

Not built unless G1 branch (a) and the owner keep it. Before building, apply register row R-T3 (below) to this
text: renormalise ROLES per term to the base's step-weighted totals, drop `step_roles_skel_w`, pin the base's
`forward_backward` literals before editing.

**Files:**
- Modify: `roadseg/train.py`: `unroll_loss` (the weighted-step block); `check_signals`; the signal key list near
  line 25; `_SIGNAL_KEYS`, near line 50.
- Modify: `scripts/screen.py`: `ROLES` and the `*_roles` arms.
- Test: `tests/test_wave3_signals.py`.

**Interfaces:**
- Produces: config key `step_roles = [{"area": a, "conn": c, "edge": e}, …]`, one entry per unrolled step; step i
  uses entry `min(i, len - 1)`. In the weighted-step block of `unroll_loss`:
  - the step term becomes `step_loss(y, gt, valid, iters, (loss_w[0]*a, loss_w[1]*a, loss_w[2]*c))`;
  - the edge term is multiplied by `e` (on base N, which has no edge loss, `e` has no effect: record this).
  - The progress loss is unchanged.
- `ROLES`: shape step 1 area-heavy, steps 2–3 connectivity-heavy, step 4+ edge-heavy, renormalised (R-T3).

- [ ] **Step 1: Write the failing tests:**
  - `test_step_roles_off_is_bit_identical`: the pinned pre-change `unroll_loss` and `forward_backward` values
    (including the base's edge_w, aux, progress and grad_accum branch) are unchanged with no `step_roles` key.
  - `test_step_roles_all_ones_equals_off`.
  - `test_step_roles_short_list_reuses_last`: a 6-step weight list with a 2-entry role list → steps 3–6 use entry 2
    (check through `parts`).
  - `test_check_signals_rejects_bad_roles`: a missing key, a negative value or an empty list → ValueError.
- [ ] **Step 2–4:** run (fail), implement, run `$PY -m pytest tests/test_wave3_signals.py tests/test_train.py
  tests/test_screen.py -q` (pass).
- [ ] **Step 5: Commit**: "train: step_roles (R-roles, training only); roles arms".

### Task 4: R-denoise (GATED by G1; Blocking findings open)

Not built unless G1 branch (a) holds, branch (d) does not, and register row R-T4 is applied to this text first.
R-T4 carries two Blocking findings (critic F1: with progress alpha 0.5, beta 0.5 makes alpha + beta = 1, which
check_signals rejects; critic F2: the corruption is not nested once the boundary shift is applied after the other
elements) and the domain finding that the target is not SegRefiner's x0-prediction (D3). The interface sketch of
revision 1 (`corrupt_mask`, `denoise_loss`) is in git at a02772f; do not copy it without R-T4.

### Task 4b: combined augmentation arm `*_augall` (owner ruling 2026-10-30; built in every G1 branch)

**Files:**
- Modify: `roadseg/train.py`: `check_signals` (the flip_cache / rot_cache exclusion) and `TileSet.__getitem__`.
- Modify: `scripts/screen.py`: the `*_augall` arms (in Task 1b).
- Test: `tests/test_wave3_signals.py`.

**Interfaces:** first try the lean option (lean L4): allow `flip_cache` and `rot_cache` together, with
probabilities chosen so that each of the 5 re-encoded variants is drawn with probability 0.1 and the original 0.5.
Accept it only if the existing flip_cache / rot_cache pins in `tests/test_train.py` pass unmodified and the new
draw test passes. Otherwise add `aug_cache = {"p": float}`: with prob p, draw uniformly from
`sorted(AUG_VARIANTS)` (a dict, `roadseg/train.py:37`; not `FLIP_VARIANTS | ROT_VARIANTS`, which are tuples),
labels through `signals.dihedral`, exclusive with flip_cache and rot_cache.
- `*_augall` = `{"grid_flip": {"p": 0.5, "group": "d4"}, <cache key(s), 0.5 in total>, "stress_fraction": 0.4}`,
  kind `addition`.

- [ ] **Step 1: Write the failing tests:**
  - `test_augall_draws_all_variants`: over 2000 indices, each of the 5 variants appears with frequency
    0.1 ± 0.03 and the original 0.5 ± 0.05; labels equal `dihedral(label, AUG_VARIANTS[v])`.
  - `test_cache_off_is_bit_identical`: without the new setting, the TileSet item sequence is unchanged (pins the
    rng draw order).
  - If the explicit key is used: `test_check_signals_refuses_aug_with_flip_or_rot`.
- [ ] **Step 2–4:** run (fail), implement, run `$PY -m pytest tests/test_wave3_signals.py tests/test_train.py
  tests/test_screen.py -q` (pass, with the existing pins unmodified).
- [ ] **Step 5: Commit**: "train: all re-encoded variants in one cache draw; augall arms".

### Task 5: screen_table §5 (ig verdicts and K-curve columns)

**Files:**
- Modify: `scripts/screen_table.py`:
  - `load_run` (`scripts/screen_table.py:265`): read quality at K 0, 1, 2, 4, 8 and per-term IoU / clDice / BIoU at
    K4 and K8 from the same `report.json` it already reads (sha checks unchanged). No new file reader, no import
    of `scripts/k_curve.py` (it pulls in matplotlib).
  - `build_wave3`: keyword parameters `ref`, `arms_kinds`, `placebos`, `n_controls`; its default call is
    unchanged. `verdict_wave3` takes the kinds as given.
  - new `ig_section` (one table per base); `render` appends it.
- Test: `tests/test_screen_table.py`.

- [ ] **Step 1: Write the failing tests:**
  - `test_wave3_rows_unchanged_after_refactor`: on the existing wave-3 fixture, `build_wave3` output is equal
    before and after.
  - `test_kcurve_columns`: a fake run with A = .465/.50/.51/.52/.53 → share_k1 = 0.636 (to 3 decimals),
    K8 − K4 = .01, K1 + K2 contribution = 100·(0.2·.50 + 0.2·.51).
  - `test_kcurve_missing_k8_unknown`: no K8 entry → K8 − K4 and the per-term signs are UNKNOWN; the rendered cell
    is "?", never 0.
  - `test_ig_missing_run_incomplete`: a missing `v2s_ig_augall_s12` → verdict INCOMPLETE.
  - `test_ig_controls_per_base`: for each base, n_C = 9 and the mean equals the hand-computed mean of its 9
    fixture scores; an `ign_` arm is never judged against the `ig_` pool.
- [ ] **Step 2: Run** `$PY -m pytest tests/test_screen_table.py -q`. Expected: the new tests FAIL.
- [ ] **Step 3: Implement.** §5 columns per base: arm, kind, seeds, score per seed, m, s, SE, m − C, verdict;
  A0/A1/A2/A4/A8 (mean over seeds); share_k1 (mean); K1 + K2 contribution; K8 − K4 (mean) and per-term K8 − K4
  signs (n positive of 3).
- [ ] **Step 4: Run** the whole suite as a job (caller: the `scripts/qsub` suite pattern used for 8339026).
  Expected: all pass, ruff clean.
- [ ] **Step 5: Commit**: "screen_table: §5 iterative-gain verdicts per base with K-curve columns".

### Task 6: smoke and launch (caller-owned jobs)

- [ ] **Step 1:** Pin a worktree at the Task-5 commit (`worktrees/ig-<sha>`). Run `screen.py make-configs --wave
  ig`; expect 2 placebos + the surviving additions, per base.
- [ ] **Step 2: Smoke** `ARMS=ig_augall,ign_augall[,…surviving arms] SKIP_M5=1 qsub -V
  scripts/qsub/screen_smoke.qsub` (comma-separated: see Global Constraints). Expected: SMOKE_OK for every arm.
- [ ] **Step 3: Launch** seeds 11–13 for every ig arm, placebos first. Minimum (G1 branch b or c): 2 bases ×
  (2 placebos + augall) × 3 seeds = 18 runs. Manifest `manifest_ig.tsv`, written by a manifest step that takes the
  arm list (critic F9: `screen.py manifest` cannot produce it as is); `qsub -t 1-N -tc <6 − running wave-3 tasks>`.
- [ ] **Step 4: Render** §5 when complete. Report the probes and the §5 table to the owner; numbers are quoted with
  n, column and artifact.
- [ ] **Step 5: Record** KL rows in `docs/KNOWN_LIMITATIONS.md` for every register row below that is still open,
  plus: the denoise and role constants are untuned single choices (if built).

## Deferred review findings (wave 2026-10-30; register rows)

Each row is copied to `docs/KNOWN_LIMITATIONS.md` in the Task 1a commit. Format: what | why acceptable now |
trigger | evidence.

- **R-T3** | Task 3 fixes: renormalise ROLES per term to the base's step-weighted totals (as pinned in revision 1,
  area ×0.40, clDice ×0.48, edge ×0.62, and area cut 4× at K4); drop `step_roles_skel_w`; pin the base's
  `forward_backward` branch at a02772f before editing | Task 3 is gated | G1 branch (a) and the owner keeps Task 3 |
  domain D4; lean L2; inventory F8; critic F11, F15.
- **R-T4** | Task 4 fixes, all in the plan text before build: F1 (beta so alpha + beta < 1, base terms keep a
  stated share; `make_config` test), F2 (shift gt first, erase only gt road, add only off-road; the nesting test
  includes the shift), F3 (skeletonize once per sample; 0.8 s/step vs 0.58 s), F4 (list the dropped spec §5.3
  parts; soft-shrink targets), F12 (guard, strip from `cfg_unroll`, `sig_gen`, draw order); D3 (x0-prediction, or
  relabel as partial-target regression); share the erase/segment helper with `corrupt_y0` (inventory F1); lean
  L1 | Task 4 is gated and three seats rate its prior low | G1 branch (a), branch (d) not met, and the owner wants
  it | critic F1–F4, F12; domain D3, D5; inventory F1; lean L1.
- **R-P2** | The one-shot big-head probe (P2) is not built: as specified it duplicates `w3_big` and is not trained
  to convergence; it would also force K6 and likely OOM (critic F8) | P1 on the existing `v2s_w3_big_s11`
  answers the capacity question first | G1 branch (b): then a matched-compute feed-forward head trained as long
  is the right control | domain D5 and closing; critic F8; inventory F6.
- **R-T6** | Launch mechanics: the manifest step (critic F9); `--wave ig` configs go to the default config dir
  (critic F7 note) | only needed at launch | Task 6 | critic F7, F9.

## Not in this plan (deferred, by condition)

- Final model on Train + Dev (owner ruling 2026-10-30): after wave 4 freezes the recipe; its own plan.
- Encoder or RGB edge-branch work (OD2): after the staff answer; the email is the team's to send.
- R-mono hinge / K-to-8 arm: K8 is not in the score, and the shape is report-only (OD4).
- A step-counter variant: only if staff allow it.
- Rerun on another encoder: after the encoder decision, for the winners only.
- Stacking wave-3 passers onto a base: wave 4.
