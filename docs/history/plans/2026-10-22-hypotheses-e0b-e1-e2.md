Status: Archived 2026-11-02: done (E0b, E1, E2, E3 trained and evaluated); open items of its Remaining work section are carried by docs/TEAM_TODO.md.

# Hypotheses E0/B, E1, E2 — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and train everything the three hypotheses need — control B (E0), the average-pooling
answer-tokeniser arm (E1), stress inference at several K with in-box/out-of-box metrics (E2) — so that
evaluation can start the moment each hypothesis is final and pushed.

**Architecture:** New refiner variants follow the control C pattern (`roadseg/unrolled.py`): a subclass of the
frozen `LoopRefiner` outside `cli/submission/`, picked by config `"variant"` in `unrolled.builder` and by
`run_eval.py --variant`, run through the unchanged staff runner via `predict.build_refiner` replacement.
B is trained and evaluated with Rocio's own scripts at pinned worktree `db806d6` (D010). New analysis is CPU-only and reads the staff `masks/*.png`.

**Tech Stack:** Python 3.12, torch 2.6.0, scikit-image 0.25.2 (Zhang skeleton), scipy, pytest; SGE `-P ec523kb`, L40S.

**Spec:** `experiments/E0_refiner_v1_midway.md` (on `origin/rocio`), `experiments/hypothesis_E1_philipp.md`,
`experiments/hypothesis_E2_philipp.md` (on `main`), handout `handout/project_a.tex`.

## Global Constraints

- Never edit `cli/submission/` (D004) or staff files (`cli/baseline.py predict.py common.py metrics.py evaluate.py score.py make_stress.py`).
- Seed 523 never used; dev stress seed is `paths.DEV_STRESS_SEED` (1002).
- No dev evaluation of a run before the hypothesis that governs it is final and pushed (D009). Training is not gated.
- Holdout is not opened in this plan.
- Every number from a committed script + artifact; run.json/report.json carry git state, seed, GPU-h, peak memory.
- Tests: `python -m pytest tests -q`, staff `cd cli && python -m unittest discover -s tests`, `ruff check .` — in a qsub job (`-l avx2`, KL-075), not on a login node.
- Every new limitation → row in `docs/KNOWN_LIMITATIONS.md`; every decision → `DECISIONS.md` (owner approval needed before commit).

## Calibration

- **Vision context:** midway (Nov 2) and final report need one tested hypothesis; this plan makes three testable
  (E0/B: looping vs reach; E1: which channel carries sub-token geometry; E2: local stress repair). It builds
  instruments and trains runs. It does **not** improve the model, write hypothesis/report prose (course AI policy),
  open the holdout, or score any run before its hypothesis is final and pushed.
- **Realistic target:** each hypothesis gets a paired contrast with a tile-bootstrap interval from committed
  scripts. With one seed per arm (B, E2) effects below ~0.01 A are not resolvable (E1 text; seed spread not
  measured here — OURS). E1 gets 3 seeds/arm, so seed spread is measured, not assumed.
- **General limits vs ours:**
  - Narrow roads below one 16-px token: rural half-width p50 7.0 px, p90 19.0 px (`$TEAM/runs/road_widths/result.json`);
    KL-019 (51 % of rural skeleton, H0 recall ≤ 0.26, anomaly A4). The 1/16 token grid is OUR design (DINOv2-B/14
    features resampled to stride 16), not a field limit.
  - Tile bootstrap ignores spatial correlation (KL-004): OURS (block bootstrap would fix it; deferred, KL-004 trigger).
  - E2 box counts: small occlusion boxes (0.5–2 % area, `cli/make_stress.py:corrupt`) rarely hold road → wide intervals.
    Property of the staff stress recipe (theirs, fixed), counts reported, not assumed.
  - Single stress seed 1002: OURS.
- **Standard:** metrics are the handout's staff metrics (`cli/metrics.py`: IoU, clDice with Zhang skeleton
  [Shit et al., CVPR 2021], boundary IoU). Width-binned skeleton recall reuses the staff hit rule
  (`skeleton_recall_hits`), so bins sum exactly to the staff number. Bootstrap matches `scripts/paired_bootstrap.py`
  (2000 draws, seed 7, pooled counts, percentile interval).
- **Does the standard already do this?** Staff `evaluate.py` reports `by_corruption` whole-tile only; no region,
  no width bins. `scripts/paired_bootstrap.py` already pools staff counts per resample — reuse its machinery
  rather than a new helper where the statistic is staff-shaped (inventory check below).
- **Thresholds:** 16 px width bin = token stride (declared design-specific: changes if the encoder stride changes,
  e.g. staff encoder Nov 2). 32 px margin = 2 tokens (declared design-specific, raw box also reported).
  Bootstrap 2000 draws (universal default, as existing tool).

## Status

**Status 2026-10-25 — this plan's code tasks (2–8) are DONE and merged (PR #5, PR #6).** What is left is in
"Remaining work" at the end of this file.

| Hypothesis | Runs | Evaluation | Analysis |
|---|---|---|---|
| E1 (avgpool tokeniser) | 3 seeds × 2 arms, done | done (incl. reset-state) | done: primary not supported (D ≈ 0, signs mixed); `$TEAM/runs/e1_width_recall/result.json` |
| E2 (stress local repair) | existing main, A, 2c, B | main, B done; A, 2c running | queued (job 8272312) |
| E3 (cap × steps, Rocio) | A, main, B, cap16k4 done | all but A done; A running | queued (job 8272312) |
| Control B (E0b, Rocio) | done | done (Rocio, clean `1b2f2c1`) | queued (job 8272312) |
| Control C | done | done (exploratory) | queued (job 8272312) |
| Main K-curve (E0, retrospective) | 3 seeds | clean re-eval `a544025` | needs figures (below) |

- Task 1 done 2026-10-22: review APPROVED (findings `.superpowers/sdd/2026-10-22-hypotheses/findings/b_review.md`, 1 Important: cap not
  checked → checked, `cap` = 16.0 in `refiner_ema.safetensors`); suite job 8250384 (139 passed, staff OK, ruff clean, db806d6 clean);
  smoke 8250385 (loss 1.0921 → 0.4303); **B trained, job 8250419** (`$TEAM/runs/refiner_v1_capb_s11`, git db806d6 clean, 0.188 GPU-h,
  3.82 GiB). Rocio still opens the PR.

- Plan critique 2026-10-22 (inventory, critic, lean, domain seats + pragmatism triage; files in
  `.superpowers/sdd/2026-10-22-hypotheses/findings/plan_*.md`). Applied below: capb variant dropped (B evaluated with
  Rocio's scripts), `run_stress.py` folded into `run_eval.py`, all stress-K inference gated (E2 text gates inference),
  `gpu_checks --variant` dropped, E1 instruments extended (tolerant recall, width ratio), seed rule fixed.
  Box counts (controller re-derived from `eval_refiner_v1_s11_dev/stress_data/manifest.json` + dev labels): occlusion
  boxes with GT road 56/370 (rural 24, urban 32); shadow 141/372 (rural 69, urban 72); blur 370 tiles, no box.

## Decisions fixed by this plan (owner approves before commit to DECISIONS.md)

- **D010 variants:** `avgpool` joins `unrolled.VARIANTS` (`("looped", "untied", "avgpool")`) as a `LoopRefiner`
  subclass in `roadseg/variants.py`, run through the unchanged staff runner via `predict.build_refiner` replacement
  (control C pattern). B is trained and evaluated with Rocio's own scripts at pinned worktree `db806d6`
  (`run_eval_capb.py` for ordinary K and stress K=4; `run_predict_capb.py` per K for stress K=0,1,2), with an
  assert `cap == 16.0` read from the checkpoint and her `source_hash()` + worktree rev recorded. Alternative rejected:
  a `CapRefiner` copy (≈70 lines + equivalence test for one run). Revisit: if B needs more tooling than these two scripts.
- **D011 E1 width instruments:** GT road = label 3, valid = label ≠ 0, prediction = staff mask ∧ valid (as
  `metrics.image_counts`). GT skeleton = Zhang skeleton of GT road; `w2 = 2·EDT(GT road)` at each skeleton pixel.
  For straight roads `w2 = w` (even w) or `w+1` (odd w), so 15- and 16-px roads both give 16. Bins: `narrow` = `w2 ≤ 16`
  (road at most one 16-px token wide), `wide` = `w2 > 16`; edges are CLI parameters `--narrow-max 16`. Per bin:
  `sk` (skeleton px), `hit` (skeleton px on prediction; staff rule, bins sum to staff `skeleton_recall_hits`),
  `hit2` (prediction within 2 px, i.e. on `binary_dilation(pred, disk(2))`), and for the width ratio on narrow hit
  pixels: `w2_true_sum` and `w2_pred_sum` (`2·EDT(pred)` at the same pixels). Width ratio = `w2_pred_sum / w2_true_sum`
  (1 = right width; a blocky 16-px token on a 7-px road gives ≫ 1). Empty pools → `None` (staff `ratio` gives 1.0; we differ on purpose).
- **D012 E2 regions:** stress inputs are the staff `make_stress` output for the dev manifest and seed 1002, generated
  inside each `run_eval` out dir; every analysis checks that all dirs it reads have the same stress `manifest.json`
  sha256 (refuses otherwise). Regions: `box` = `rectangle_xywh`; `affected` = box grown by 32 px (2 tokens), clipped;
  `outside` = valid px not in `affected`. Region clDice: skeletons on the full tile, hits/skeleton px counted inside
  the region. Road-bearing box = GT road inside `box`; road-free = no GT road inside `affected`. FP rate = predicted
  road px / valid px in `box`. Blur has no rectangle → whole-tile only. Locality contrast is difference-in-differences
  against the **clean** prediction of the same tile and region (`--clean-dir`, ordinary `pred_k{K}`), which removes
  the headroom confound (domain F4).
- **D013 contrasts:** paired tile bootstrap, 2000 draws, seed 7, same draw order as `scripts/paired_bootstrap.py`
  (`rng.integers(0, n, (n_boot, n))` over id-sorted tiles), pooled counts, 2.5/97.5 percentiles; draws where the
  statistic is undefined are counted (`n_undefined`) and the CI is `None` if any. E1 seeds are paired by number
  (main s11 ↔ avgpool s11, …): report per-seed D_s with tile CI, mean of D_s, and the sign rule "all three D_s > 0".
  One-seed arms (B, E2) get tile-only CIs, conditional on one training run.

## Review Focus

1. Empty pool (no GT road / none in a bin or region) → `None`, never 1.0 or a crash; n tiles and n px reported.
2. `rectangle_xywh` touching the tile edge → `affected` clipped, no negative index, no wrap.
3. Eval dir missing `pred_k{K}/masks` or `pred_stress_k{K}/masks` for a requested K → error naming dir and K.
4. Dirs with different stress manifests (seed or source) mixed in one analysis → refused.
5. A seed override that is recorded but not used in training → test fails.

---

### Task 1: B — review and train (DONE, see Status)

### Task 2: `avgpool` variant

**Files:** Create `roadseg/variants.py`; Modify `roadseg/unrolled.py` (`VARIANTS`, `builder`), `scripts/run_eval.py`
(`BUILDS`, `DEFAULT_KS`, variant note + `variant_code_sha256`); Create `configs/refiner_v1_avgpool.json`;
Test `tests/test_variants.py`, extend `tests/test_unrolled.py`.

**Interfaces — Produces:** `class AvgPoolRefiner(LoopRefiner)` in `roadseg/variants.py`: `self.ytok = nn.Linear(1, d)`;
`step` identical to `LoopRefiner.step` except the answer tokens are
`ytok(F.avg_pool2d(tanh(y/4), stride).flatten(2).transpose(1, 2))` (shape `[B, n, 1]` → `[B, n, d]`).
`unrolled.builder` returns `lambda: AvgPoolRefiner(ch)` for `"avgpool"`; `run_eval.BUILDS["avgpool"] = AvgPoolRefiner`,
`DEFAULT_KS["avgpool"] = DEFAULT_KS["looped"]`, reset-state allowed; `report["variant_code_sha256"]` = sha256 of
`roadseg/variants.py` for `avgpool`. Docstring: a control, never submitted; `run.json` source hash does not cover it.

- [ ] **Step 1: failing tests** (`tests/test_variants.py`):
  - `test_avgpool_param_delta`: params(`LoopRefiner(5)`) − params(`AvgPoolRefiner(5)`) == 48960.
  - `test_avgpool_prefix_and_core_calls`: staff `predict_tensor`, K=2 equals steps 0–2 of K=4 (`np.testing.assert_array_equal`); core calls == K; K=4 output differs from K=0.
  - `test_avgpool_ignores_within_token_layout`: y2 = `pixel_shuffle(permute channels of pixel_unshuffle(y,16))`;
    `torch.allclose(z1, z2, atol=1e-5)` for AvgPoolRefiner, and positive control: `LoopRefiner` with the shared
    weights copied gives `(z1 − z2).abs().max() > 1e-3` on the same pair.
  - `test_builder_variants`: builder returns `AvgPoolRefiner` for `"avgpool"`; unknown variant raises `ValueError`.
  - In `tests/test_unrolled.py`: parametrise the existing run_eval demo test over `untied` and `avgpool`
    (report has `variant`, `variant_code_sha256` for avgpool; K list per `DEFAULT_KS`).
- [ ] **Step 2:** run, expect FAIL (`ModuleNotFoundError: roadseg.variants`).
- [ ] **Step 3:** implement; config `refiner_v1_avgpool.json` = `refiner_v1.json` + `"variant": "avgpool"`, `"name": "refiner_v1_avgpool"`.
- [ ] **Step 4:** pytest for the two files PASS (CPU qsub by controller; implementer may run the two files on an avx2 node).
- [ ] **Step 5:** commit.

### Task 3: `--seed` override in training

**Files:** Modify `scripts/train_refiner.py`; Test `tests/test_train.py` (or a new `tests/test_train_refiner_cli.py`).

**Interfaces — Produces:** `train_refiner.py --seed INT` sets `cfg["seed"]` before `assert_not_staff_seed`, so the
override reaches `runlog.start`, `train.TileSet(..., cfg["seed"])` and `train.fit(cfg, ...)`.
- [ ] **Step 1: failing test** `test_seed_override_reaches_training`: monkeypatch `train.fit`, `train.TileSet`,
  `runlog.start/finish`, H0 loading; run `main()` with `--seed 12`; assert the seed seen by `fit`'s cfg, by `TileSet`
  and by `runlog.start` is 12; `--seed 523` raises `ValueError`.
- [ ] **Step 2–5:** FAIL → implement → PASS → commit.

### Task 4: `run_eval.py --ks` / `--stress-ks`

**Files:** Modify `scripts/run_eval.py`, `scripts/qsub/run_eval.qsub` (`KS`, `STRESS_KS` colon lists); Test `tests/test_run_eval.py`.

**Interfaces — Produces:** `evaluate_all(..., ks=None, stress_ks=(4,))`; CLI `--ks` (comma list, may be empty: `--ks ''`)
and `--stress-ks` (default `4`). Writes `pred_stress_k{K}/masks` and `eval_stress_k{K}.json` per stress K; keeps
`eval_stress_k4.json` and `report["stress"]` (K=4) exactly as today; `report["stress_by_k"][str(K)]`. Score computed
only when ordinary K 1, 2, 4 and stress K 4 are all present and ablation is none; otherwise `score: null` with a
`score_note`. Stress probabilities deleted as today.
- [ ] **Step 1: failing tests** (demo loader as in existing tests): `test_stress_ks_writes_each_k` (masks + eval json
  for 0,1,4); `test_stress_only_run` (`ks=()` → no `pred_k*`, score null with note); `test_default_unchanged`
  (default call writes the same file set as before); `test_k0_stress_inputs_identical_across_runs` (two out dirs:
  stress `manifest.json` sha256 equal and image bytes equal).
- [ ] **Step 2–5:** FAIL → implement → PASS → commit.

### Task 5: `scripts/stress_regions.py` + bootstrap helper (E2)

**Files:** Create `scripts/stress_regions.py`; Modify `scripts/paired_bootstrap.py` (add `bootstrap_stat`, reuse in
`bootstrap`); Test `tests/test_stress_regions.py`, `tests/test_paired_bootstrap.py`.

**Interfaces — Produces:**
- `paired_bootstrap.bootstrap_stat(counts: np.ndarray[n_tiles, n_fields], stat: Callable[[np.ndarray], float|None], n_boot=2000, seed=7) -> {"point","lo","hi","n_tiles","n_undefined"}`; existing `bootstrap` gives identical output through it.
- `stress_regions.region_counts(pred, labels, rect, margin=32) -> dict[region -> dict]`, regions `box, affected, outside, tile`; fields `tp, fp, fn, valid, sk_true, sk_true_hit, sk_pred, sk_pred_hit, pred_px`.
- CLI `stress_regions.py --model NAME=DIR ... --clean NAME=DIR ... --ks 0,1,2,4 --out JSON` (stress dirs = the
  `run_eval` out dirs; `--clean` = the same model's ordinary eval dir). Output per model × K × family × region ×
  {road_bearing, road_free}: IoU, precision, recall, clDice, FP count/rate (road-free), n boxes. Contrasts with CIs:
  occlusion box IoU gain K4−K0 and K4−K1; locality DiD (box gain − outside gain) and clean-referenced DiD;
  road-free FP-rate change K4−K1; cross-model (main K4−K0 vs each control's own comparison K minus K0, same tiles; `--model NAME=DIR[:K]`). Per-box gains listed.
- [ ] **Step 1: failing tests:** `test_bootstrap_stat_matches_bootstrap` (A4−A0 equal to existing `bootstrap` on the
  demo eval dir); `test_constant_stat_ci_collapses`; `test_undefined_draws_counted`; synthetic 64×64:
  `test_rect_at_edge_clipped`; `test_road_free_box_precision_none_fp_rate_exact`; `test_region_cldice_full_tile_skeleton`
  (road crossing the box border, hits equal manual count); `test_regions_partition` (`affected + outside == tile` per
  field on valid px; `box ≤ affected`); `test_paste_gt_control` (pred = GT inside box only → box IoU 1, outside IoU 0);
  `test_mixed_stress_manifest_refused`; `test_missing_stress_k_errors`.
- [ ] **Step 2–5:** FAIL → implement → PASS → commit.

### Task 6: `scripts/width_recall.py` (E1)

**Files:** Create `scripts/width_recall.py`; Test `tests/test_width_recall.py`.

**Interfaces — Produces:** `skeleton_w2(labels) -> (skeleton bool[H,W], w2 float[H,W])`;
`tile_counts(mask, labels, narrow_max=16) -> dict` with `{narrow,wide}_{sk,hit,hit2}`, `narrow_w2_true_sum`, `narrow_w2_pred_sum`;
CLI `width_recall.py --arm NAME=DIR[,DIR...] ... --ks 1,4 [--ablation-arm NAME=DIR,...] --manifest M --out JSON`:
per arm/seed/K/domain recall, tolerant recall, width ratio; contrasts per seed pair with D013 bootstrap:
D (narrow recall gain K1→K4, arm1 − arm2), the same for hit2 and pixel IoU/clDice from staff counts, K=1 arm
difference, and the reset-state interaction (clDice loss at K4 under reset-state, arm2 − arm1); then mean D_s and the sign rule.
- [ ] **Step 1: failing tests:** `test_width_bins_boundary` (straight roads w=14,15,16 → narrow; 17 → wide);
  `test_bins_sum_to_staff_hits` (sum of hits == staff `image_counts(...).skeleton_recall_hits` on a random-roads tile);
  `test_blockify_control` (prediction = GT dilated to full 16-px tokens: narrow `hit` recall 1.0 but width ratio > 1.5;
  GT itself: width ratio == 1.0); `test_tolerant_recall` (prediction shifted 2 px: `hit` 0, `hit2` all);
  `test_no_road_tile` (zero counts; pooled recall `None`); `test_missing_k_errors`; `test_seed_pairing` (arms with
  3 dirs each → three D_s, mean, sign rule field).
- [ ] **Step 2–5:** FAIL → implement → PASS → commit.

### Task 7: jobs (controller; each verified by its artifact)

Ungated (training is not gated, D009):
- [ ] Train E1: `refiner_v1_avgpool_s{11,12,13}`, `refiner_v1_s{12,13}` (`--seed`), from a clean commit. ~0.6 GPU-h each (main s11 measured 0.624).
  Verify per run: `refiner_ema.safetensors` mtime after submit, run.json `git_dirty: false`, `config.seed` correct.
- [ ] One 400-step overfit smoke of `avgpool` before the three avgpool runs.

**Gated — only after the governing hypothesis is final and pushed** (E0 for B/A/2c/C; E1 for the E1 arms; E2 for any dev-stress inference):
- [ ] B: `run_eval_capb.py` in worktree `db806d6` (assert `cap == 16.0`); stress K=0,1,2 via `run_predict_capb.py` + staff evaluate; record `source_hash()` and rev.
- [ ] E1: `run_eval --variant avgpool` ×3, main s12/s13; `ABLATION=reset-state` for all six; `width_recall.py`.
- [ ] E2: `run_eval --stress-ks 0,1,2,4` for main, A, 2c (`ABLATION=no-mask-feedback`), B as above; `stress_regions.py`.
- [ ] Fill result tables from the JSON by script.

### Task 8: wave close

- [ ] KL rows (from `findings/plan_triage.md` D-1..D-8): hierarchical bootstrap deferred; spatial correlation (extend
  KL-004); single stress seed, K=2 not in any contrast; narrow-bin skeleton precision deferred; avgpool recipe
  inherited from the main arm; runlog first/last loss are single batches; paired_bootstrap/strata do not record
  `variant`; KL-025 text stale. Close KL-022 when Task 4/5 jobs ran.
- [ ] DECISIONS D010–D013 (owner approval), PROJECT_STATE + TEAM_TODO, wave-review.

## Owner questions (E1/E2 text — owner writes it; these decide what the instruments report as primary)

1. E1: primary claim "narrow-road detection" (staff recall) or "sub-token geometry" (width ratio / tolerant recall)?
   Is "token-scale IoU" pixel IoU or IoU of 16×-pooled masks? Should the null name "image features re-derive geometry
   every step" and "residual y retains geometry for free"?
2. E1: adopt the seed rule (D013), describe the arm as a `LoopRefiner` subclass (not a copied package), and replace
   "rerun gpu_checks" with CPU prefix test + training smoke?
3. E2: keep "commit before any dev-stress inference" (plan assumes yes)?
4. E2: drop blur in-box; keep or drop "occlusion > shadow/blur" (unpaired, 56 vs 141 road-bearing boxes); locality as
   raw in-box gain or clean-referenced DiD; keep region clDice?
5. E2: control 2c can never move a pixel more than 4 logits from y0 — name that confound when interpreting 2c?


## Remaining work (2026-10-25) — checked against handout §10 "Required comparisons" and §12 "Before the final submission"

Legend: [x] done, [ ] open. Owner in brackets. Dates: midway Nov 2; G3 recipe frozen Nov 8; G4 checkpoint frozen Nov 29;
final Dec 14–18.

### R1. Finish the registered tests (before Nov 2) [Claude]
- [x] A and 2c evals (jobs 8272254/5, clean `569d0da`), then analysis (8272312; E3 split to 8273211, E2 to 8273212) → `$TEAM/runs/analysis_2026-10-24/` (B, A, 2c, C, cap16k4 vs
      main; E3 interaction; E2 stress regions). Provenance checked. Addendum: E2 with B at its trained K=1 (job 8277475,
      `e2_stress_regions_B_k1.json`, KL-093); the first E2 output had B at K4.
- [x] One script that turns the result JSONs into the tables for E1, E2, E3, B (no hand-typed numbers), committed.
- [ ] Fill the "Result" sections of E0b/E3 (Rocio) and E1/E2 (Philipp) from those tables — the team writes the text.

### R2. Handout required comparisons still missing (before Nov 2 where possible) [Claude: scripts + jobs]
- [x] Same checkpoint at K = 0,1,2,4,6,8 (main, 3 seeds; clean eval `a544025`).
- [x] **Figure: each quality component vs K and vs measured time** (main, 3 seeds; time from `report.json` `runs`). New
      plotting script.
- [x] **Staff state/feedback interventions on the main model** (`run_ablations.qsub`: reset-state and no-mask-feedback at
      K=4) for main s11 (s12/s13 if cheap); reset-state at K 1,4 already exists for all 3 seeds.
- [x] Retrained no-feedback control (2c) — eval running.
- [x] Non-recurrent controls: one-step matched params (A, B), untied stack (C, exploratory). Report parameter and compute
      mismatch: parameter/compute table done (`RESULTS_TABLES.md`).
- [x] Hypothesis-driven design ablations: E1 (done), E2, E3 (analysis queued).
- [x] **Failures and uncertainty:** gallery of unselected successes/failures incl. false connections, disappearing roads,
      later-step degradation (`scripts/gallery.py`); urban/rural strata (`scripts/strata.py`) for every eval dir;
      stress-family behaviour (E2 output). Three seeds for the main claim: done for main and avgpool.
- [x] **Latency/memory per K** table (eval `runs` seconds + `docs/MEMORY_TABLE.md`).

### R3. Midway deliverable, Nov 2 [team]
- [ ] Proposal + midway update (question, method diagram, initial results, resource plan, ablations, risks, each member's
      contribution) — team writes; Claude supplies figures and tables only (course AI policy).
- [ ] Decide whether a holdout number is reported at midway; if yes open holdout once for the main run only (D003).
- [ ] G2 for Tzu-tong (`qsub scripts/qsub/g2_smoke.qsub`).

### R4. Final model and leaderboard (Nov 2 → Nov 29) [team decision, then Claude]
- [ ] Staff baseline/encoder arrives Nov 2: check feature stride and decide whether to switch (plan 2026-10-14 "Switching
      encoders"); re-measure the width bin (D011) and margin (D012) if the stride changes.
- [ ] Decide the v2 change(s) for the leaderboard (e.g. clamp-before-update, plan 2026-10-14 deferred table), pre-register,
      train, and freeze the recipe by G3 (Nov 8); freeze the checkpoint by G4 (Nov 29).
- [ ] Leaderboard submissions (policy from staff), nominate one checkpoint.

### R5. Final submission package (before Dec 14) [Claude: build + checks; team: report/slides]
- [ ] Clean env rebuild + re-freeze (D005, O4) and a fresh offline run of the exact staff command, same weights at all K.
- [ ] Run manifest linking every reported number to seed, checkpoint and job; parameter table; method diagram.
- [ ] Report and slides in course templates (team), with limitations, contributions and AI/code-use disclosure.

### R6. Housekeeping [Claude unless noted]
- [x] KL rows: cap16k4 trained from a dirty tree (KL-089); results_tables limits (KL-090–092); E2 B at K4 (KL-093).
- [ ] Refresh `PROJECT_STATE.md` and `docs/TEAM_TODO.md` (governance files: owner approval).
- [ ] Remove finished worktrees under `/projectnb/ec523kb/students/phitro/worktrees/`; Rocio decides on her
      `refiner_v1_capb_s11/eval_dev_dirty_8259077` (15 GB).

### Status 2026-10-25 (afternoon)
- Scripts `scripts/results_tables.py`, `scripts/k_curve.py` on `feat/results-tables` (6b6c772, 32cade8; review APPROVED);
  strata section, E2 addendum rows and 2c legend in progress. Generated `docs/RESULTS_TABLES.md` and `docs/figures/` to be
  committed after the re-render.
- Report overview `docs/REPORT_FACTS.md` (facts and pointers only; the team writes the prose).
- Gallery and strata for all 11 eval dirs (jobs 8272397, 8273210).
- Open for the team: R1 result sections; which E2 B row to report (KL-093); R3 midway items; R4 encoder decision Nov 2.
- Open for Claude after approval: push and PR for this branch and `feat/results-tables`; R6 worktree cleanup.
