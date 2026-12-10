# Project state

**Last updated**: 2026-12-10
**Deadlines**: final model 5 Dec 2026; presentation and report 10 Dec 2026 (`docs/STAFF_ANSWERS.md`); leaderboard upload open until 15 Dec.
**Phase**: **project complete (2026-12-10).** Final model chosen and uploaded (D068, 6th submission). Six leaderboard
submissions (numbering D067, `docs/HANDIN_CANDIDATES_COMPARISON.md`); midway 45.32, 2nd (epoch 33) 43.57; further
leaderboard scores are not expected (the staff scored only the latest submissions). Presentation given 10 Dec; the
team writes the report from `docs/REPORT_FACTS.md` section 0. All labelled data may be
used (professor 2026-11-02, D030).
**Final recipe**: D053 (DINOv3-L/16 @ 1024 + prog16 + interior-hole loss lam 2 + lr 5e-4) + Tversky (alpha 0.3, beta 0.7),
60-epoch cosine; the final model stops at epoch 21 (D068; the dev runs and the 2nd submission stopped at 33, D062). Dev 54.301 (3 seeds, selection-time, KL-147); 5-fold CV score 57.926 at
epoch 60, a post-selection estimate (`docs/REPORT_FACTS.md` section 0.2).
**Final model**: `$TEAM/runs/cv5_w12_final_tversky_e60s21_hedge_s11` (all labelled data, seed 11, stop epoch 21, D068).
It has no out-of-sample score (KL-124, KL-160); its estimate is the recipe's 5-fold CV A_K4 0.5842 at epoch 21. Earlier
final (2nd submission): `$TEAM/runs/cv5_w10_final_tversky_e60s33_final` (job 8993428, D063).
**Hand-in package**: `$TEAM/runs/analysis_2026-12-06_rrquiroz_hedge_candidate/package.zip` (11.1 MiB, sha256
`b09e4feb...`; PACKAGE_OK job 9121208; D068). Earlier (2nd submission): `$TEAM/handin/final_check_9020277/package.zip`
(sha256 `95db15a9cace...`; PACKAGE_OK job 9020277). The unchanged DINOv3-L encoder is not bundled (professor 2026-11-29, `docs/STAFF_ANSWERS.md`): `infer.py`
downloads Hugging Face `timm/vit_large_patch16_dinov3.lvd1689m@30c1109` or takes `--encoder-weights`, and checks the tensor
hash (D064, KL-157). Gradescope comment link: https://huggingface.co/timm/vit_large_patch16_dinov3.lvd1689m. Earlier bundled
1.1 GB package `$TEAM/handin/final_8996657/package.zip` is superseded.
**Encoder**: DINOv3-L/16 at 1024 px (D046/D047); weights `$TEAM/weights/dinov3_l16_1024`. Runs need
`ROADSEG_ENCODER_MODULE=roadseg.encoders.side_v3l`, otherwise DINOv2 is used silently (`CLAUDE.md`).
**Controls on the final recipe**: one-step (D060), retrained no-feedback and untied cores (D065), staff interventions,
stress regions, strata (`docs/REPORT_FACTS.md` section 0.4; claim ledger 0.7; files in `docs/results/final_recipe_w9/`).
**Submission code:** `cli/submission/model.py`: `RECIPE` = `K_FINAL` + `rgb_readout` (KL-100, KL-131, KL-145), `MIDWAY` = strip s13 (D020).
**Allowed by the TA (2026-11-01, D024):** RGB image as features, step count in z, post-processing (ship raw: D029).
**SUPERSEDED (2-Nov text, kept as history):** the former header said wave 4 was running, final Dec 14-18, reference recipe
w3_gridd4 at 51.279 (`docs/SCREEN_RESULTS.md` §4), and that G2 waited on tblst800. Refiner architecture screening stopped (D023).
Earlier history (v1, controls, hypotheses, waves 1-3): `docs/REPORT_FACTS.md`, `docs/RESULTS_TABLES.md`, `docs/history/plans/`.

> **Everything below this line is historical (2 Nov 2026 snapshot); do not read it as current status.** The sections
> ("What exists", "Measured results", "Not yet available from staff", "Gates", "Open decisions") are kept as the record;
> the header above is current.

## What exists

- Staff starter kit `cli/` (runner, evaluator, scorer, stress generator, demo baseline, 27 tests).
- Refiner v1 in `cli/submission/refiner.py` (core 1.34 M params, total 1.59 M); `cli/submission/model.py`
  is the entry point.
- Team code: `roadseg/` package, `scripts/` (+ `scripts/qsub/`), `configs/refiner_v1.json` (main) and
  `configs/refiner_v1_k1.json` (control A), `configs/refiner_v1_nofb.json` (control 2c), `configs/refiner_v1_untied.json` + `roadseg/unrolled.py` (control C, 4 untied cores, offline eval via `scripts/run_eval.py --variant untied`), `configs/refiner_v1_avgpool.json` (E1), `configs/refiner_v1_capb.json` and `configs/refiner_v1_cap16k4.json` with Rocio's `*_capb` scripts (B, E3), tests in `tests/`, committed dev/holdout split in `splits/`
  (see `DECISIONS.md` D003). Analysis tooling: `scripts/paired_bootstrap.py --compare`, `scripts/contrast_bootstrap.py`,
  `scripts/stress_regions.py`, `scripts/width_recall.py`, `scripts/strata.py`, `scripts/gallery.py`, `scripts/pinholes.py`;
  report tables and figures: `scripts/results_tables.py`, `scripts/k_curve.py`, `scripts/method_diagram.py`.
  v2 screen: `roadseg/v2.py` (V2Refiner options), `roadseg/signals.py` and `roadseg/aux.py` (training signals and
  auxiliary heads, read by `roadseg/train.py`), `scripts/screen.py` (arm table, manifests, promotion),
  `scripts/screen_table.py` (D018 verdicts), `scripts/qsub/screen_{run,smoke,boot}.qsub`; flip caches
  `aug_hflip`/`aug_vflip` (jobs 8282620/1).
- Wave 4: `roadseg/enrich.py` (D027), RGB readout and step counter options in `cli/submission/v2.py` (D024),
  `scripts/postproc_sweep.py` (D029), region folds on branch feat/w4-folds (D028).
- Handout (`handout/project_a.tex/.pdf`) and team outline (`handout/EC523_ProjectA_Outline.*`).
- Docs: `CLAUDE.md`, `DECISIONS.md`, `docs/GETTING_STARTED.md` (§6: first day / G2), `docs/KNOWN_LIMITATIONS.md`,
  generated `docs/DATA_AUDIT.md` and `docs/MEMORY_TABLE.md`, plan and spec under `docs/superpowers/`.

## Measured results (team folder `$TEAM=/projectnb/ec523kb/students/phitro/team_shared`; not in git)

| Item | Result | Artifact |
|------|--------|----------|
| Split | train 2522 / dev 1112 / holdout 557 | job 8131689, `splits/roadseg_v1.csv` |
| Feature cache | 4191 clean + 2522 stress1001 files, 40 GB | job 8131958, `$TEAM/features` |
| H0 head (dev, n=1112) | A 0.4646, road IoU 0.5493, clDice 0.5837, BIoU 0.0743 | job 8135175, `$TEAM/runs/h0_v1_dinov2_b14_896/run.json` |
| H0′ (refiner loss) | A 0.4798 | same run |
| Data audit (G1) | 4191 tiles audited (train 2522, dev 1112, holdout 557); both check rows 0 (image/mask size mismatches, labels outside 0..7); per split/domain tables in the doc | job 8140985, `docs/DATA_AUDIT.md` (generated from `e35bfa0`), `$TEAM/runs/data_audit/audit.json` |
| Memory table (G1) | 17 rows measured, 0 not measured, 0 error (refiner train peak at batch 8: 1024 px 21.39 GiB / 6 steps, 14.37 / 4 steps; 512 px 5.51 / 3.76 GiB; H0, cache, encoder probe) | jobs 8140985, 8149459, `docs/MEMORY_TABLE.md` (regenerated by job 8149459) |
| G2 smoke (owner) | pytest 99 passed, staff 27 OK, `G2_OK` (untrained refiner on 8 dev tiles; score is not a result) | job 8140986, `$TEAM/runs/g2/phitro_20261016-114944/`, `$TEAM/runs/logs/rs_g2.8140986.log` |
| GPU checks | all PASS (prefix bit-exact, cache = live, memory 21.69 GiB at batch 8 / 6 steps, overfit8) | job 8135452, `$TEAM/runs/gpu_checks/result.json` |
| Tokeniser ceiling (spec §9) | best rank-r linear decode of ±4 ground-truth 16×16 blocks (PCA fit on 300 Train tiles), staff metric on 300 dev tiles (156 rural, 144 urban): A 0.902 at r=4, 0.953 r=8, 0.978 r=16, 0.991 r=32, 0.9987 r=64, 1.000 at r=192 (refiner d). Upper bound for the readout, not what training reaches; input side (tanh(y/4) tokenisation) not measured | job 8140548, `$TEAM/runs/tokeniser_ceiling/result.json`, `scripts/tokeniser_ceiling.py` (git f91a1a0) |
| Refiner training runs (first four; all runs, compute and memory: `docs/RESULTS_TABLES.md` §6) | main `refiner_v1_s11` (job 8149369, 0.624 GPU-h, peak 21.39 GiB); control A `refiner_v1_k1_s11` (8149370, 0.185 GPU-h, 3.82 GiB) — both from a dirty tree at 51c1d34 (KL-076); 2c `refiner_v1_nofb_s11` (8171438, git cd138cf clean, 0.62 GPU-h, 21.23 GiB); control C `refiner_v1_untied_s11` (8171751, git dc6d8ea clean, 0.599 GPU-h, 14.43 GiB; overfit smoke 8171451) | `$TEAM/runs/<run>/run.json` |

Later runs: main s12/s13 and avgpool s12/s13 (clean, fcda9c0), avgpool s11 (clean, d0d7f08), B (clean, db806d6),
cap16k4 (dirty, d564661, KL-089). Dev evaluations, staff ablations (main s11) and all analyses exist: see
`docs/REPORT_FACTS.md` §8 for where each number is. No holdout number exists. The main run was evaluated before E0
was committed (D009 amendment, KL-077).

## Not yet available from staff

Staff baseline/encoder and feature shape (arrives with midway validation, Nov 2); GPU-hour cap;
leaderboard policy (2/day vs 2 total); tiling policy; confirmed final dates. (Answered 2026-10-16:
pretrained encoders from anywhere are allowed, or a self-trained one; the staff baseline encoder is optional after
the midterm — D002.) The data package is in use
(`/projectnb/ec523kb/projects/RoadSeg`; official status unconfirmed by staff).

## Gates

| Gate | Date | Criterion | Status |
|------|------|-----------|--------|
| G1 | Oct 11 | Data audit + memory table in repo | **Audit done 2026-10-16 (late)**: job 8140985, `docs/DATA_AUDIT.md`, `docs/MEMORY_TABLE.md`, commit `aae1d06` (D007); crop size = full tile (D008). 512 and 1024 px memory profile done (job 8149459). **G1 done 2026-10-16.** |
| G2 | Oct 18 | End-to-end run passes for all 3 members | Owner done (job 8140986, `G2_OK`). rrquiroz [x] (job 8152342: 113 passed, staff OK, `G2_OK`). Pending: tblst800 [ ] — each runs `qsub scripts/qsub/g2_smoke.qsub` from their own clone (`docs/GETTING_STARTED.md` §6) and ticks here |
| — | Nov 2 | Proposal + midway report | **Submitted 2026-11-02** (`docs/MIDWAY_HANDIN.md`; model strip s13, D020) |
| G3 | 26 Nov | Training recipe frozen | Freeze 26 Nov evening (owner); decision entry pending. 2-Nov status: no fixed date (D025) |
| G4 | — | Checkpoint frozen | Set by the owner after the final recipe (D030: final model on all data) |
| Final | Model 5 Dec; presentation and report 10 Dec | Presentation, report, code, weights | In progress (2-Nov text said Dec 14–18, wrong) |

## Open decisions (owner)

- O1: done — **decided 2026-10-16 (`DECISIONS.md` D006): run all three controls.** A first (matched one-step
  control, `configs/refiner_v1_k1.json`); after A is done and adjustments are made, B and C as heavier runs
  that test whether the refiner and weight sharing work. Options as recorded before the decision:
  **A** matched one-step control — same model, trained with K=1 only (config only, < 1 GPU-h, staff-runner
  compatible; cap confound remains: K=1 cannot flip pixels with |y0| > 4); **B** one-step control with cap 16
  (same reach as 4 looped steps; built instead with Rocio's own `*_capb` scripts, D010);
  **C** non-recurrent unrolled control (4 untied cores; tests weight sharing; ~4× core params, not runnable
  by the staff runner, so evaluated offline). **Added 2026-10-16 (owner, D006): 2c** retrained
  no-feedback — same model trained with y0 fed every step (`configs/refiner_v1_nofb.json`), evaluated with
  the staff `--ablation no-mask-feedback`; removes the residual-path confound of that ablation. A first;
  B, C and 2c follow. Train: `qsub -v CFG=configs/refiner_v1_nofb.json,NAME=refiner_v1_nofb_s11
  scripts/qsub/train_refiner.qsub`; eval: `scripts/qsub/run_eval.qsub` with `ABLATION=no-mask-feedback`
  (plan "Next: controls B and C", Task 15).
- O2: done — superseded by the D009 amendment (2026-10-24): E0 is a retrospective record; B, E1, E2 and E3 are the
  registered tests. B's pre-registration commit is later than its first evaluation (KL-077; team adjudicates).
  Team to-do: `docs/TEAM_TODO.md`.
- O3: done — decided 2026-10-16 (D007): no role assignment; G1 done by scripts (job 8140985); G2 run by
  every member on their own account (owner done, teammates pending; see Gates).
- O4: owner and date for the clean env rebuild + re-freeze (proposed 2026-11-03, see D005).
- O5: done — `feat/refiner-v1` pushed 2026-10-16 (last push `6bc0f46`; the X1–X3 commits from `bf0adff` on, which include `scripts/qsub/g2_smoke.qsub`, must be pushed before teammates can run G2).
- O6: done — owner chose run; result in the table above (job 8140548).
