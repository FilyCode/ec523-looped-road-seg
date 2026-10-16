# Project state

**Last updated**: 2026-10-16
**Phase**: Week 2 (Oct 12–18). Refiner v1 is built and checked on branch `feat/refiner-v1`. Controls
decided (all three, A first; `DECISIONS.md` D006); control A's config and comparison tooling are built.
The midway training run and control A wait on the team's pre-registration
`experiments/E0_refiner_v1_midway.md` (not yet written). G1 is done; G2 waits on the two teammates.

## What exists

- Staff starter kit `cli/` (runner, evaluator, scorer, stress generator, demo baseline, 27 tests).
- Refiner v1 in `cli/submission/refiner.py` (core 1.34 M params, total 1.59 M); `cli/submission/model.py`
  is the entry point.
- Team code: `roadseg/` package, `scripts/` (+ `scripts/qsub/`), `configs/refiner_v1.json` (main) and
  `configs/refiner_v1_k1.json` (control A), tests in `tests/`, committed dev/holdout split in `splits/`
  (see `DECISIONS.md` D003). Comparison tooling: `scripts/paired_bootstrap.py --compare`, `scripts/strata.py`.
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
| Memory table (G1) | 13 rows measured, 0 not measured, 0 error (refiner train peak 21.69 GiB at batch 8 / 6 steps, 14.70 GiB / 4 steps; H0, cache, encoder probe) | job 8140985, `docs/MEMORY_TABLE.md` (generated from `e35bfa0`) |
| G2 smoke (owner) | pytest 99 passed, staff 27 OK, `G2_OK` (untrained refiner on 8 dev tiles; score is not a result) | job 8140986, `$TEAM/runs/g2/phitro_20261016-114944/`, `$TEAM/runs/logs/rs_g2.8140986.log` |
| GPU checks | all PASS (prefix bit-exact, cache = live, memory 21.69 GiB at batch 8 / 6 steps, overfit8) | job 8135452, `$TEAM/runs/gpu_checks/result.json` |
| Tokeniser ceiling (spec §9) | best rank-r linear decode of ±4 ground-truth 16×16 blocks (PCA fit on 300 Train tiles), staff metric on 300 dev tiles (156 rural, 144 urban): A 0.902 at r=4, 0.953 r=8, 0.978 r=16, 0.991 r=32, 0.9987 r=64, 1.000 at r=192 (refiner d). Upper bound for the readout, not what training reaches; input side (tanh(y/4) tokenisation) not measured | job 8140548, `$TEAM/runs/tokeniser_ceiling/result.json`, `scripts/tokeniser_ceiling.py` (git f91a1a0) |

No refiner training run, dev evaluation, ablation or holdout number exists yet.

## Not yet available from staff

Staff baseline/encoder and feature shape (arrives with midway validation, Nov 2); GPU-hour cap;
leaderboard policy (2/day vs 2 total); tiling policy; confirmed final dates; written answer on
whether a publicly pretrained encoder is allowed. The data package is in use
(`/projectnb/ec523kb/projects/RoadSeg`; official status unconfirmed by staff).

## Gates

| Gate | Date | Criterion | Status |
|------|------|-----------|--------|
| G1 | Oct 11 | Data audit + memory table in repo | **Audit done 2026-10-16 (late)**: job 8140985, `docs/DATA_AUDIT.md`, `docs/MEMORY_TABLE.md`, commit `aae1d06` (D007); crop size = full tile (D008). **Done once the 512 px row lands** (`scripts/qsub/memory_profile.qsub`, job pending) |
| G2 | Oct 18 | End-to-end run passes for all 3 members | Owner done (job 8140986, `G2_OK`). Pending: rrquiroz [ ], tblst800 [ ] — each runs `qsub scripts/qsub/g2_smoke.qsub` from their own clone (`docs/GETTING_STARTED.md` §6) and ticks here |
| — | Nov 2 | Proposal + midway report | Pre-registration + training run pending |
| G3 | Nov 8 | Training recipe frozen | Not started |
| G4 | Nov 29 | Checkpoint frozen | Not started |
| Final | Dec 14–18 | Presentation, report, code, weights | Not started |

## Open decisions (owner)

- O1: done — **decided 2026-10-16 (`DECISIONS.md` D006): run all three controls.** A first (matched one-step
  control, `configs/refiner_v1_k1.json`); after A is done and adjustments are made, B and C as heavier runs
  that test whether the refiner and weight sharing work. Options as recorded before the decision:
  **A** matched one-step control — same model, trained with K=1 only (config only, < 1 GPU-h, staff-runner
  compatible; cap confound remains: K=1 cannot flip pixels with |y0| > 4); **B** one-step control with cap 16
  (same reach as 4 looped steps; needs a persistent cap in `cli/submission/refiner.py` + GPU-check rerun);
  **C** non-recurrent unrolled control (4 untied cores; tests weight sharing; ~4× core params, not runnable
  by the staff runner, so evaluated offline).
- O2: structure of the E0 pre-registration the team writes. **Open, and it blocks the midway run and
  control A:** `experiments/E0_refiner_v1_midway.md` must be committed before either job is submitted
  (`CLAUDE.md`; plan Task 11 Step 1). B and C each need their own prediction before they run.
- O3: done — decided 2026-10-16 (D007): no role assignment; G1 done by scripts (job 8140985); G2 run by
  every member on their own account (owner done, teammates pending; see Gates).
- O4: owner and date for the clean env rebuild + re-freeze (proposed 2026-11-03, see D005).
- O5: done — `feat/refiner-v1` pushed 2026-10-16 (last push `6bc0f46`; the X1–X3 commits from `bf0adff` on, which include `scripts/qsub/g2_smoke.qsub`, must be pushed before teammates can run G2).
- O6: done — owner chose run; result in the table above (job 8140548).
