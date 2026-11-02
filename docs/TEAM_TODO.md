# Team to-do (updated 2 Nov 2026)

Tick a box and add your name when you finish something. Current plan: `docs/superpowers/plans/2026-11-02-wave4.md` (wave 4). Archived plans:
`docs/history/plans/2026-10-22-hypotheses-e0b-e1-e2.md` (its "Remaining work" items are carried below) and
`docs/history/plans/2026-10-25-report-readiness.md`. Facts for the report:
`docs/REPORT_FACTS.md`; generated numbers: `docs/RESULTS_TABLES.md` and `docs/figures/` (PR #7).
`TEAM=/projectnb/ec523kb/students/phitro/team_shared`.

## Where we are

All runs are trained and evaluated on dev (clean evaluations; holdout is unopened).

| Run | What it tests | Folder in `$TEAM/runs/` |
|---|---|---|
| Main (3 seeds) | looped refiner, K=4 training | `refiner_v1_s11`, `_s12`, `_s13` |
| avgpool (3 seeds) | E1: avg-pool answer tokeniser | `refiner_v1_avgpool_s11`, `_s12`, `_s13` |
| Control A | same model, trained with K=1 only | `refiner_v1_k1_s11` |
| Control B | one step, cap 16 (Rocio) | `refiner_v1_capb_s11` |
| cap16k4 | E3 cell: cap 16, K=4 (Rocio) | `refiner_v1_cap16k4_s11` |
| Control 2c | retrained without mask feedback (also reach-4, KL-096) | `refiner_v1_nofb_s11` |
| Control C | 4 untied cores (exploratory) | `refiner_v1_untied_s11` |

Each run's evaluation is `<run>/eval_dev/` (`report.json`, `strata.json`, `gallery/`). The old folder
`$TEAM/runs/eval_refiner_v1_s11_dev` is the first, dirty evaluation of main (81e1e46): do not quote it.
Analyses: `$TEAM/runs/analysis_2026-10-24/`, `analysis_2026-10-25/`, `e1_width_recall/`.

Review of 2026-10-25 (findings in the report-readiness plan): numbers re-derive exactly; most between-model
contrasts that excluded zero on main s11 do not hold on s12/s13 (seed swap, `RESULTS_TABLES.md` §5b), and the
masks contain a pinhole artefact that inflates clDice and lowers boundary IoU after K1 (KL-094, §5d). What the
midway may and may not quote: `docs/REPORT_FACTS.md` §8b.

## 1. Midway (Nov 2): submitted

- [ ] **Tzu-tong:** run G2 from your own clone: `qsub scripts/qsub/g2_smoke.qsub`; pass = log ends with `G2_OK`
  (`docs/GETTING_STARTED.md` §6). Tick G2 in `PROJECT_STATE.md`.
- [x] Holdout at the midway: no (owner, D020, superseding D019); holdout stays unopened for the December final.
- [x] Hand in the strip model as the midway model (D020): submitted 2026-11-02 (`docs/MIDWAY_HANDIN.md`, "Submitted").
- [x] Midway report uploaded to Gradescope "Midway Report" (Philipp, 2026-11-02).
- [x] Merge PR #7 (results tables) before PR #8 (report facts). (Claude, 25 Oct)
- [ ] Team: fill the Result sections of E0b/E3 (Rocio) and E1/E2 (Philipp) from the generated tables.
- [ ] Team: update the experiment headers (E1/E2 still say "draft for team review"; E0/E3 dates vs first commit
  2138b35; E3 revised in 569d0da), see KL-077.
- [ ] Team: say whether Outline H1 (global tokens ablation) was replaced by E1.
- [ ] Team: contribution log (who did what), required in the final report.
- [ ] Ask staff how a submission with its own encoder is scored (`docs/STAFF_ANSWERS.md`: own encoder is eligible; confirm
  the details).

## 2. Wave 4 (Nov 2 onwards; no fixed recipe-freeze date)

Plan, tracks and results: `docs/superpowers/plans/2026-11-02-wave4.md`. Ideas with status per item:
`docs/IMPROVEMENT_IDEAS.md`. The Nov 8 "G3" and the Nov 29 "G4" were the team's own outline dates, not staff deadlines.

- [ ] Owner: ask staff about moving tiles between Train and Val and k-fold training over all labelled data (wave-4 plan,
  "Gated on staff").
- [ ] Owner: DINOv3 licence acceptance and a Hugging Face read token (encoder A/B, track T8).
- [ ] Decide the final recipe from the confirmed wave-4 results; one holdout comparison vs the midway model (D003);
  port any architecture change into `cli/submission/` (KL-100 is closed once job 8396638 passes).
- [ ] Spatial-block bootstrap on the surviving contrasts (KL-004).
- [ ] Clean env rebuild and re-freeze (`DECISIONS.md` D005; owner and date open, `PROJECT_STATE.md` O4).
- [ ] Open limitations before the final report: `docs/KNOWN_LIMITATIONS.md` (status `open`).

## 3. Final package (before Dec 14), carried from the archived hypotheses plan

- [ ] Fresh offline run of the exact staff command with the same weights at all K.
- [ ] Run manifest linking every reported number to seed, checkpoint and job; parameter table; method diagram.
- [ ] Report and slides in the course templates (team), with limitations, contributions and AI/code-use disclosure.
- [ ] Leaderboard submissions (policy from staff); nominate one checkpoint.
- [ ] Remove finished worktrees under `/projectnb/ec523kb/students/phitro/worktrees/`; Rocio decides on her
  `refiner_v1_capb_s11/eval_dev_dirty_8259077` (15 GB).
