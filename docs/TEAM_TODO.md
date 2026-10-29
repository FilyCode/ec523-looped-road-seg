# Team to-do (updated 25 Oct 2026)

Tick a box and add your name when you finish something. Plans: `docs/superpowers/plans/2026-10-22-hypotheses-e0b-e1-e2.md`
(section "Remaining work") and `docs/superpowers/plans/2026-10-25-report-readiness.md`. Facts for the report:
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

## 1. Before the midway (Nov 2)

- [ ] **Tzu-tong:** run G2 from your own clone: `qsub scripts/qsub/g2_smoke.qsub`; pass = log ends with `G2_OK`
  (`docs/GETTING_STARTED.md` §6). Tick G2 in `PROJECT_STATE.md`.
- [x] Holdout number for the midway: owner decided yes (D019); v1 holdout eval job 8324044, output
  `$TEAM/runs/refiner_v1_s11/eval_holdout/report.json`. (Claude, 28 Oct)
- [ ] Team: fill the Result sections of E0b/E3 (Rocio) and E1/E2 (Philipp) from the generated tables.
- [ ] Team: update the experiment headers (E1/E2 still say "draft for team review"; E0/E3 dates vs first commit
  2138b35; E3 revised in 569d0da) — see KL-077.
- [ ] Team: say whether Outline H1 (global tokens ablation) was replaced by E1.
- [ ] Team: hand in refiner v1 as the midway model (team choice 2026-10-28): code `cli/submission/`, weights
  `$TEAM/runs/refiner_v1_s11/refiner_ema.safetensors` copied to `cli/submission/model.safetensors` (not in git).
  Facts and checks: `docs/REPORT_FACTS.md` §8d. Ask staff how a submission with its own encoder is scored.
- [ ] Team: contribution log (who did what), required at midway.
- [ ] Team: midway text (question, method diagram, initial results, resource plan, ablations, risks,
  contributions). Claude supplies figures and tables only (course AI policy).
- [x] Merge PR #7 (results tables) before PR #8 (report facts), so the pointers resolve. (Claude, 25 Oct)

## 2. After Nov 2

- [ ] Staff encoder (Nov 2, D019): measure its first guess (H0) on dev (about 1 h), check its grid stride, then decide
  whether to switch (plan 2026-10-14 "Switching encoders").
- [ ] Decide v2 and freeze the recipe by G3 (Nov 8): read `docs/SCREEN_RESULTS.md` §1 (screen, 3 seeds) and §3
  (wave 2, leave-one-out from kitchen, D018 amendment 2); pick the final recipe; one holdout check vs v1 (D003);
  port it into `cli/submission/` (KL-100). Pinhole readout (KL-094) and control seeds (KL-003) feed into it.
- [ ] Spatial-block bootstrap on the surviving contrasts (KL-004, Nov 6).
- [ ] Clean env rebuild + re-freeze (`DECISIONS.md` D005). G4 Nov 29: checkpoint frozen.
- [ ] Open limitations before the final report: `docs/KNOWN_LIMITATIONS.md` (status `open`).
