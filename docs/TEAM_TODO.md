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

Review of 2026-10-25 (findings in the report-readiness plan): numbers re-derive exactly; but contrasts that
exclude zero hold for main s11 only (seed-swap rows coming), and the masks contain a pinhole artefact that
inflates clDice and lowers boundary IoU after K1 (KL-094). Until the seed-swap and pinhole results are in, quote
A, score, IoU and A4 − A0 (with H0′ beside it), not K1→K4 clDice/BIoU changes or single-seed "significant" contrasts.

## 1. Before the midway (Nov 2)

- [ ] **Tzu-tong:** run G2 from your own clone: `qsub scripts/qsub/g2_smoke.qsub`; pass = log ends with `G2_OK`
  (`docs/GETTING_STARTED.md` §6). Tick G2 in `PROJECT_STATE.md`.
- [ ] Team: decide whether the midway reports a holdout number; if yes, open holdout once for the main run
  (`DECISIONS.md` D003) and record date and commit.
- [ ] Team: fill the Result sections of E0b/E3 (Rocio) and E1/E2 (Philipp) from the generated tables.
- [ ] Team: update the experiment headers (E1/E2 still say "draft for team review"; E0/E3 dates vs first commit
  2138b35; E3 revised in 569d0da) — see KL-077.
- [ ] Team: say whether Outline H1 (global tokens ablation) was replaced by E1.
- [ ] Team: contribution log (who did what), required at midway.
- [ ] Team: midway text (question, method diagram, initial results, resource plan, ablations, risks,
  contributions). Claude supplies figures and tables only (course AI policy).
- [ ] Merge PR #7 (results tables) before PR #8 (report facts), so the pointers resolve.

## 2. After Nov 2

- [ ] Staff encoder: check its grid stride and decide whether to switch (plan 2026-10-14 "Switching encoders").
- [ ] Decide v2 (pinhole readout, KL-094; seeds for controls, KL-003) and freeze the recipe by G3 (Nov 8).
- [ ] Spatial-block bootstrap on the surviving contrasts (KL-004, Nov 6).
- [ ] Clean env rebuild + re-freeze (`DECISIONS.md` D005). G4 Nov 29: checkpoint frozen.
- [ ] Open limitations before the final report: `docs/KNOWN_LIMITATIONS.md` (status `open`).
