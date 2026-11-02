Status: Archived 2026-11-02: done (pinhole measurement job 8278873, docs/RESULTS_TABLES.md section 5d).

# Report readiness wave (2026-10-25 → before Nov 2)

Source: wave-end review of 2026-10-25. Findings files (config repo
`.superpowers/findings/2026-10-25/`): `ec523-domain-review.md`, `ec523-anomaly-hunt.md`,
`ec523-critic-calculations.md`, `ec523-alignment.md`, `ec523-docs-sync.md`, `ec523-lean.md`, triage
`ec523-pragmatism.md`.

## What the review established

- Every reported number re-derives exactly from the raw pooled counts (critic: APPROVED).
- Seed dependence: all between-model CIs that exclude zero use main s11, the best main seed. With s12 or s13
  as main, main − cap16k4 changes sign, and the E3 interaction shrinks 2–4x (−0.0079 / −0.0041 / −0.0018, points).
- Pinhole artefact: from K1 on, refiner masks contain ~4 px holes at fixed offsets (4–5, 10–11) inside each
  16 px token. Controller check on 25 random main s11 dev tiles: holes ≤ 16 px K0 1, K1 1268, K4 3856, K8 6632.
  On samples, the holes account for the skeleton-precision gain and most of the BIoU fall after K1. Full-set
  size: not measured yet (T2).
- H0′ (head retrained with the refiner loss, A 0.4798, not staff-scored) reproduces about half of A4 − A0.
- 2c is also a reach-4 control: its output never moves more than 4 logits from y0.
- Handout §10 gaps: no quality-vs-time figure; gallery selected by outcome, not unselected; no blur contrast.
- Midway gaps: no method diagram; no contribution log (team).

## Tasks

| # | Task | Owner | Status |
|---|---|---|---|
| T1 | Seed swap: main s12/s13 in place of s11 for main-vs-controls (paired_bootstrap) and E3 (contrast_bootstrap). Jobs 8278847–8278850 → `analysis_2026-10-25/`. E2 per seed: stress evals K0/1/2/4 for s12/s13 (GPU jobs 8278851/2 → `<run>/eval_dev_e2stress`), then stress_regions per seed | Claude | done (E2 s12/s13: jobs 8279529/8279530) |
| T2 | Pinhole measurement on all 1112 dev tiles: raw vs filled (≤16 px and ≤256 px) A, IoU, clDice, skeleton P/R, BIoU, hole counts, offsets mod 16; all arms, K 0/1/2/4/8. New script + CPU job | Claude | done (`pinholes.json`, job 8278873; §5d) |
| T3 | results_tables: seed-swap section; single-seed contrasts print "sign holds on k/3 main seeds", never a bare `significant=True`; E2 per-seed rows; blur contrast rows; H0′ row (point, labelled not staff-scored); NA row instead of a silent skip (lean F10). k_curve: quality-vs-seconds figure | Claude | done (PR #7, #10; E2 vs A/2c per-seed rows in the render PR) |
| T4 | Unselected gallery (seeded random tiles, K0/1/4/8 panels) and a pinhole crop panel; method diagram figure drawn from the code (captions are the team's) | Claude | done (PR #9; captions are the team's) |
| T5 | REPORT_FACTS pass: arm table columns reach / train compute / step-1 loss weight; 2c reach; H0′; 189/436 empty-y0 rural tiles; A/B scores at K ≥ 2 out of regime; "quotable for midway" section; fix section names, B eval commit, k_curve description | Claude | done (PR #8; §8b quotable list in the render PR) |
| T6 | KNOWN_LIMITATIONS: correct stale rows (KL-003, -008, -017, -018, -022, -025, -077 and others in docs-sync B1–B13); add deferred rows from the triage | Claude | done (PR #8, #10; KL-095 updated in the render PR) |
| T7 | TEAM_TODO refresh (stale eval path, "none is scored") | Claude | done |
| T8 | PROJECT_STATE and DECISIONS updates (docs-sync C1–C5 text) | Claude drafts, owner approves | done (owner-approved, 25 Oct) |
| T9 | Team items: experiments/*.md headers and dates, whether Outline H1 (global tokens) was retired for E1, contribution log, holdout decision (D003), merge order (#7 before #8) | team | open |

## Deferred (registered as KL rows in T6; trigger: the staff encoder on Nov 2 or G3 Nov 8)

GPU seeds for the single-seed controls; the empty-y0 gate test (anomaly F3); a reach-matched no-feedback
control; scoring H0′ through the staff path; spatial-block bootstrap (KL-004, Nov 6, on the contrasts that
survive T1); a v2 readout that removes the pinholes (decide at G3, fold into the staff-encoder retrain).

## Rejected

Lean refactors without a correctness gain (~45 lines); hole filling inside the submission.
