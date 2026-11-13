# Team to-do / timeline (updated 11 Nov 2026, rrquiroz, from this branch)

`docs/history/plans/` (archived plans); current plan: `docs/superpowers/plans/2026-11-02-wave4.md` (wave 4,
closed on `main`, still "running" on this branch — branch note below). Ideas with status per item:
`docs/IMPROVEMENT_IDEAS.md`; open limitations: `docs/KNOWN_LIMITATIONS.md`. Facts for the report:
`docs/REPORT_FACTS.md`; generated numbers: `docs/RESULTS_TABLES.md` and `docs/figures/`.
`TEAM=/projectnb/ec523kb/students/phitro/team_shared`.

**How this file reads below Nov 2**: per-member attribution ("who did it") is given only through the midway
report (Nov 2) — that is where the evidence is unambiguous (commit authorship, named decisions, the G2 gate).
After Nov 2, the table follows the outline's own Week 5–10 plan and states only whether each planned item was
actually done, in progress, or not reached, in parentheses — not who specifically did it, since waves 4–5 were
explicitly declared "everybody participates, no role assignment" (D007) and the wave-4/5 track tables already
carry informal per-track ownership notes that drift (see the branch note).

## Branch note (read before editing docs further)

This branch (`feat/refiner-rrquiroz`) and `origin/main` have diverged since PR #25 ("Wave 4 close: CV, training
length, multi-copy tests, review corrections, wave-5 to-do", merged into `main` 2026-11-10, not yet merged here):

- **`main` has, and this branch lacks**: the CV epoch/stop-rule harness (`scripts/cv_epoch.py`), the multi-copy
  augmentation experiment (`copies` config), and a wave-5 to-do.
- **This branch has, and `main` lacks**: D035–D038 (encoder A/B closed, better-H0 closed, the reference refiner
  on clDice-mix H0 — negative result), D041 (DINOv3-L/16 full-length re-run, 2026-11-12), and the fix to
  `scripts/step_diagnostics.py` for RGB-readout runs (now KL-136, see below).
- **Both sides independently added KL-126 and KL-127 with unrelated content. Resolved on this branch
  (2026-11-12): this branch's duplicate rows were renumbered to the next free numbers on `main`** — the
  clDice-mix result KL-126 → **KL-132** (the gap `main` reserved for it), the RGB-readout diagnostics fix
  KL-127 → **KL-136** (next free past `main`'s KL-135). `main`'s own KL-126/KL-127 (CV runner rows) are
  unaffected; this branch never had them, so the merge should take `main`'s KL-126–135 rows as-is and add
  this branch's KL-132/KL-136 alongside.

## Timeline & Milestones vs. what actually happened

Planned focus and gates are the team's own outline (`handout/EC523_ProjectA_Outline.pdf` §4), written 2026-10-05,
before any work started.

| Week | Dates | Planned focus (outline, written before the work) | Gate | Through the midway: who did it | After the midway: actual status |
|---|---|---|---|---|---|
| 1 | Oct 5–11 | Environment, tests, smoke test, data audit; memory profile at 512/1024 px; fix crop size | G1: audit + memory table in repo | Scripts committed under Philipp's account (`scripts/data_audit.py`, `scripts/memory_table.py`, 2026-10-16); **D007 explicitly assigns no individual role for G1** ("done by committed scripts"). Crop size fixed to full 1024 px tile (D008). | — |
| 2 | Oct 12–18 | `model.py` v1; corrupted-GT generator; overfit-8 crops; compliance tests in CI | G2: end-to-end run passes for all 3 members | `cli/submission/refiner.py` / `model.py` v1 committed by Philipp (D004, 2026-10-15). G2: **Philipp** passed on his own account (job 8140986, 2026-10-16); **Rocio** passed on her own account (job 8152342); **Tzu-tong had not run it by the midway, and still had not as of today (11 Nov)** — this is stated plainly in `PROJECT_STATE.md`'s own Gates table, not an inference. Corrupted-GT pretraining (outline "Should do") was **never built** (`docs/KNOWN_LIMITATIONS.md` KL-002: "not run"). Compliance tests exist as pytest (`tests/test_train.py` prefix-consistency, core-identity), but no CI workflow runs them — only a secret scanner is in `.github/workflows/`. | — |
| 3 | Oct 19–25 | First real training; first K-sweep and failure gallery; draft proposal | "Refiner beats its input on dev" | Main run + control A (matched one-step) trained and committed by Philipp (D006). Control B (one-step, cap 16) **built, GPU-checked and trained by Rocio in her own clone** (D006, D010; job 8171153), later ported into the shared `$TEAM` runs. Control C (4 untied cores) designed by the owner (Philipp, 2026-10-18) and trained (job 8171751). Control 2c (retrained no-feedback) added by the owner. The pre-registration doc `experiments/E0_refiner_v1_midway.md` has commits from both Philipp (2026-10-25) and Rocio (2026-10-23). | — |
| 4 | Oct 26–Nov 1 | Midway report: question, H1, method diagram, initial results, resource plan | Nov 2: proposal + midway | Team-authored report; **Philipp** uploaded the package to Gradescope (2026-11-02, `docs/MIDWAY_HANDIN.md`). Global tokens (outline's "H1 variant") turned out to be built into the default architecture from the start (`n_global=4` in `roadseg/v2.py`), not a separate ablation arm — **this is still an open, unresolved question in the repo's own to-do** ("say whether Outline H1 was replaced by E1"), not something I'm resolving here. | — |
| **—** | **Nov 2** | **Midway submission** | **Proposal + midway due** | Strip-refiner model submitted (D020); holdout kept closed for the midway (D019/D020). **This is the attribution cutoff below.** | — |
| 5 | Nov 2–8 | *Planned:* "Switch to staff baseline once released; fine-tune short LR/width sweep." G3 (Nov 8): recipe frozen. | G3 (Nov 8): recipe frozen | — | **Not done as planned.** No staff baseline was ever released to switch to. The team replaced this week's plan with wave 4 (test every allowed idea, cheapest first; D025), and explicitly dropped the Nov 8 "G3" freeze date as "the team's own outline date, not a staff deadline" (D025). RGB readout and colour/grid-flip enrichment were built and screened this week instead (D031/D032 — **done**, just not the planned task). |
| 6 | Nov 9–15 | *Planned:* "Controls 2a–2c, 3a, H1 variant; report skeleton and plot scripts." Gate: all control runs launched. | All control runs launched | — | Controls 2a/2b/2c and 3a/3b (untied) were **already run in week 3**, ahead of this planned slot (D006/D009). Report skeleton and plot scripts (`docs/RESULTS_TABLES.md`, `docs/figures/`) — **done**. This wave's actual work (in progress as of today, 11 Nov, inside this same week): encoder A/B (D035, **done**, closed — no switch), H0 improvements (D036/D038, **done**, closed negative), W-loop candidates (D037, pre-registered, **not yet trained**). |
| 7 | Nov 16–22 | *Planned:* "Seeds; stress and urban/rural breakdowns; failure analysis." Gate: every table has numbers. | Every table has numbers | — | Substantially **done already, earlier than planned**: the 3-seed rule (D014), urban/rural and stress breakdowns (`scripts/stress_regions.py`, `scripts/width_recall.py`), and failure analysis (KL-018, the empty-first-guess investigation, E4 gate test) were all built and run across weeks 3–6, not concentrated in this week. **Not yet started**, as of today: the wave-5 stress-robustness track (per-corruption-family sweep with a connectivity measure) and the W-loop candidate runs (D037). |
| 8 | Nov 23–29 | *Planned:* "Buffer (Thanksgiving Nov 26); retrain only if an ablation forces it." G4 (Nov 29): checkpoint frozen. | G4 (Nov 29): checkpoint frozen | — | **Future — not yet reached** (today is 11 Nov, within week 6). D025 already signals this date will likely move: "no fixed recipe-freeze date... a fixed model in about 2–3 weeks from Nov 2", i.e. roughly Nov 16–23, and G4 in `PROJECT_STATE.md`'s Gates table reads "set by the owner after the final recipe" — not yet set. |
| 9 | Nov 30–Dec 6 | *Planned:* "Final leaderboard entry; full report draft." Gate: draft reviewed by all. | Draft reviewed by all | — | **Future — not yet reached.** |
| 10 | Dec 7–10 | *Planned:* "Slides; fresh offline reproduction; contribution log." Gate: dry-run presentation. | Dry-run presentation | — | **Future — not yet reached.** |
| — | Dec 11–13 | Study period — nothing due | — | — | — |
| Final | Dec 14–18 | Presentation, report, code, weights | Final submission | — | **Future — not yet reached.** |

## 1. Midway (Nov 2) loose ends — still open

- [ ] **Tzu-tong:** run G2 from your own clone: `qsub scripts/qsub/g2_smoke.qsub`; pass = log ends with `G2_OK`
  (`docs/GETTING_STARTED.md` §6). Tick G2 in `PROJECT_STATE.md`. Carried since week 2 (table above) — still the
  one Must-do row from before the midway with nobody's completed run recorded against it.
- [ ] Team: fill the Result sections of E0b/E3 and E1/E2 from the generated tables.
- [ ] Team: update the experiment headers (E1/E2 still say "draft for team review"; E0/E3 dates vs first commit
  2138b35; E3 revised in 569d0da), see KL-077.
- [ ] Team: say whether Outline H1 (global tokens ablation) was replaced by E1 (open since the table above).
- [ ] Team: contribution log (who did what), required in the final report.
- [ ] Ask staff how a submission with its own encoder is scored (`docs/STAFF_ANSWERS.md`: own encoder is eligible;
  confirm the details).

## 2. Wave 4 plan (Nov 2–10) vs. done

Plan: `docs/superpowers/plans/2026-11-02-wave4.md` (tracks T0–T10). Status, by plan item, not by person:

- [x] Window-4 attention, post-processing sweep, 10-epoch short-screen protocol, step counter, RGB readout,
  on-the-fly enrichment, per-epoch curve (T0–T6, T9) — **done**: RGB readout CONFIRMED (D031), colour-only
  enrichment REMOVABLE on top of it (D032); full Results in the wave-4 plan.
- [x] Region folds + leak-size check (T7) — **done** (N1 +0.024 A, KL-005).
- [x] Encoder A/B on a shard (T8) — **done**, closed (D035, no switch this wave).
- [x] Cross-validation design over all 4191 tiles (T10) — **done** on this branch (D033, `splits/cv5_v1.json`);
  **the CV runner/epoch-stop-rule itself is done on `main` only** (KL-126–130 there) — reconcile before merging.
- [ ] DINOv3 licence + HF token — **not done**; only needed again if the DINOv3-L result (D035) is revisited.
- [ ] Decide the final recipe; one holdout-equivalent comparison via the CV (D034); port into `cli/submission/` —
  **not done** (depends on wave 5 finishing first).
- [ ] Spatial-block bootstrap on the surviving contrasts (KL-004) — **not done**; the cluster-bootstrap code
  exists (`scripts/contrast_bootstrap.py --blocks`) but hasn't been run on the wave-4/5 contrasts.
- [ ] Clean env rebuild and re-freeze (D005) — **not done**; owner and date still open (`PROJECT_STATE.md` O4).

## 3. Wave 5 plan (owner call 2026-11-09: loop improvements, other architectures, encoder, post-processing,
stress robustness, before a final model) — plan vs. done

- [ ] Stress tests: score the current recipe under staff stress corruptions and further perturbations
  (JPEG, gamma, noise, rotation, scale), per domain and per K — **not started**.
- [ ] Loop-improvement literature pass (step-wise deep supervision, adaptive halting, state normalisation,
  stochastic depth over steps, train-K vs test-K) — **not started as a literature pass**; note the project
  already has three of these mechanisms pre-registered as runnable candidates (D037: `delta_gate`, `random_k`
  kmax 8, `cldice_from_step=2`), so this task should rank *additional* candidates, not re-propose these three.
- [x] Encoder A/B — **done**, closed negative-to-ship (D035; see table above).
- [x] H0 improvements — **done**, closed negative (D036/D038; see table above).
- [ ] Train the three pre-registered D037 W-loop candidates (`w5s_deltagate`, `w5s_randk8`, `w5s_cldice2`), 10
  epochs, 3 seeds each, against `w5s_ref` + 2 placebos; re-judge any pass at full length — **not started**
  (predictions registered, memory-smoked: worst case 39.3 GiB, mitigated with `grad_accum: 2`).
- [ ] The D037 gt-injection probe for `delta_gate` specifically (predicted +0.08 on the K4
  quality-under-injection delta) — **not started**.
- [ ] KL-132 follow-up: a matched, clDice-mix eval-time K0 baseline, to separate "clDice-mix H0 is bad" from
  "this wiring mismatched train/eval y0" — **not started**, lower priority.
- [ ] `scripts/w3_arms.py` reads an rrquiroz-only path at import time, which blocks the test suite for other
  accounts (job 8543481 on `main`) — **not fixed**; move the weights file to `$TEAM` or read it lazily.
- [ ] Which 1-SE CV stop-rule to use (paired vs. the ESL textbook unpaired rule — they disagree, epoch 33 vs.
  28); the fold-0 CV anomaly (refiner scores below its own K0 first guess on fold-0 rural tiles for most of
  training); the dev-loss-rise diagnostic; post-processing of the K4 hole lattice (~111 holes/tile) — all
  **not started on this branch** (these exist as `main`-only KL rows, KL-127–130 there; this branch's own
  former KL-127 was renumbered to KL-136, see the branch note).
- [ ] Pick one "other architecture" candidate from `docs/IMPROVEMENT_IDEAS.md` §5 not yet tried at full length
  on the current RGB+enrichment base — **not started**.

## 4. Suggestions — what the open tracks point to next

These follow from what is already measured, not new ideas from scratch; stated as open tracks, not assigned to
a person, since wave 4/5 explicitly carries no role assignment (D007):

- **W-loop track**: the three pre-registered candidates target the project's actual open question — A4 − A1 ≈ 0
  and a perfect y0 decays to ~0.70 by K4 (P3) — more directly than anything else on the table, so running them
  is the highest-value next step here. If `delta_gate`'s gt-injection probe shows the predicted protection
  effect but the aggregate score still doesn't clear the removable bar, that is itself worth writing up (the
  mechanism works narrowly, on P3-style tiles, without moving the general score), not only on a pass. KL-018's
  empty-first-guess gap is a natural companion: E4 already narrowed it to a reach/confidence-vs-gate question,
  and the registered next probe (a mild-background + seed control) touches the same mechanism as `delta_gate`.
- **Stress-robustness track**: pairs naturally with KL-019 (width-binned recall has no connectivity measure, so
  a gain there can't be attributed to better geometry vs. more area) — a stress sweep that also reports
  connectivity per corruption family answers two open questions in one pass. KL-023 (GPU checks only ever ran
  rural tiles) is a cheap, bounded task to clear before the larger sweep, and G2 (still unticked since week 2)
  should go out immediately since it blocks nothing but has sat open the longest of any item in this file.
- **CV/stop-rule track**: the fold-0 anomaly and the dev-loss-rise diagnostic are both about whether the CV stop
  rule is trustworthy or driven by one unusual fold — worth resolving before fixing the final epoch count, since
  every CV candidate (D033) inherits whichever rule wins. The K4 hole-lattice post-processing is a cheap,
  independent, CPU-only track that doesn't block anything else.
- **Architecture track**: `docs/IMPROVEMENT_IDEAS.md` §5 lists several ideas with literature evidence but no arm
  run yet at full length on the current RGB+enrichment base (e.g. axial attention was only tested inside the
  older one-change screen, not combined with it).

## 5. Report (team)

- [ ] Fill the Result sections of E0b/E3 and E1/E2 from the generated tables.
- [ ] Update the experiment headers (E1/E2 still say "draft for team review"; E0/E3 dates vs first commit
  2138b35; E3 revised in 569d0da), see KL-077.
- [ ] Say whether Outline H1 (global tokens ablation) was replaced by E1.
- [ ] Contribution log (who did what), required in the final report.
- [ ] Spatial-block bootstrap on the surviving contrasts (KL-004).
- [ ] Clean env rebuild and re-freeze (D005; owner and date open, `PROJECT_STATE.md` O4).

## 6. Final package (before Dec 14), carried from the archived hypotheses plan

- [ ] Fresh offline run of the exact staff command with the same weights at all K.
- [ ] Run manifest linking every reported number to seed, checkpoint and job; parameter table; method diagram.
- [ ] Report and slides in the course templates (team), with limitations, contributions and AI/code-use disclosure.
- [ ] Leaderboard submissions (policy from staff); nominate one checkpoint.
- [ ] Final model: recipe and stop rule from wave 5, trained on all labelled data, one holdout-equivalent
  comparison vs. the midway model (D003/D034).
- [ ] Remove finished worktrees under `/projectnb/ec523kb/students/phitro/worktrees/`; decide on the
  `refiner_v1_capb_s11/eval_dev_dirty_8259077` dirty-tree eval (15 GB).
