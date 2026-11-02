# Work distribution — tasks, owners, deadlines

**Status**: proposal (pending). Claim or swap rows freely.
**Prepared**: 2026-11-02 (rrquiroz). **Basis**: `origin/main` `a804618` (contains `feat/wave3` in full),
the wave-4 plan `docs/superpowers/plans/2026-11-02-wave4.md`, `docs/IMPROVEMENT_IDEAS.md`,
`docs/KNOWN_LIMITATIONS.md`.

§1 is written to drop into the report's **§5 Approximate Timeline**: task, person in charge in
parentheses, deadline. §2–§5 are the backing detail — what each task actually involves.

**How to use**: take a row, put your name in it, tick it when the artifact exists. Every reported number
needs a committed script plus an output artifact with seed, git hash, GPU-hours and peak memory
(`CLAUDE.md`). Every control gets a written prediction **before** it is evaluated (D009).

---

## 1. Timeline (report §5 format)

| Task | Deadline |
|---|---|
| Midway submission with strip refiner (Philipp) | 11/02/26 (done) |
| Finish screen and leave-one-out tests (Philipp) | 11/13/26 (done) |
| Judge the 10-epoch short screen: run the controls, decide step counter, RGB readout and enrichment (Philipp); end-to-end pipeline run from own clone, G2 (Tzu-tong); land the empty-first-guess analysis and recount the Train-rural rate (Rocio) | 11/09/26 |
| Full-length runs of the surviving arms and the window-4 arm (Philipp); region-fold leak check, then regenerate the training first guess (Tzu-tong); build and test the cross-validation harness (Rocio) | 11/16/26 |
| Fix final recipe; train three seeds (Philipp); per-epoch dev curve to fix the epoch count (Tzu-tong); extra seeds for the one-step and no-feedback controls (Rocio) | 11/23/26 |
| Required diagnostics re-run on the final model (Philipp); hole audit, urban GPU checks and the connectivity measure (Tzu-tong); spatial-block bootstrap and the failure analysis of missed thin roads (Rocio) | 11/30/26 |
| Final model trained on all labelled data; freeze checkpoint (Philipp); clean environment rebuild and re-freeze, submission packaging check (Tzu-tong); five-fold neighbourhood cross-validation over all 4191 tiles (Rocio) | 12/07/26 |
| Report and presentation (all three) | 12/14 – 12/18/26 |

**Change against the current report draft**: the row that read *"Single holdout run; freeze checkpoint"*
is now *final model on all labelled data + five-fold cross-validation*. D030 (professor, 2026-11-02)
allows all labelled data and amends D003: the holdout is no longer kept closed, no untouched test set
remains, and the reported estimate is the cross-validation score. The report text needs the same change
wherever it promises an untouched holdout.

Dates follow the existing draft. D025 removed the fixed recipe-freeze date (the Nov 8 "G3" and Nov 29
"G4" were the team's own outline dates, not staff deadlines) and set "a fixed model in about 2–3 weeks"
from 2026-11-02, which is consistent with the 11/23 row.

---

## 2. Lanes

The split follows the kind of question each task answers, so two people rarely touch the same file.

| Lane | Question it answers | Owner |
|---|---|---|
| **Recipe search** | Which architecture and training recipe scores best? | Philipp |
| **Evidence and statistics** | Does a result hold — across seeds, across space, out of sample? | Rocio |
| **Pipeline integrity and data** | Does the machinery do what we claim, on data we understand? | Tzu-tong |

Reference points (dev staff score, mean over seeds 11–13): midway model `strip` 50.12; `k_final` 50.52;
wave-3 pooled controls C = 50.557 (n 9); wave-4 reference `w3_gridd4` **51.279**.

---

## 3. Wave-4 tracks

Decision rules: full-length arms use the D021 rule (pooled controls = reference + 2 placebos, 3 seeds
each; confirmed = every seed above C, m − C > 0.25 and > 2 SE); 10-epoch arms use the D026 "not worse"
bar (mean ≥ control − 0.25, no seed below control − 0.50).

| # | Track | GPU | Status | Owner |
|---|---|---|---|---|
| T0 | `w4_window4` (gridd4 + attention window 4) + two placebos on gridd4, 3 seeds | ≈ 16 GPU-h | running, not judged: s11 51.528, s12 51.334, s13 running; placebos draw s11 51.358 / s12 51.169, param s11 51.310 (job 8396519) | Philipp |
| T1 | Post-processing sweep + 30-worst-tiles gallery | 0 (CPU) | **done** — no lever, ship raw (D029, job 8396573) | — |
| T2 | Port `k_final` into `cli/submission/` | eval only | **done** (KL-100, 24f4994, merge 5054c83); bit-exact job 8396638 pending | Philipp |
| T3 | 10-epoch short-screen protocol, 3 seeds, vs 10-epoch controls | ≈ 0.6 GPU-h per run | running; **controls job 8396654 has not run, so no arm below is judged** | Philipp |
| T4 | Step counter in `z` (embedding of min(t, 8) on the global tokens) — newly allowed by D024 | via T3 | built (f00ecf0); `w4s_stepcount` queued (job 8400674) | Philipp |
| T5 | RGB readout (3→16 conv stem on the 1024² tile, joined before the 3×3 smoother) — newly allowed by D024 | via T3 | built (b666538); 10-epoch 50.610 / 50.686 / 50.549 (job 8399231); peak 30.05 GiB (KL-116) | Philipp |
| T6 | On-the-fly input enrichment: every change on every training image, random strength, real re-encoding (D027) | via T3 | built (fa6becf); 10-epoch 50.044 / 49.912 / 49.759 (job 8398450); cost 0.73 s/step vs 0.74 cached | Philipp |
| T7 | Region folds → regenerate the training first guess → better H0 | ≈ 1 + 5.4 + H0 | folds built, **not merged** (`feat/w4-folds` `53bde44`); N1 leak job 8397714 pending | Tzu-tong (N1, KL-005), then Philipp (H0) |
| T8 | Encoder A/B on a ~900-tile shard: DINOv2 last layer vs last 4 vs DINOv3-B | ≈ 10 GPU-h | blocked: needs the owner's DINOv3 licence acceptance + HF token | Philipp |
| T9 | Per-epoch dev curve on gridd4 s11 (snapshot every 3 epochs) to fix the epoch count | ≈ 2 GPU-h | planned, after T3 | Tzu-tong |
| T10 | **5-fold neighbourhood cross-validation over all 4191 tiles** for the final 2–3 candidates; folds from abutment neighbourhoods, balanced by domain; final model on all data (D030) | ≈ 9 GPU-h per candidate | **design — not started** | Rocio |

T10 is the largest unstarted item: D030 made it the project's final evaluation protocol, replacing the
closed holdout, so it needs a fold builder over all splits, a CV runner, aggregation and tests.

---

## 4. Evidence and statistics — Rocio

| Item | What to do |
|---|---|
| **Land `feat/refiner-rrquiroz`** | 5 ahead, 0 behind; merges clean into `main`. `scripts/empty_first_guess.py`, its qsub and `tests/test_empty_first_guess.py` (16 tests) exist on no other branch, as does the expanded KL-018 row |
| **KL-018 follow-ups** | Recount the Train-rural rate through `scripts/empty_first_guess.py` so both sides come from one committed script; **KL-098**: split the strata "empty first guess" row by GT road presence (203 of 392 empty rural tiles have no GT road) |
| **KL-003** | More seeds for controls B / 2c — with main s12 or s13 in place of s11, main − cap16k4 changes sign and the E3 interaction shrinks 2–4× |
| **KL-004** | Spatial-block bootstrap on the abutment graph; dev and holdout abut (477/1077 edge matches), so plain tile bootstrap CIs are too narrow. `splits/abutment_v1.json` now exists (D028), which makes this cheaper than when it was filed |
| **KL-087 / KL-089 / KL-093** | Control B's second eval path (`run_eval_capb`); the cap16k4 dirty-tree provenance; E2 comparing control B at K4, outside its trained regime |
| **E0b / E3 Result sections** | Fill from the generated tables (`docs/TEAM_TODO.md` §1) |

---

## 5. Pipeline integrity and data — Tzu-tong

Ordered. Row 1 gates the rest; nothing here needs wave-3/4 context.

| # | Item | What to do |
|---|---|---|
| 1 | **G2** | `qsub scripts/qsub/g2_smoke.qsub` from your own clone; pass = the log's last line starts `G2_OK`. Post the job id, tick the G2 row in `PROJECT_STATE.md`. Read §6 first |
| 2 | **KL-034 + KL-029** | Error paths with no tests: adapter `ValueError`s (non-square, grid mismatch), the preprocess-mismatch refusal, `cache.read` raising `CacheMismatch` rather than `AttributeError`/`SafetensorError`, and the CPU-bf16 hole that lets a CPU-built cache carry a GPU cache key. Pure CPU, no data, no GPU |
| 3 | **T7 / N1 → KL-005** | Read out leak job 8397714; if it shows no leak effect the new baseline is skipped. The current fold rule `int(stem)//64 % 2` is not spatial — 1808 of 3612 abutting Train pairs straddle folds |
| 4 | **KL-019** | Connectivity measure for width-binned recall. Roads narrower than one 16 px token (51% of rural skeleton) have recall ≤ 0.26; E1 reports width-binned recall but no connectivity measure, so a gain cannot be attributed |
| 5 | **KL-023** | `scripts/gpu_checks.py` ran rural-only (`trn[:8]`, `dev[:2]`, `dev[:4]` over a sorted split), so overfit8 and the memory numbers say nothing about urban. Re-run on an urban subset |
| 6 | **T9** | Per-epoch dev curve on gridd4 s11, snapshot every 3 epochs, scored on dev — fixes the epoch count for everyone |
| 7 | **KL-057, 058, 060, 062, 063** | `strata.py` silently drops any domain that is not urban/rural and raises a bare `KeyError`; `memory_table.collect` does not catch `OSError`; `data_audit` drops labels ≥ 8 and prints `AUDIT_DONE` even when a check fails. Five small test+fix pairs |

Stretch: **KL-041** (no non-square positive test; the `f*0.5` test leans on a nonzero conv bias),
**KL-043** (holdout guard is name-only — a symlink or copy passes), **KL-064** (known `fork()`
DeprecationWarnings in `test_train.py`).

---

## 6. Two stale pointers to fix first

1. **`docs/GETTING_STARTED.md` §6 points at a branch that no longer exists.** Lines 6, 168 and 250
   reference `feat/refiner-v1`, which is `gone` upstream; line 168 is the literal instruction
   `git checkout feat/refiner-v1`. Anyone following §6 fails at step (a), before reaching `qsub` — so
   this blocks row 1 of §5. Commit `acef165` ("GETTING_STARTED … stale lines") did not fix these three.
   **Fix: point §6 at `main`.**
2. **KL-005 cites `feat/w4-folds` `53bde44`, which is not on the remote.** After a `--prune` fetch the
   branch is absent and `main` does not contain the commit, so D028's abutment matcher, 55-component
   fold assignment and region fold heads (jobs 8397668, 8397715) appear to exist only on a local clone.
   Worth pushing before T7 is built on top of it.

---

## 7. Still unowned

| Item | Note |
|---|---|
| **O4** — clean env rebuild and re-freeze (D005) | Owner and date open (`PROJECT_STATE.md` O4). `env/requirements-lock.txt` is a freeze of the live env, not a clean rebuild: it lists 13 jupyter packages `environment.yml` lacks. Placed on the 12/07 row above |
| **KL-007** | Owner column reads "whoever packages": `cli/submission/model.py` uses a package-absolute import and works only with `cli/` on `sys.path`. Placed on the 12/07 row above |
| **KL-094, KL-096, KL-097, KL-099** | Owner `team` |
| Ask staff how a submission with its own encoder is scored | `docs/TEAM_TODO.md` §1 |
| Owner: DINOv3 licence acceptance + HF read token | Blocks T8 |

---

## 8. Reference — what the testing tracks are

| | What it is | Where |
|---|---|---|
| **Our pytest suite** | 48 files, ~790 tests (job 8397738). `testpaths = ["tests"]` in `pyproject.toml`. `tests/conftest.py` puts the repo root and `cli/` on `sys.path` and restores `torch.use_deterministic_algorithms` (staff `predict.main` sets it globally and never resets). Run `python -m pytest tests -q` in a qsub job or the env, never a login node | `tests/` |
| **Staff suite — not ours** | 27 tests, 2 files: `cd cli && python -m unittest discover -s tests`. `CLAUDE.md` hard rules forbid editing it; we wrap, never modify | `cli/tests/` |
| **Registered experiments** | E0–E3, controls A/B/C/2c, the v2 screen, waves 2–4. Each needs a pre-registered prediction before evaluation (D009) | `experiments/`, `$TEAM/runs/` |
| **G2 gate** | "End-to-end run passes for all 3 members" (D007: no role assignment; each member runs it from their own SCC account and own clone). `qsub scripts/qsub/g2_smoke.qsub`, one L40S, 1 h, `set -euo pipefail`: our pytest suite, the staff 27, then `scripts/g2_smoke.py` — the full staff runner/evaluator/scorer at K=0,1,2,4 plus stress K=4 on the first 8 dev tiles with an **untrained** refiner. Pass = last line starts `G2_OK`; the score is not a result | `scripts/qsub/g2_smoke.qsub`, `docs/GETTING_STARTED.md` §6 |

**Contract change to know about (D024, TA 2026-11-01):** the RGB image may enter as features, a step
count may live in `z`, and mask post-processing is allowed — the runner still never passes the total K.
Tests written against the old "no total-K or step-index input" wording need `docs/STAFF_ANSWERS.md` first.
