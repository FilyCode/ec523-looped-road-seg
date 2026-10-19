# Team to-do (from 18 Oct 2026)

Tick a box and add your name when you finish something. Details: `docs/superpowers/plans/2026-10-14-refiner-v1.md`
(plan), `PROJECT_STATE.md`, `docs/GETTING_STARTED.md`. `TEAM=/projectnb/ec523kb/students/phitro/team_shared`.

## Where we are

Four refiner runs are trained, but none is scored on dev yet. Scoring waits for item 1.

| Run | What it tests | Folder in `$TEAM/runs/` | Job |
|---|---|---|---|
| Main | looped refiner, K=4 training | `refiner_v1_s11` | 8149369 |
| Control A | same model, trained with K=1 only | `refiner_v1_k1_s11` | 8149370 |
| Control 2c | same model, fed y0 at every step (no feedback) | `refiner_v1_nofb_s11` | 8171438 |
| Control C | 4 separate cores instead of one shared core | `refiner_v1_untied_s11` | 8171751 |

Control B (one step with cap 16) is in Rocio's clone and not trained yet.

## 1. Blocks everything: write the pre-registration (whole team)

- [ ] Write and commit `experiments/E0_refiner_v1_midway.md` **before any dev evaluation runs** (`DECISIONS.md`
  D009: the prediction gates evaluation, not training). The git timestamp is the proof, so **push** it
  before the first evaluation job is submitted (a local commit is not proof). Do not run any
  command in section 3 before this is in git: seeing a dev number first voids the pre-registration.
  The four runs were trained before E0, so the report must say the predictions came after training
  but before evaluation (KL-077). Claude does not write this text (course AI policy). It needs (plan Task 11 Step 1):
  - [ ] hypothesis and your predicted numbers: A(1), A(4), A(4)−A(1), A(4)−A(0), and the change under
        the two staff ablations (`reset-state`, `no-mask-feedback`). A(0) is already known (= H0 dev A
        0.4646; section 3 checks it), so it is not a prediction;
  - [ ] what result would count against looping (e.g. the A(4)−A(1) interval includes 0);
  - [ ] a prediction per control: A (main K=4 vs control A K=1), 2c (scored with `no-mask-feedback`),
        C (main K=4 vs C K=4: does sharing one core matter?), B (main K=4 vs B K=1, once B exists);
  - [ ] known caveats to keep in mind when you predict: the first guess is a weak head (H0 dev A 0.4646,
        H0′ 0.4798; a gain should beat H0′); the per-step cap of 4 means control A cannot flip
        confident pixels (plan Status, "Final review F1"); control C trains without the 6-step batches the main
        run sees in ~10 % of batches (KL-071); main and control A started from a tree with uncommitted
        edits (KL-076).

## 2. Setup and code

- [ ] **Tzu-tong:** run G2 from your own clone: `qsub scripts/qsub/g2_smoke.qsub`; pass = log ends with
  `G2_OK` (`docs/GETTING_STARTED.md` §6). Tick G2 in `PROJECT_STATE.md`. (Philipp: job 8140986; Rocio:
  job 8152342, both done.)
- [ ] **Rocio:** push control B (cap 16) as a branch and open a PR into `main`. Your GPU checks passed
  (job 8171153, `$TEAM/runs/gpu_checks_capb/result.json`). Then: review, merge, train B.

## 3. After item 1 is committed and pushed: score on dev (GPU jobs; runtime not measured yet, `h_rt` 4 h)

Run from the repo root on the latest `main` (PR `feat/refiner-v1` merged 2026-10-18; older checkouts lack the
`ABLATION`/`VARIANT` options), only after item 1 is pushed. Set first:
`PY=/projectnb/ec523kb/students/phitro/envs/ec523-roadseg/bin/python`, `MAIN_EVAL=$TEAM/runs/eval_refiner_v1_s11_dev`.
The `$PY` steps (bootstrap, strata, gallery) are CPU work: run them in a batch or interactive job that
requests `-l avx2` (KL-075), not on a login node.

- [ ] Main: `qsub -v CKPT=$TEAM/runs/refiner_v1_s11/refiner_ema.safetensors,OUT=$MAIN_EVAL,KEEP=0:1:4,TRAIN_RUN=$TEAM/runs/refiner_v1_s11/run.json scripts/qsub/run_eval.qsub`
- [ ] Check: K=0 quality in `$MAIN_EVAL/report.json` equals H0's dev A 0.4646 (to ~1e-4). If not, stop.
- [ ] Staff ablations on main (after the main eval): `qsub -v CKPT=$TEAM/runs/refiner_v1_s11/refiner_ema.safetensors,OUT=$MAIN_EVAL scripts/qsub/run_ablations.qsub`
- [ ] Control A: `qsub -v CKPT=$TEAM/runs/refiner_v1_k1_s11/refiner_ema.safetensors,OUT=$TEAM/runs/refiner_v1_k1_s11/eval_dev,TRAIN_RUN=$TEAM/runs/refiner_v1_k1_s11/run.json scripts/qsub/run_eval.qsub`
- [ ] Control 2c: `qsub -v CKPT=$TEAM/runs/refiner_v1_nofb_s11/refiner_ema.safetensors,OUT=$TEAM/runs/refiner_v1_nofb_s11/eval_dev_nofb,TRAIN_RUN=$TEAM/runs/refiner_v1_nofb_s11/run.json,ABLATION=no-mask-feedback scripts/qsub/run_eval.qsub` (score is empty on purpose, KL-066)
- [ ] Control C: `qsub -v CKPT=$TEAM/runs/refiner_v1_untied_s11/refiner_ema.safetensors,OUT=$TEAM/runs/refiner_v1_untied_s11/eval_dev,TRAIN_RUN=$TEAM/runs/refiner_v1_untied_s11/run.json,VARIANT=untied scripts/qsub/run_eval.qsub` (first GPU run of this path, KL-074)
- [ ] Comparisons, in ONE call (each call rewrites `bootstrap.json`):
  `$PY scripts/paired_bootstrap.py --eval-dir $MAIN_EVAL --manifest splits/manifests/dev.json --compare $TEAM/runs/refiner_v1_k1_s11/eval_dev:1:4 --compare $TEAM/runs/refiner_v1_untied_s11/eval_dev:4:4 --compare $TEAM/runs/refiner_v1_nofb_s11/eval_dev_nofb:4:4`
- [ ] Strata per eval dir: `$PY scripts/strata.py --eval-dir <dir> --manifest splits/manifests/dev.json`
- [ ] Gallery: `$PY scripts/gallery.py --eval-dir $MAIN_EVAL --manifest splits/manifests/dev.json` (plan Task 11 Step 4).
- [ ] Fill the E0 table from the artifacts with a script, no hand-typed numbers (Claude can do this part).

## 4. Midway (Nov 2)

- [ ] Team decides whether the dev result is final for midway; only then open holdout, once
  (plan Task 11 Step 5). Record the date and commit in E0.
- [ ] Midway report, 1–2 pages: plan + what is done (team writes it).
- [ ] When the staff encoder arrives (Nov 2): check its grid stride (16?) and decide whether we switch
  (optional after the midterm; plan "Switching encoders").

## 5. Later

- [ ] Clean env rebuild + re-freeze (proposed 2026-11-03; owner and date still open, `DECISIONS.md` D005).
- [ ] G3 Nov 8: training recipe frozen. G4 Nov 29: checkpoint frozen.
- [ ] Open limitations to look at before the final report: `docs/KNOWN_LIMITATIONS.md` (rows with status
  `open`).
