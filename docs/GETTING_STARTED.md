# Getting started — EC523 Project A

> HISTORICAL snapshot (October 2026; setup and environment steps still apply): written before the recipe freeze. For the final model read PROJECT_STATE.md and docs/REPORT_FACTS.md section 0.

What this project is, what we already have, how the pieces fit, and what to do next.
Written for someone new to the topic. Deeper detail: `handout/project_a.pdf` (the rules) and
`handout/EC523_ProjectA_Outline.pdf` (our plan). Snapshot of 2026-10-06; whole file re-checked
against the repo on 2026-10-18 (branch `feat/refiner-v1`, HEAD `dc6d8ea`).

**New on the team? Go to §6 "Your first day / G2"** and work through it step by step.

---

## 1. The project in one paragraph

We get satellite images (1024×1024 pixels, ~0.3 m per pixel) and must mark which pixels are
**road**. Staff give us a frozen "baseline" network that already makes a first guess. Our job
is a small **refiner**: a transformer that looks at the image features and the current guess,
and improves the guess. The twist: the *same* refiner (same weights) is applied **K times in
a loop** — guess, revise, revise again. Staff run our model at K = 1, 2 and 4 (and 0, 6, 8 for
diagnosis). The research question: **when does re-applying the same update repair mistakes
(gaps in roads, false bridges, blurry edges), and when does it create new ones?**

Grading: 85/100 points are the research (proposal, midway, report, code, presentation);
15 are the leaderboard, and any valid entry already earns 10. Science first, score second.

## 2. Concepts you need (5 minutes)

| Term | Meaning here |
|------|--------------|
| **Segmentation** | One label per pixel. Ours is binary: road / not road. |
| **Logit `y`** | Unbounded score per pixel. `sigmoid(y)` = road probability; road if ≥ 0.5 (fixed, we cannot tune it). `y` is a `[B,1,H,W]` map. |
| **Features `f`** | What the frozen staff encoder outputs for an image. Computed once, reused every step. |
| **Token** | A vector of length `d` describing one patch. A 1024² image at 1/16 resolution = 64×64 = 4096 tokens. |
| **State `z`** | The refiner's memory: a bank of tokens `[B,N,d]` carried from step to step. Not weights, not a mask. |
| **Core** | The shared transformer block(s). One module, called exactly once per step. |
| **K** | Number of refinement steps. The runner decides it; our model never sees it. |
| **Prefix consistency** | Steps 0–2 of a K=4 run must equal a K=2 run bit for bit. So: no step counters, no randomness at inference. |

One step of the loop:

```
f, y0 = frozen_baseline(image)            # staff, frozen
z0    = model.initialize(f, y0)           # ours, must NOT call the core
for t in range(K):                        # staff runner owns this loop
    z, y = model.step(f, z, y)            # ours: tokenize y, fuse with f and z, core once, decode new y
prediction = sigmoid(y) >= 0.5
```

**Metrics** (all in [0,1], pixel counts pooled over all images before dividing):
- **Road IoU** — overlap of predicted and true road area.
- **clDice** — do the road *centerlines* match? Punishes gaps and false branches that IoU barely notices.
- **Boundary IoU** — overlap of 3-pixel edge bands; punishes roads that are too fat or thin.
- `A = 0.5·IoU + 0.3·clDice + 0.2·BIoU`
- `Score = 100·(0.2·A(K=1) + 0.2·A(K=2) + 0.4·A(K=4) + 0.2·A(stress, K=4))` — "stress" = the
  same images with an artificial shadow, occlusion or blur.

## 3. What we have

### Code — `cli/` (staff starter kit, imported unmodified)

| File | Owner | What it does |
|------|-------|--------------|
| `submission/model.py` | **us** | Entry point: `build_refiner` returns `LoopRefiner` from `submission/refiner.py` (window-attention core, d=192, depth 3, 4 global tokens, full-resolution decode). |
| `baseline.py` | staff | Frozen baseline adapter. Contains only `DemoBaseline` (a brightness trick, 5 feature channels at 1/16 resolution). The real one is not released yet. |
| `predict.py` | staff | The official runner: loads baseline + our checkpoint, runs exactly K steps, checks the core is called once per step and weights don't change, writes probabilities + `run.json`. Sets `torch.use_deterministic_algorithms(True)`. |
| `metrics.py` | staff | Exact IoU / clDice / Boundary IoU from the handout. |
| `evaluate.py` | staff | Scores one run (one condition, one K) against labels, given a manifest. |
| `score.py` | staff | Combines four evaluation reports into the leaderboard score. |
| `make_stress.py` | staff | Makes the shadow / occlusion / blur versions. We may reuse its functions for augmentation (never with seed 523). |
| `make_demo.py`, `smoke_test.py` | staff | Synthetic 96×96 images + random weights to test the whole pipeline end to end. |
| `common.py` | staff | Shared I/O checks (manifests, IDs, probability validation). |
| `tests/` | staff | Unit tests for the interface (exact K, prefix consistency, ablations) and metrics. |

**Rule: never edit staff files.** Wrap or import them instead.

### Data — `/projectnb/ec523kb/projects/RoadSeg/` (not in git)

Believed to be the official course data (owner confirming with staff, 2026-10-07).
It matches the public LoveDA train/val split.

| Split | Urban | Rural | Total |
|-------|-------|-------|-------|
| `dataset/Train` | 1156 | 1366 | 2522 |
| `dataset/Val` | 677 | 992 | 1669 |

Each split has `<Urban|Rural>/images_png/<id>.png` (1024² RGB) and `masks_png/<id>.png`
(uint8 class IDs). **Road = 3, ignore = 0**, everything else (1, 2, 4–7) is non-road. Some
tiles contain no road at all. No test split and no manifests are provided; staff keep the
evaluation set. Their `code/dataset.py` clips class 7 into 6 — harmless for roads, but use
our own loader. We train on Train and never on Val. Val is split by tile into `dev` (1112 tiles, for tuning) and `holdout` (557, midway/final numbers only).
The split is `splits/roadseg_v1.csv`; staff-format manifests are `splits/manifests/{train,dev,holdout}.json`.
Per-split tile counts, road share, road widths and RGB statistics: `docs/DATA_AUDIT.md` (gate G1, generated).

### Docs

`handout/project_a.tex/.pdf` (rules, staff review draft), `handout/EC523_ProjectA_Outline.pdf/.docx`
(our plan), `cli/README.md` (runner details), `VALIDATION.md` (what staff tested).
Team files: `PROJECT_STATE.md` (gates, open items), `DECISIONS.md` (why), `CLAUDE.md` (project rules,
also for Claude Code), `docs/KNOWN_LIMITATIONS.md` (every known limitation), `docs/DATA_AUDIT.md` and
`docs/MEMORY_TABLE.md` (gate G1, generated by scripts; never edit by hand), plan and spec under
`docs/superpowers/`.

### Still missing from staff

The real frozen baseline + its feature shape, the GPU-hour cap, leaderboard policy (2 per day
or 2 total), tiling policy, final deadlines. Until then we develop against our own frozen
DINOv2 encoder + small head H0 (§7 "Encoder"). Corrupted-ground-truth
pretraining is a later ablation only, not used in v1.

## 4. What we must deliver, and where it will live

| Deliverable | Where | Status |
|-------------|-------|--------|
| Refiner (`build_refiner`, `initialize`, `step`, `model.core`) | `cli/submission/model.py` -> `cli/submission/refiner.py` | built (v1) |
| One checkpoint (EMA weights) valid at every K | `refiner_ema.safetensors` in the run folder (not in git) | trained: main (job 8149369), control A (8149370), 2c (8171438), C (8171751); none evaluated yet (`DECISIONS.md` D009) |
| Training code, losses, data loading | `roadseg/` | built (corrupted-GT generator not built) |
| Configs and seeds per run | `configs/refiner_v1.json` (main), `configs/refiner_v1_k1.json` (control A), `configs/refiner_v1_nofb.json` (control 2c), `configs/refiner_v1_untied.json` (control C) | built |
| SCC job scripts, dev evaluation wrapper | `scripts/`, `scripts/qsub/` | built |
| Data audit + memory table (gate G1) | `scripts/data_audit.py`, `scripts/memory_table.py` -> `docs/DATA_AUDIT.md`, `docs/MEMORY_TABLE.md` | done (job 8140985, commit `aae1d06`) |
| End-to-end smoke for every member (gate G2) | `scripts/g2_smoke.py`, `scripts/qsub/g2_smoke.qsub` | owner passed (job 8140986); rrquiroz passed (job 8152342); tblst800 pending: §6 |
| Controls (DECISIONS D006) | A: `configs/refiner_v1_k1.json`; 2c: `configs/refiner_v1_nofb.json`; C: `configs/refiner_v1_untied.json`; B: being built by rrquiroz in her own clone, not in this repo | A, 2c, C trained (not evaluated); B not in this repo |
| Pre-registered predictions + results per experiment | `experiments/` | not started (team writes it) |
| Team tests | `tests/` (run as qsub jobs) | built |
| Compliance tests in CI | `.github/workflows/` has only `secret-scan.yml` | not in CI |
| Proposal + midway (Nov 2), final report, slides | proposed: `paper/` | — |

"Proposed" = agree at the next sync before creating. Big files (data, checkpoints, run outputs)
never go in git.

Required experiments (outline §9): (1) K-sweep 0–8 with time; (2a) state reset, (2b) feedback
removal, (2c) retrained no-feedback model (trained); (3a) non-recurrent control with matched parameters;
(4) hypothesis H1 — global tokens help close long rural road gaps, more so at higher K;
(5) failure gallery. Write each prediction down **before** running it.

Controls we run (owner decision 2026-10-16, `DECISIONS.md` D006), in this order:
- **A** matched one-step control: same model and recipe, trained with K=1 only (`configs/refiner_v1_k1.json`). Trained (job 8149370, run folder `refiner_v1_k1_s11`).
- **2c** retrained no-feedback control: y0 is fed to every step, so the staff `--ablation no-mask-feedback` evaluates it on the path it was trained on (`configs/refiner_v1_nofb.json`). Trained (job 8171438, `refiner_v1_nofb_s11`).
- **B** one-step control with per-step cap 16: needs a persistent cap in `cli/submission/refiner.py` and a GPU-check rerun. Being built by rrquiroz in her own clone, not in this repo.
- **C** non-recurrent unrolled control: 4 untied cores, evaluated offline (the staff runner cannot run it; `configs/refiner_v1_untied.json`, code `roadseg/unrolled.py`). Trained (job 8171751, `refiner_v1_untied_s11`).

Every trained run waits for its evaluation: `DECISIONS.md` D009 says the pre-registration
`experiments/E0_refiner_v1_midway.md` gates evaluation, not training. Each control's written prediction goes
into `experiments/` before that control (or any ablation of a checkpoint) is evaluated on dev.

## 5. Rules that would disqualify us

- One shared core, called once per step; carry `z`, feed back `y`; no K or step index input.
- No separate segmentation network that bypasses the loop; staff baseline stays frozen.
- Threshold 0.5; no ensembles, test-time augmentation, per-K checkpoints, outside data/models.
- Never look for or reconstruct evaluation labels from the internet.
- **AI policy:** AI may help with code and research. Report and slides are written by us
  (AI only for grammar). Everyone must be able to explain every line we submit.

## 6. Your first day / G2 (every member, on your own account)

Gate G2 means: the whole pipeline runs for each of us, from our own SCC account and our own clone
(`DECISIONS.md` D007). It takes one short GPU job. Do the steps in order; each has a check.
Run everything on an SCC login node (`ssh <user>@scc1.bu.edu`) except the job itself, which `qsub` sends
to a compute node.

**(a) Get access and clone the repo into your own folder.**
You need an SCC account in the course project `ec523kb` and read access to the GitHub repo
`FilyCode/ec523-looped-road-seg` (private; phitro adds your GitHub account).

```bash
cd /projectnb/ec523kb/students/$USER
git clone git@github.com:FilyCode/ec523-looped-road-seg.git
cd ec523-looped-road-seg
git checkout feat/refiner-v1
ls scripts/qsub/g2_smoke.qsub      # must exist; if "No such file", the branch is not pushed yet: ask phitro
```

- `Permission denied (publickey)` from `git clone`: the SCC has no SSH key that GitHub knows. Run
  `ssh-keygen -t ed25519` (accept the defaults), add the content of `~/.ssh/id_ed25519.pub` to your GitHub
  account (Settings -> SSH and GPG keys), then clone again.
- `Repository not found`: your GitHub account is not on the repo yet; tell phitro.
- Work only in your own clone. phitro's checkout is not writable for you, and the job runs the tests of
  the folder you submit it from.

**(b) Check that you can reach the team folder and the env.**

```bash
ls /projectnb/ec523kb/students/phitro/team_shared
#   expect: features  runs  stress  weights
ls -l /projectnb/ec523kb/students/phitro/envs/ec523-roadseg/bin/python
#   expect: one line (a link to python3.12), no error
touch /projectnb/ec523kb/students/phitro/team_shared/runs/g2/write_test_$USER && rm /projectnb/ec523kb/students/phitro/team_shared/runs/g2/write_test_$USER
#   expect: no output (the job writes its output there)
```

`ls /projectnb/ec523kb/students/phitro` on its own says `Permission denied`; that is expected (you can
pass through that folder, not list it). Do not build your own env: every job file uses the shared env
above (`DECISIONS.md` D005).

**(c) Submit the G2 job from the root of your clone.**

```bash
cd /projectnb/ec523kb/students/$USER/ec523-looped-road-seg
qsub scripts/qsub/g2_smoke.qsub
#   expect: Your job <jobid> ("rs_g2") has been submitted
```

The job (`scripts/qsub/g2_smoke.qsub`, one L40S, 1 h limit) runs, in this order: our tests
(`pytest tests -q`), the staff suite (`cd cli && python -m unittest discover -s tests`), then
`scripts/g2_smoke.py`, which runs the full evaluation (K = 0, 1, 2, 4 and stress K=4, staff runner,
evaluator and scorer) on the first 8 dev tiles with an **untrained** refiner. Output folder:
`$TEAM/runs/g2/<user>_<timestamp>/` (`setup/` = checkpoint and manifest, `eval/` = evaluation output).

**(d) Watch the job and find the log.**

```bash
qstat -u $USER
#   qw = waiting for a GPU, r = running, Eqw = error before start; no line = finished
tail -n 8 /projectnb/ec523kb/students/phitro/team_shared/runs/logs/rs_g2.<jobid>.log
```

The owner's job (8140986) waited 77 s for a GPU and ran 87 s.

**(e) What success looks like.** The log ends with these lines (your numbers, user and timestamp differ):

```
99 passed, 16 warnings in 46.60s
Ran 27 tests in 0.300s
OK
Saved 8 images after exactly 0 steps to .../runs/g2/<user>_<timestamp>/eval/pred_k0
...
G2_OK user=<user> score=<number> out=/projectnb/ec523kb/students/phitro/team_shared/runs/g2/<user>_<timestamp> (untrained: numbers are not results)
```

- Pytest: any `N passed` with no `failed` is fine (99 at `aae1d06`; the count grows as tests are added).
  The 16 warnings are known (`docs/KNOWN_LIMITATIONS.md`).
- Staff suite: `Ran 27 tests`, then `OK`.
- The last line starts with `G2_OK`. The score comes from an untrained refiner on 8 tiles: it is not a
  result; do not compare or quote it.

The three most likely failures, and what to do:

1. **Permission denied on `team_shared`** (in step b, in the log, or the job shows `Eqw`; see why with
   `qstat -j <jobid> | grep error`): your account lacks an ACL entry. Tell phitro, with the exact
   error line. Do not copy files around it.
2. **Env python missing** (`No such file or directory` or `Permission denied` for
   `.../envs/ec523-roadseg/bin/python`): tell phitro. Do not build your own env; the job files would not use it.
3. **The job waits in `qw`**: it is waiting for a free L40S. That is normal and can take minutes to hours.
   Do not submit again (remove an extra copy with `qdel <jobid>`). If it still waits after a day, tell the team.

Other endings: `N failed` in the pytest summary stops the job before the smoke; a line starting `G2_FAIL`
has a traceback above it. In both cases send phitro the log path. If `qsub` refuses the project
`ec523kb`, your SCC account is not in the course project yet; ask the course staff.

**(f) Report G2 done.** Post the job id and your `G2_OK` line in the team chat. Then mark your name in the
G2 row of `PROJECT_STATE.md`: a short branch from `feat/refiner-v1` that changes only that row, pushed as a
pull request (or ask phitro to record it).

## 7. Setup on the SCC (reference)

The SCC has login nodes (for editing, `git`, submitting jobs) and compute nodes. Anything
over ~30 s of CPU on a login node is silently killed — run real work with `qsub`.
Our course project for jobs is `-P ec523kb`. Home is capped at 10 GB: envs, data and
checkpoints live under `/projectnb/ec523kb/...`.

### The env (shared, one copy)

All three of us use one conda env: `/projectnb/ec523kb/students/phitro/envs/ec523-roadseg`
(Python 3.12, torch 2.6.0+cu124; `DECISIONS.md` D005). Every `scripts/qsub/*.qsub` file calls its python
directly, so there is nothing to activate inside a job.

```bash
PY=/projectnb/ec523kb/students/phitro/envs/ec523-roadseg/bin/python   # in jobs and commands below
# interactive use (e.g. inside a qrsh session):
module load miniconda
conda activate /projectnb/ec523kb/students/phitro/envs/ec523-roadseg
$PY env/check_env.py           # prints ENV_OK, or names what drifted and exits 1
```

**Never** run `pip install` or `conda install` by hand in the env (drift incident 2026-10-10). To add a
package: edit `environment.yml` (or `cli/requirements.txt`), commit, and phitro rebuilds with
`qsub env/build_env.qsub`. That script builds at `/projectnb/ec523kb/students/$USER/envs/ec523-roadseg`,
so only phitro's run replaces the shared env; the same `$USER` path is in `env/check_gpu.qsub`. The clean rebuild and
re-freeze of `env/requirements-lock.txt` has no date yet (owner and date open, `PROJECT_STATE.md` O4; the midway is submitted). `environment.yml` reuses the staff pins in `cli/requirements.txt` and adds
plotting/analysis tools; exact versions: `env/requirements-lock.txt`.

Verified 2026-10-06 (job 7897712): Python 3.12.15, torch 2.6.0+cu124, 27/27 tests OK,
smoke test PASS (its score of ~96 is synthetic demo data, meaningless). GPU check (job 7897900):
L40S found, demo refiner runs under deterministic mode, K=2 vs K=4 prefix bit-identical.

### Encoder

The staff encoder is not released. Until then we use a frozen DINOv2-B/14 at 896 px as a stand-in
(`DECISIONS.md` D002). The professor confirmed (2026-10-16) that pretrained encoders from anywhere are allowed, or a self-trained one;
the staff baseline encoder may be used after the midterm if we want (D002). The encoder is named in `roadseg/active_encoder.py` (`NAME = "dinov2_b14_896"`); switching is not
yet a one-file edit (D002; plan: "Switching encoders" in `docs/history/plans/2026-10-14-refiner-v1.md`).
A switch means rerunning the feature cache, H0 and refiner training.

**DINOv3-L runs need `ROADSEG_ENCODER_MODULE=roadseg.encoders.side_v3l`**, passed with `qsub -v ...,ROADSEG_ENCODER_MODULE=roadseg.encoders.side_v3l` (weights: `$TEAM/weights/dinov3_l16_1024`). Without it every script silently uses DINOv2. From PR w12 on, CV manifests record the encoder and refuse a mismatch. (Since D047 DINOv3-L/16 at 1024 px is the leading encoder; the paragraph above is the 2026-10 state.)

### Team folder

`TEAM=/projectnb/ec523kb/students/phitro/team_shared` (ACLs for all three of us):

```
$TEAM/features/<encoder>-<sha12>/{clean,stress1001}/<split>/<domain>/<id>.safetensors   # cached encoder features
$TEAM/stress/train_seed1001/                                                             # stress images for training
$TEAM/weights/<encoder>/    # encoder.safetensors, baseline_h0_v1.safetensors, h0_fold0/1, h0_mix
$TEAM/runs/<name>/          # one training run: run.json, refiner_ema.safetensors, last.safetensors, resume.pt, loss_log.json
$TEAM/runs/g2/<user>_<timestamp>/   # G2 smoke outputs
$TEAM/runs/data_audit/      # audit.json (gate G1)
$TEAM/runs/logs/            # SGE logs: <job name>.<job id>.log
```

`run.json` holds config, seed, git state, GPU-hours, peak memory and metrics. A run is a list of segments,
one per launch: `--resume` appends a segment with its own start time and git state, and GPU-hours sums
the segments.

### Commands

From the repo root, on a login node only for `qsub`; everything else runs in a job.

```bash
# train the refiner; NAME becomes $TEAM/runs/NAME/
qsub -v CFG=configs/refiner_v1.json,NAME=refiner_v1_s11 scripts/qsub/train_refiner.qsub
#   runs: scripts/train_refiner.py --config CFG --name NAME $EXTRA
#   continue a killed run: add EXTRA=--resume (same NAME)
# DONE, do not rerun (same command shape, other CFG/NAME):
#   main refiner_v1_s11 (8149369), control A refiner_v1_k1_s11 (8149370; configs/refiner_v1_k1.json),
#   control 2c refiner_v1_nofb_s11 (8171438; configs/refiner_v1_nofb.json),
#   control C refiner_v1_untied_s11 (8171751; configs/refiner_v1_untied.json)

# WARNING: do not run run_eval or run_ablations on dev or holdout until
# experiments/E0_refiner_v1_midway.md is committed (DECISIONS.md D009). Looking at a dev number first
# voids the pre-registration.
# dev evaluation of a checkpoint (OUT must not exist yet)
qsub -v CKPT=$TEAM/runs/<name>/refiner_ema.safetensors,OUT=$TEAM/runs/<name>/eval_dev,TRAIN_RUN=$TEAM/runs/<name>/run.json scripts/qsub/run_eval.qsub
#   runs: scripts/run_eval.py --checkpoint CKPT --manifest splits/manifests/dev.json --out OUT --device cuda --keep-probs 0,1,4
#   writes: pred_k{0,1,2,4,6,8}/ and pred_stress_k4/ (staff runner output, masks/ always kept), eval_k*.json, report.json, inputs/
#   KEEP=0:1:4 (default): K values whose probability maps also stay on disk (~4 MiB per tile per K).
#     Bootstrap, strata and gallery read masks/ only, so they work with any KEEP.
#   TRAIN_RUN: the training run.json, recorded in report.json
#   BASELINE=<baseline file>: score another first guess (e.g. H0') instead of the active encoder's baseline
#   MANIFEST=<manifest>: default splits/manifests/dev.json
# the two staff ablations at K=4 (inference only), on an existing run_eval OUT
qsub -v CKPT=<same checkpoint>,OUT=<run_eval out dir> scripts/qsub/run_ablations.qsub
#   writes: OUT/eval_ablation_reset-state.json, OUT/eval_ablation_no-mask-feedback.json
# the four trained runs (only after E0 is committed). TEAM=/projectnb/ec523kb/students/phitro/team_shared
MAIN_EVAL=$TEAM/runs/eval_refiner_v1_s11_dev
qsub -v CKPT=$TEAM/runs/refiner_v1_s11/refiner_ema.safetensors,OUT=$MAIN_EVAL,TRAIN_RUN=$TEAM/runs/refiner_v1_s11/run.json scripts/qsub/run_eval.qsub
qsub -v CKPT=$TEAM/runs/refiner_v1_k1_s11/refiner_ema.safetensors,OUT=$TEAM/runs/refiner_v1_k1_s11/eval_dev,TRAIN_RUN=$TEAM/runs/refiner_v1_k1_s11/run.json scripts/qsub/run_eval.qsub
# 2c: staff ablation on the model trained for it; report.json has "score": null by design
qsub -v CKPT=$TEAM/runs/refiner_v1_nofb_s11/refiner_ema.safetensors,OUT=$TEAM/runs/refiner_v1_nofb_s11/eval_dev_nofb,TRAIN_RUN=$TEAM/runs/refiner_v1_nofb_s11/run.json,ABLATION=no-mask-feedback scripts/qsub/run_eval.qsub
# C: VARIANT=untied, K 0,1,2,4 only; its report.json score is numeric but not an official score (KL-073)
qsub -v CKPT=$TEAM/runs/refiner_v1_untied_s11/refiner_ema.safetensors,OUT=$TEAM/runs/refiner_v1_untied_s11/eval_dev,TRAIN_RUN=$TEAM/runs/refiner_v1_untied_s11/run.json,VARIANT=untied scripts/qsub/run_eval.qsub

# holdout evaluation (once, after the team agrees; plan Task 11 Step 5)
qsub -v CKPT=<...>,OUT=<new out dir>,TRAIN_RUN=<train run.json>,MANIFEST=splits/manifests/holdout.json,ALLOW_HOLDOUT=1 scripts/qsub/run_eval.qsub

# CPU analysis of eval dirs (in a qsub job or a qrsh session, not on a login node)
$PY scripts/paired_bootstrap.py --eval-dir $OUT --manifest splits/manifests/dev.json
#   -> $OUT/bootstrap.json: paired tile bootstrap of A(4)-A(0) and A(4)-A(1) (2000 resamples, seed 7)
#   (CPU qsub jobs need `#$ -l avx2` in the job file: without it SGE can place the job on a host
#    where torch CPU ops fail with "Your CPU does not support FBGEMM"; KL-075)
# ONE call with all three comparisons (each call rewrites $MAIN_EVAL/bootstrap.json):
$PY scripts/paired_bootstrap.py --eval-dir $MAIN_EVAL --manifest splits/manifests/dev.json \
    --compare $TEAM/runs/refiner_v1_k1_s11/eval_dev:1:4 \
    --compare $TEAM/runs/refiner_v1_untied_s11/eval_dev:4:4 \
    --compare $TEAM/runs/refiner_v1_nofb_s11/eval_dev_nofb:4:4
#   adds bootstrap.json["comparisons"]: [0] main(4) - A(1), [1] main(4) - C(4), [2] main(4) - 2c(4),
#   each on the same resampled tiles.
#   --compare OTHER_DIR:K_OTHER[:K_MAIN] (K_MAIN default 4), repeatable; both dirs need report.json
$PY scripts/strata.py --eval-dir $OUT --manifest splits/manifests/dev.json
#   run once per eval dir: $MAIN_EVAL and the A, C and 2c dirs above
#   -> $OUT/strata.json: A(K) per domain (urban, rural) x empty first guess (K=0 mask has no road pixel)
$PY scripts/gallery.py --eval-dir $OUT --manifest splits/manifests/dev.json [--n 12]
#   -> $OUT/gallery/: tiles with the largest A drop and gain between K=0 and K=4

# gate G1 (regenerates docs/DATA_AUDIT.md and docs/MEMORY_TABLE.md; commit both)
qsub scripts/qsub/data_audit.qsub
# tests (in a job, not on a login node)
$PY -m pytest tests -q
cd cli && $PY -m unittest discover -s tests -q
$PY -m ruff check .
```

Split: `splits/roadseg_v1.csv` (train 2522 / dev 1112 / holdout 557). Holdout is used only with
`--allow-holdout` (`ALLOW_HOLDOUT=1`; `DECISIONS.md` D003).

## 8. How the pieces fit / where to look

Pipeline by stage (script -> job file -> output). Steps 1–6 are done; the outputs are in `$TEAM`.

| Stage | Script | Job file | Output |
|---|---|---|---|
| 1. Split Val into dev / holdout | `scripts/make_split.py` | `make_split.qsub` | `splits/roadseg_v1.csv`, `splits/manifests/*.json` (in git) |
| 2. Data audit + memory table (G1) | `scripts/data_audit.py`, `scripts/memory_table.py` | `data_audit.qsub` | `docs/DATA_AUDIT.md`, `docs/MEMORY_TABLE.md`, `$TEAM/runs/data_audit/audit.json` |
| 3. Encoder weights + feature cache | `scripts/save_encoder.py`, `scripts/build_cache.py` | `build_cache.qsub` | `$TEAM/weights/<encoder>/encoder.safetensors`, `$TEAM/features/`, `$TEAM/stress/` |
| 4. Road widths (sets `cldice_iters`) | `scripts/measure_widths.py` | `measure_widths.qsub` | `$TEAM/runs/road_widths/` |
| 5. First guess H0 (our stand-in baseline) | `scripts/train_h0.py` (code in `roadseg/train_h0.py`) | `train_h0.qsub` | `$TEAM/weights/<encoder>/baseline_h0_v1.safetensors`, `h0_fold0/1`, `$TEAM/runs/h0_v1_<encoder>/run.json` |
| 6. GPU checks; tokeniser ceiling | `scripts/gpu_checks.py`; `scripts/tokeniser_ceiling.py` | `gpu_checks.qsub`; `tokeniser_ceiling.qsub` | `$TEAM/runs/gpu_checks/result.json`; `$TEAM/runs/tokeniser_ceiling/result.json` |
| 7. Train the refiner | `scripts/train_refiner.py` + `configs/*.json` (code in `roadseg/train.py`, `roadseg/losses.py`) | `train_refiner.qsub` | `$TEAM/runs/<name>/` |
| 8. Evaluate (staff runner, evaluator, scorer) | `scripts/run_eval.py` (bridge: `scripts/run_predict.py`) | `run_eval.qsub`, `run_ablations.qsub` | `<eval dir>/report.json`, `pred_k*/`, `eval_*.json` |
| 9. Analyse | `scripts/paired_bootstrap.py`, `scripts/strata.py`, `scripts/gallery.py` | none yet (CPU) | `<eval dir>/bootstrap.json`, `strata.json`, `gallery/` |
| G2 smoke | `scripts/g2_smoke.py` | `g2_smoke.qsub` | `$TEAM/runs/g2/<user>_<timestamp>/` |

Model and shared code: `cli/submission/model.py` -> `cli/submission/refiner.py` (the submitted refiner);
`roadseg/` (paths and seeds, data loading, feature cache, encoder adapter, losses, training, run records).

Controls (`DECISIONS.md` D006): A = `configs/refiner_v1_k1.json` (stages 7–9 with the control config, then
`paired_bootstrap.py --compare`); 2c = `configs/refiner_v1_nofb.json`; C = `configs/refiner_v1_untied.json`
(`--variant untied`). A, 2c and C are trained; B is being built in rrquiroz's clone ("Next: controls B and C" in the plan).

Where to look:
- What is decided and why: `DECISIONS.md`. Where we are, open items, measured results: `PROJECT_STATE.md`.
- Every known limitation, with its fix trigger: `docs/KNOWN_LIMITATIONS.md`.
- The data: `docs/DATA_AUDIT.md`. Memory and compute numbers: `docs/MEMORY_TABLE.md`.
- Step-by-step plan with commands per task: `docs/history/plans/2026-10-14-refiner-v1.md`; design: `docs/superpowers/specs/`.
- Rules for code and runs: `CLAUDE.md`.

## 9. What to do next

Note 2026-11-02: the list below is the 18 Oct state (v1 and the midway). Current work: `docs/superpowers/plans/2026-11-02-wave4.md`;
open team items: `docs/TEAM_TODO.md`; open G2 for tblst800: §6.

Now: tblst800 runs G2 (§6; rrquiroz is done). Then the plan's Task 11 in `docs/history/plans/2026-10-14-refiner-v1.md`:
1. Team pre-registration `experiments/E0_refiner_v1_midway.md`, committed before any dev evaluation
   (`DECISIONS.md` D009); it covers the main run and the controls A, 2c and C.
   The main run, A, 2c and C are already trained (jobs 8149369, 8149370, 8171438, 8171751); none is evaluated.
2. Dev evaluation of the main run with `TRAIN_RUN` -> cross-check A(0) against H0 dev A 0.4646 -> staff
   ablations -> strata and gallery.
3. Dev evaluation of A, 2c and C (§7), then the one combined `paired_bootstrap.py` call (three `--compare`) -> strata.
4. Holdout once, after the team agrees.
5. Control B (rrquiroz's clone; its own prediction first).

The Week sections below are the original Oct-6 plan, kept for the gate dates; status notes added 2026-10-16.

### Week 1 — now to Oct 11 (gate G1: data audit + memory table in repo)

1. **Everyone:** clone, build the env, see `BUILD_OK`. Read handout §2–3 and §9, and this file.
   *Now: clone into your own folder and run G2 (§6); do not build an env (one shared env, D005).*
2. **Assign roles A / B / C** from outline §5 (model+training / data+integration / experiments+report).
   *Decided 2026-10-16: no role assignment; everybody participates (D007).*
3. **Ask staff** (owner: Philipp): is `RoadSeg/` official, is Val our dev split, the baseline
   feature shape and release date, GPU-hour cap, leaderboard quota, tiling policy.
4. **Data audit** (B): verify label values, road-pixel fraction per domain on Train,
   tiles without road, tile counts. Write Val manifests in the evaluator's JSON format.
   *Done: `docs/DATA_AUDIT.md` (job 8140985); manifests in `splits/manifests/`.*
5. **Memory profile** (A): forward + backward at K=4 on 512 px crops, inference at 1024 px,
   with `DemoBaseline`. Pick crop and batch size from the numbers.
   *Done differently: full 1024² tiles from the feature cache, batch 8; numbers in `docs/MEMORY_TABLE.md`.*
6. **Dev evaluation wrapper** (B): run `predict.py` → `evaluate.py` → `score.py` on Val.
   *Done: `scripts/run_eval.py` (§7 Commands).*
7. *Should:* look at 20+ tiles per domain; keep a "hard cases" list (shadows, thin rural roads).

### Week 2 — Oct 12–18 (gate G2: end-to-end run works for all three of us)

`model.py` v1 as built: 1/16 token grid, d=192, depth 3 window-attention blocks (window 8, 4
global tokens), full-resolution decode, readout initialised with std 1e-4 (not zero, so staff
tests that need K=4 != K=0 stay green). Overfit and memory checks: `scripts/gpu_checks.py`.
G2 status: owner passed (job 8140986); rrquiroz passed (job 8152342); tblst800 pending (§6).

### Then

Midway submitted 2026-11-02. Wave 4 (`docs/superpowers/plans/2026-11-02-wave4.md`) tests every allowed idea; there is
no fixed recipe-freeze date (the Nov 8 "G3" was the team's own outline); a fixed model is planned in about 2–3 weeks;
final model 5 Dec 2026, presentation and report 10 Dec 2026 (`docs/STAFF_ANSWERS.md`; the checkpoint-freeze date is set by the owner).

### Things to get right in model.py (from reading the plan against the runner)

- Keep the tanh bound as the **last** operation on Δ: `y_next = y + 4·tanh(head(z)/4)`. If
  convolutions come after the tanh, the bound that keeps K=6 and K=8 stable is lost.
- `predict.py` enforces deterministic CUDA algorithms. Some ops raise an error in that mode,
  so test the model on GPU early (`env/check_gpu.qsub` is a template), and run inference in fp32.
- No dropout and no randomness inside `step()`, or prefix consistency breaks. A step count kept in z is allowed (TA, 2026-11-01, D024; `CLAUDE.md`).
