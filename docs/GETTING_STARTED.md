# Getting started — EC523 Project A

What this project is, what we already have, how the pieces fit, and what to do next.
Written for someone new to the topic. Deeper detail: `handout/project_a.pdf` (the rules) and
`handout/EC523_ProjectA_Outline.pdf` (our plan). Snapshot of 2026-10-06; body refreshed 2026-10-16.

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

### Docs

`handout/project_a.tex/.pdf` (rules, staff review draft), `handout/EC523_ProjectA_Outline.pdf/.docx`
(our plan), `cli/README.md` (runner details), `VALIDATION.md` (what staff tested).
Team files: `PROJECT_STATE.md` (gates), `DECISIONS.md` (why), `CLAUDE.md` (rules for Claude Code).

### Still missing from staff

The real frozen baseline + its feature shape, the GPU-hour cap, leaderboard policy (2 per day
or 2 total), tiling policy, final deadlines. Until then we develop against our own frozen
DINOv2 encoder + small head H0 (see the 2026-10-15 update below). Corrupted-ground-truth
pretraining is a later ablation only, not used in v1.

## 4. What we must deliver, and where it will live

| Deliverable | Where | Status |
|-------------|-------|--------|
| Refiner (`build_refiner`, `initialize`, `step`, `model.core`) | `cli/submission/model.py` -> `cli/submission/refiner.py` | built (v1) |
| One checkpoint (EMA weights) valid at every K | `refiner_ema.safetensors` in the run folder (not in git) | not trained yet (Task 11) |
| Training code, losses, data loading | `roadseg/` | built (corrupted-GT generator not built) |
| Configs and seeds per run | `configs/refiner_v1.json` | built |
| SCC job scripts, dev evaluation wrapper | `scripts/`, `scripts/qsub/` | built |
| Data audit (gate G1) | `scripts/data_audit.py` | not built (see `PROJECT_STATE.md`) |
| Pre-registered predictions + results per experiment | `experiments/` | not started (team writes it) |
| Team tests | `tests/` (run as qsub jobs) | built |
| Compliance tests in CI | `.github/workflows/` has only `secret-scan.yml` | not in CI |
| Proposal + midway (Nov 2), final report, slides | proposed: `paper/` | — |

"Proposed" = agree at the next sync before creating. Big files (data, checkpoints, run outputs)
never go in git.

Required experiments (outline §9): (1) K-sweep 0–8 with time; (2a) state reset, (2b) feedback
removal, (2c) retrained no-feedback model; (3a) non-recurrent control with matched parameters;
(4) hypothesis H1 — global tokens help close long rural road gaps, more so at higher K;
(5) failure gallery. Write each prediction down **before** running it.

## 5. Rules that would disqualify us

- One shared core, called once per step; carry `z`, feed back `y`; no K or step index input.
- No separate segmentation network that bypasses the loop; staff baseline stays frozen.
- Threshold 0.5; no ensembles, test-time augmentation, per-K checkpoints, outside data/models.
- Never look for or reconstruct evaluation labels from the internet.
- **AI policy:** AI may help with code and research. Report and slides are written by us
  (AI only for grammar). Everyone must be able to explain every line we submit.

## 6. Setup on the SCC

The SCC has login nodes (for editing, `git`, submitting jobs) and compute nodes. Anything
over ~30 s of CPU on a login node is silently killed — run real work with `qsub`.
Our course project for jobs is `-P ec523kb`. Home is capped at 10 GB: envs, data and
checkpoints live under `/projectnb/ec523kb/...`.

```bash
git clone git@github.com:FilyCode/ec523-looped-road-seg.git
cd ec523-looped-road-seg
qsub env/build_env.qsub        # builds env at /projectnb/ec523kb/students/$USER/envs/ec523-roadseg
                               # (~6 min), then runs 27 unit tests + smoke test
qstat -u $USER                 # job gone from the list = finished
tail -n 3 env/build_env.*.log  # must end with BUILD_OK
qsub env/check_gpu.qsub        # optional: confirms an L40S works with the env
```

Use the env afterwards:

```bash
module load miniconda
conda activate /projectnb/ec523kb/students/$USER/envs/ec523-roadseg
# in job scripts, simplest: call /projectnb/ec523kb/students/$USER/envs/ec523-roadseg/bin/python directly
```

Verified 2026-10-06 (job 7897712): Python 3.12.15, torch 2.6.0+cu124, 27/27 tests OK,
smoke test PASS (its score of ~96 is synthetic demo data, meaningless). GPU check (job 7897900):
L40S found, demo refiner runs under deterministic mode, K=2 vs K=4 prefix bit-identical.

`environment.yml` reuses the staff pins in `cli/requirements.txt` (Python 3.12, torch 2.6.0
with CUDA 12.4, scikit-image 0.25.2 …) and adds plotting/analysis tools. Exact versions:
`env/requirements-lock.txt`. Don't `pip install` extra things ad hoc — add them to
`environment.yml` in a commit so all three envs stay identical (see the 2026-10-15 update below).

### Update 2026-10-15 — env rule, encoder, team folder, commands

**Env.** Never run `pip install` or `conda install` by hand in the shared env. Change
`environment.yml` (or `cli/requirements.txt`), commit, and rebuild with `qsub env/build_env.qsub`.
Check the result with `env/check_env.py`. Env: `/projectnb/ec523kb/students/phitro/envs/ec523-roadseg`
(torch 2.6.0+cu124).

**Encoder.** The staff encoder is not released. Until then we use a frozen DINOv2-B/14 at 896 px
as a stand-in. Whether a team may submit with a pretrained encoder is being asked of staff in
writing. The encoder is named in one file, `roadseg/active_encoder.py`. To switch: edit that file,
then rerun the feature cache, H0 and refiner training (plan: "Switching encoders" in
`docs/superpowers/plans/2026-10-14-refiner-v1.md`).

**Team folder** `TEAM=/projectnb/ec523kb/students/phitro/team_shared` (ACLs for all three of us):

```
$TEAM/features/<encoder>-<sha12>/{clean,stress1001}/<split>/<domain>/<id>.safetensors   # cached encoder features
$TEAM/stress/train_seed1001/                                                             # stress images for training
$TEAM/weights/<encoder>/    # encoder.safetensors, baseline_h0_v1.safetensors, h0_fold0/1, h0_mix
$TEAM/runs/<name>/          # run.json, checkpoints
$TEAM/runs/logs/            # SGE logs
```

**Commands** (repo root; `PY=/projectnb/ec523kb/students/$USER/envs/ec523-roadseg/bin/python`;
run on compute nodes via `qsub`, not on a login node).

```bash
# dev evaluation of a refiner checkpoint
qsub -v CKPT=<refiner.safetensors>,OUT=<new out dir>,KEEP=0:1:4,TRAIN_RUN=<train run.json> scripts/qsub/run_eval.qsub
#   runs: scripts/run_eval.py --checkpoint C --manifest splits/manifests/dev.json --out DIR
#   KEEP: K values whose probabilities stay on disk (default 0:1:4; the bootstrap needs all three)
#   TRAIN_RUN: the training run.json, recorded in report.json
#   BASELINE=<baseline file>: score another first guess (e.g. H0') instead of the active encoder's baseline
# holdout evaluation (once, after the team agrees; see the plan's Task 11 Step 5)
qsub -v CKPT=<...>,OUT=<new out dir>,KEEP=0:1:4,TRAIN_RUN=<train run.json>,MANIFEST=splits/manifests/holdout.json,ALLOW_HOLDOUT=1 scripts/qsub/run_eval.qsub
# train the refiner (add --resume via EXTRA to continue a run)
qsub -v CFG=configs/refiner_v1.json,NAME=<run name> scripts/qsub/train_refiner.qsub
#   runs: scripts/train_refiner.py --config configs/refiner_v1.json --name NAME [--resume]
# paired tile bootstrap of A(4)-A(0) and A(4)-A(1) on a dev eval dir (CPU; needs pred_k0/1/4 kept; use a qsub job, not a login node)
$PY scripts/paired_bootstrap.py --eval-dir $OUT --manifest splits/manifests/dev.json
# tests (in a job, not on a login node)
$PY -m pytest tests -q
cd cli && $PY -m unittest discover -s tests -q
```

Split: `splits/roadseg_v1.csv` (train 2522 / dev 1112 / holdout 557). Holdout is used only with
`--allow-holdout`.

## 7. What to do next

Current sequence: the plan's Task 11 in `docs/superpowers/plans/2026-10-14-refiner-v1.md`
(team pre-registration `experiments/E0_refiner_v1_midway.md` before training -> train -> dev
evaluation with `KEEP=0:1:4` and `TRAIN_RUN` -> cross-check A(0) against H0 dev A 0.4646 ->
ablations -> bootstrap and gallery -> holdout once). The Week sections below are the original
Oct-6 plan, kept for the gate dates.

### Week 1 — now to Oct 11 (gate G1: data audit + memory table in repo)

1. **Everyone:** clone, build the env, see `BUILD_OK`. Read handout §2–3 and §9, and this file.
2. **Assign roles A / B / C** from outline §5 (model+training / data+integration / experiments+report).
3. **Ask staff** (owner: Philipp): is `RoadSeg/` official, is Val our dev split, the baseline
   feature shape and release date, GPU-hour cap, leaderboard quota, tiling policy.
4. **Data audit** (B): verify label values, road-pixel fraction per domain on Train,
   tiles without road, tile counts. Write Val manifests in the evaluator's JSON format.
5. **Memory profile** (A): forward + backward at K=4 on 512 px crops, inference at 1024 px,
   with `DemoBaseline`. Pick crop and batch size from the numbers.
6. **Dev evaluation wrapper** (B): run `predict.py` → `evaluate.py` → `score.py` on Val.
7. *Should:* look at 20+ tiles per domain; keep a "hard cases" list (shadows, thin rural roads).

### Week 2 — Oct 12–18 (gate G2: end-to-end run works for all three of us)

`model.py` v1 as built: 1/16 token grid, d=192, depth 3 window-attention blocks (window 8, 4
global tokens), full-resolution decode, readout initialised with std 1e-4 (not zero, so staff
tests that need K=4 != K=0 stay green). Overfit and memory checks: `scripts/gpu_checks.py`.

### Then

Week 3 first real training + K-sweep; Week 4 proposal and midway (Nov 2); switch to the staff
baseline when released; recipe frozen Nov 8; checkpoint frozen Nov 29; final Dec 14–18.

### Things to get right in model.py (from reading the plan against the runner)

- Keep the tanh bound as the **last** operation on Δ: `y_next = y + 4·tanh(head(z)/4)`. If
  convolutions come after the tanh, the bound that keeps K=6 and K=8 stable is lost.
- `predict.py` enforces deterministic CUDA algorithms. Some ops raise an error in that mode,
  so test the model on GPU early (`env/check_gpu.qsub` is a template), and run inference in fp32.
- No dropout, no step counter, no randomness inside `step()`, or prefix consistency breaks.
