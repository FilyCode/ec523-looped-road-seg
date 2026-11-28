# Looped Road Segmentation: a Weight-Tied Transformer Refiner for Aerial Road Masks

This repository contains our team project for **EC523 Deep Learning (Boston University, Fall 2026), Project A**.
The model is a **looped transformer**: one small transformer core is applied K times to refine a road mask
predicted from aerial images. The same weights run every step, so quality is meant to **improve as K grows**.

All training and evaluation scripts are written for the
[Boston University Shared Computing Cluster (BU SCC)](https://www.bu.edu/tech/support/research/computing-resources/scc/)
and run as SGE batch jobs on one NVIDIA L40S GPU.

> **Status (28 Nov 2026):** the final model is trained and its hand-in package passes the offline check
> (D061-D063). The midway model was submitted on 2 Nov; the presentation is on 10 Dec. Live status:
> [PROJECT_STATE.md](PROJECT_STATE.md) and [docs/TEAM_TODO.md](docs/TEAM_TODO.md).
> Every design decision with its evidence: [DECISIONS.md](DECISIONS.md).

---

## Overview

A frozen pretrained vision encoder turns each 1024×1024 RGB tile into a grid of features `f`. A small head
`H0` makes a first guess of the road logits `y0`. A **single shared core** then updates a latent state `z`
and the mask `y`, K times:

```
f  = E(x)                     frozen encoder (DINOv2-B/14 or DINOv3-L/16)
y0 = H0(f)                    first guess, returned as sigmoid(y0) at K = 0
z  = I(f, y0)                 initial state
repeat K times:  (z, y) = step(f, z, y)
                 y      = y + 4·tanh(delta / 4)      bounded residual update, same core every step
mask = sigmoid(y) >= 0.5
```

The course contract fixes the interface (`build_refiner`, `initialize`, `step`) and a set of rules:
- one core call per step, the same weights for every K;
- no TTA, ensembles or per-K checkpoints;
- a fixed 0.5 threshold;
- steps 0–2 of a K=4 run must equal a K=2 run bit for bit (prefix consistency).

The leaderboard score combines three metrics at several K, plus a stress-test term:

```
A     = 0.5·IoU + 0.3·clDice + 0.2·BoundaryIoU
score = 100 · (0.2·A(K=1) + 0.2·A(K=2) + 0.4·A(K=4) + 0.2·A_stress(K=4))
```

## Main ingredients

| Component | What we use | Where |
|---|---|---|
| Encoder | Frozen DINOv3-L/16 @ 1024 px in the final model (`ROADSEG_ENCODER_MODULE=roadseg.encoders.side_v3l`); DINOv2-B/14 @ 896 px is the repo default (same 64×64 grid) | `roadseg/encoders/` |
| First guess H0 | Small conv head on encoder features; the final model uses the all-data head `baseline_h0_cv5_v1_all` (D045, D052) | `roadseg/train_h0.py`, `scripts/train_h0*.py` |
| Refiner core | d=192, depth 3, 6 heads, window-8 attention + 4 global memory tokens, MixFFN, depth-wise 7×7 local mixing, RGB readout | `roadseg/v2.py`, `cli/submission/` |
| Loss | BCE + Lovász hinge + soft clDice per step; orientation auxiliary head; long progress loss ("prog16": up to 16 detached steps, then up to 4 steps with gradient); interior-hole loss (D053); Tversky alpha 0.3 / beta 0.7 (D061) | `roadseg/losses.py`, `roadseg/train.py` |
| Training | AdamW (lr 5e-4 in the final recipe, wd 0.05), EMA 0.999, colour + grid-flip enrichment, 60-epoch cosine stopped at epoch 33 (D062); the final model trains on all labelled tiles | `roadseg/train.py`, `scripts/screen.py` |
| Evaluation | Staff runner and metrics, plus long-K curves to K=32 with spatial block-bootstrap CIs | `scripts/run_eval.py`, `scripts/eval_long_k.py`, `scripts/k_curve_ci.py` |

## Results (dev split, 1112 tiles)

Scores are means over seeds 11–13 from `eval_dev/report.json`. The dev split was used to choose between
configurations, so treat absolute numbers as selection-time estimates. Differences between runs on the
same tiles are the informative part.

| Model | Seeds | Dev score | K8 − K4 |
|---|---|---|---|
| Midway submission (strip refiner, seed 13) | 1 | 50.118 | n/a |
| Current recipe, 60 ep stopped at 33, DINOv2 | 3 | 52.317 | −0.007 (falls) |
| + long progress loss (prog16) | 3 | 52.594 | +0.002 (rises, 3/3 seeds) |
| DINOv3-L encoder | 3 | 53.279 | −0.005 (falls) |
| DINOv3-L + prog16 | 3 | 53.939 | ≈0 (holds) |
| DINOv2 + val_like H0 | 3 | 53.809 | not tabulated |
| DINOv3-L + val_like H0 | 3 | 53.759 | not tabulated |
| DINOv3-L + val_like H0 + prog16 | 3 | 53.961 | not tabulated |
| DINOv2 + val_like H0 + prog16 + hole loss | 3 | 53.765 | not tabulated |
| DINOv3-L + prog16 + hole loss + lr 5e-4 (D053) | 3 | 54.170 | −0.0005 (holds) |
| + Tversky (D061, the frozen recipe) | 3 | 54.301 | +0.0011 (3/3 seeds ≥ 0) |

Rows 6–9 use the val_like H0, trained on Train plus 86 holdout tiles (D042, KL-147). Differences among the
rows from 53.759 to 53.961 are within seed noise (per-row seed sd 0.11 to 0.49, pooled 0.28 over the five
3-seed DINOv3-L / val_like rows, from their `eval_dev/report.json` scores).

The final model is the frozen recipe retrained on all labelled tiles (D063); it has no dev score of its own
(dev is in its training set, KL-124). The recipe's held-out estimate is its 5-fold CV (D061, D062).

**Score against K:** with prog16, quality rises from K0 to about K7 and stays nearly flat to K16. The late
decline beyond that comes from pinholes inside predicted roads, not from the loop becoming unstable. See
[docs/KNOWN_LIMITATIONS.md](docs/KNOWN_LIMITATIONS.md) (KL-094) and
[docs/RESEARCH_WAVE_2026-11-20.md](docs/RESEARCH_WAVE_2026-11-20.md).

**Held-out estimate (5-fold cross-validation, frozen recipe):** neighbourhood folds over all 4191 labelled
tiles, each round trained on about 80% of them. Mean staff score of the epoch-60 models is 57.926 (sd 0.866
over 5 folds). Mean A_K4 at the shipped stop epoch 33 is 0.5882. Against the v1 recipe's CV (DINOv2, D040),
the per-fold gain is +1.625 score points (SE 0.379, 5/5 folds positive). CV and dev scores come from
different tiles and are not directly comparable. Tables:
[docs/REPORT_FACTS.md](docs/REPORT_FACTS.md) section 0.2.

**Controls:** on the final recipe, a matched one-step control (trained for K = 1 only) reaches A(1) 0.531.
The looped model's A(4) is higher by +0.017 on 3/3 seeds. The control collapses past K = 1, while the
looped model holds to K16 (D057, D060). The October controls on the v1 refiner (untied cores, no feedback,
state reset, cap 16) are in [docs/RESULTS_TABLES.md](docs/RESULTS_TABLES.md).

**What was tested:** 203 refiner arms on dev. 13 are steps of the adopted path, and 22 tried a change that was
later adopted. 148 were not adopted, 19 are references or placebos, and 1 (the v1 no-feedback control) has no score. Every arm, with its control, paired
delta and verdict, is in [docs/REPORT_OVERVIEW.md](docs/REPORT_OVERVIEW.md). The main post-midway tests, the
caveats to state, and where each number lives are in [docs/REPORT_FACTS.md](docs/REPORT_FACTS.md) section 0.

## Repository structure

```text
cli/                 staff starter kit (runner, metrics, stress generator; staff-owned files are unmodified)
  submission/        our model code as the staff runner loads it (build_refiner / initialize / step)
roadseg/             training library: model (v2.py), losses, training loop, data, encoders, feature cache
scripts/             entry points: training, evaluation, screens, diagnostics, packaging
  qsub/              SGE job scripts for the BU SCC (one per task)
configs/             training configs (JSON); screen arms are generated by scripts/screen.py
splits/              split manifests (train / dev / holdout) and the tile-abutment graph
handin/              hand-in packages: midway/ (submitted 2 Nov) and final/ (offline, encoder bundled)
experiments/         pre-registered predictions, written before each evaluation
docs/                handbook, getting started, results tables, known limitations, task overview
handout/             course handout, team outline, and the staff's original README
env/                 environment build and freeze jobs, pinned lock file
tests/               pytest suite (about 1500 tests)
```

Data (`/projectnb/ec523kb/projects/RoadSeg/`), feature caches, runs and weights are kept outside git in
the team folder `/projectnb/ec523kb/students/phitro/team_shared/`.

## Setup

1. **Environment.** The shared conda env is pinned in `environment.yml` and `env/requirements-lock.txt`
   (Python 3.12, torch 2.6.0).
   ```bash
   source /projectnb/ec523kb/students/phitro/envs/ec523-roadseg/bin/activate
   # never pip/conda install into it by hand: edit environment.yml and rebuild with
   qsub env/build_env.qsub
   ```
2. **Encoder weights and feature cache.**
   ```bash
   python scripts/fetch_encoder.py     # DINOv2-B/14 via timm, recorded by tensor hash
   qsub scripts/qsub/build_cache.qsub  # frozen features for every tile (about 50 GB per encoder)
   ```
3. **First-day check.** Run this from your own account; the log should end with `G2_OK`. Details are in
   [docs/GETTING_STARTED.md](docs/GETTING_STARTED.md) §6.
   ```bash
   qsub scripts/qsub/g2_smoke.qsub
   ```

## Usage

Run everything from the repository root. Long work goes through `qsub`, never a login node.

> **DINOv3-L runs need `ROADSEG_ENCODER_MODULE=roadseg.encoders.side_v3l`**, passed with `qsub -v ...,ROADSEG_ENCODER_MODULE=roadseg.encoders.side_v3l` (weights: `$TEAM/weights/dinov3_l16_1024`). Without it every script silently uses DINOv2. From PR w12 on, CV manifests record the encoder and refuse a mismatch.

### Train a refiner and evaluate it

```bash
qsub -v CFG=configs/<config>.json,NAME=<run_name> scripts/qsub/train_refiner.qsub
qsub -v CKPT=$TEAM/runs/<run_name>/refiner_ema.safetensors,OUT=$TEAM/runs/<run_name>/eval_dev,\
TRAIN_RUN=$TEAM/runs/<run_name>/run.json scripts/qsub/run_eval.qsub
```

### Screen several configurations (arms × seeds)

```bash
python scripts/screen.py make-configs --arms <arm1>,<arm2>
python scripts/screen.py manifest --arms <arm1>,<arm2> --seeds 11,12,13 --tag <tag>
qsub -t 1-<n> -v MANIFEST=$TEAM/runs/screen/manifest_<tag>.tsv scripts/qsub/screen_run.qsub
```

Submit from a pinned, clean worktree: a running job reads the live tree.

### K-curve with confidence intervals (K = 0..32)

```bash
python scripts/eval_long_k.py --run $TEAM/runs/<run_name> --ks $(seq -s, 0 32) --out <dir>
python scripts/k_curve_ci.py --runs <run_s11>/tiles.npz <run_s12>/tiles.npz <run_s13>/tiles.npz \
       --compare <control runs ...> --out k_curve_ci.json
```

### Build the hand-in package

```bash
python scripts/build_final_package.py --run $TEAM/runs/<final_run> --out $TEAM/handin/<folder>
qsub scripts/qsub/w6_final_package_check.qsub   # offline run, compared bit for bit with the evaluator
```

### Tests

```bash
qsub scripts/qsub/test_suite.qsub                 # staff unittest suite + pytest + ruff
```

## Rules we follow

- **Data:** only the staff data package and its split manifests are used. Evaluation labels are never
  fetched or reconstructed.
- **Seeds:** seed 523 is the staff stress seed and is never used for training.
- **Pre-registration:** every control gets a written prediction before it is evaluated (`experiments/`).
- **Traceability:** every reported number comes from a committed script and an output artifact that
  records seed, git hash, GPU-hours and peak memory.
- **Known limitations** each get a row in [docs/KNOWN_LIMITATIONS.md](docs/KNOWN_LIMITATIONS.md).

## Documentation map

| Document | Purpose |
|---|---|
| [docs/GETTING_STARTED.md](docs/GETTING_STARTED.md) | Concepts, setup and the first day on the SCC |
| [docs/HANDBOOK.html](docs/HANDBOOK.html) | Team handbook |
| [docs/TASK_OVERVIEW.md](docs/TASK_OVERVIEW.md) · [docs/TEAM_TODO.md](docs/TEAM_TODO.md) | Who does what, what is open |
| [DECISIONS.md](DECISIONS.md) | Every decision with evidence and alternatives |
| [docs/KNOWN_LIMITATIONS.md](docs/KNOWN_LIMITATIONS.md) | Open and closed limitations (KL rows) |
| [docs/REPORT_FACTS.md](docs/REPORT_FACTS.md) | Facts for the report: final model, CV estimate, controls, what was tested, caveats (section 0) |
| [docs/REPORT_OVERVIEW.md](docs/REPORT_OVERVIEW.md) | Every refiner arm on dev with control, delta and verdict (generated; figures in `docs/figures/report/`) |
| [docs/SCREEN_RESULTS.md](docs/SCREEN_RESULTS.md) · [docs/RESULTS_TABLES.md](docs/RESULTS_TABLES.md) | v2 screen waves 1-3 (Oct-Nov 2) and v1 refiner tables (Oct); generated snapshots of those phases |
| [docs/STAFF_ANSWERS.md](docs/STAFF_ANSWERS.md) | Staff rulings and hand-in facts |
| [docs/RESEARCH_WAVE_2026-11-20.md](docs/RESEARCH_WAVE_2026-11-20.md) | Audit and test plans (20 Nov) |
| [handout/project_a.pdf](handout/project_a.pdf) | Course handout (contract, metrics, grading) |

## Team

| Member | Main areas |
|---|---|
| Philipp Trollmann | Refiner architecture and training, screens, evaluation tooling, hand-in packaging |
| Rocío Rodríguez Quiroz | Encoder (DINOv2/DINOv3), first-guess head H0, control experiments |
| Tzu-tong Lee | Core-dropout experiments, stress tests |

The full contribution log will be part of the final report ([docs/CONTRIBUTIONS.md](docs/CONTRIBUTIONS.md)).

## Acknowledgements

- **Course:** handout, starter kit (`cli/`) and data by the EC523 course staff, Boston University.
- **Encoders:**
  - DINOv2: Oquab et al., 2023.
  - DINOv3: Siméoni et al., 2025. **Built with DINOv3**: DINOv3 weights are used under the
    [DINOv3 License](https://ai.meta.com/resources/models-and-libraries/dinov3-license).
  - Both are loaded through [timm](https://github.com/huggingface/pytorch-image-models).
- **Losses:** clDice (Shit et al., CVPR 2021); Lovász hinge (Berman et al., CVPR 2018).
- **Looped and recurrent training:** progressive loss (Bansal et al., NeurIPS 2022).
- **Compute:** Boston University Shared Computing Cluster.

AI assistance was used for coding and research, as disclosed per the course policy. The report and slides
are written by the team.
