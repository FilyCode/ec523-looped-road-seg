# EC523 Project A — Looped transformers for road segmentation

Team of three (Fall 2026). Shared repo: `FilyCode/ec523-looped-road-seg` (private).
This file is for anyone on the team who uses Claude Code; it holds project rules only.
Personal tooling of individual members lives outside the repo.

## Read first

- `handout/project_a.tex` — course handout (staff review draft). Source of truth for the
  contract, metrics, rules and grading.
- `handout/EC523_ProjectA_Outline.pdf` (`.docx` source) — our team's plan: Must/Should/Could,
  timeline with gates G1–G4, roles, experiments 1–5, hypothesis H1.
- `cli/README.md` — runner, evaluator and student interface.
- `PROJECT_STATE.md` — where we are (header current as of 29 Nov: final model trained and packaged, D061-D065).
  `DECISIONS.md` — why things are the way they are. `docs/REPORT_FACTS.md` section 0 — facts and claim ledger for the report.

## Hard rules (eligibility — breaking one invalidates the entry)

- `cli/submission/` is ours. **Staff own** `cli/baseline.py`, `predict.py`, `common.py`,
  `metrics.py`, `evaluate.py`, `score.py`, `make_stress.py`. Do not edit them; wrap them.
- Contract: `build_refiner(feature_channels)`, `initialize(f, y0)`, `step(f, z, y)`; one
  `model.core` reused every step; carry `z`, feed back `y`; the runner never passes the total K.
  Allowed by the TA (2026-11-01, `docs/STAFF_ANSWERS.md`): the RGB image as part of the features, a step
  count kept inside `z`, and post-processing of the mask;
  no independent segmentation bypass; staff weights and normalisation frozen.
- Prefix consistency: steps 0–2 of a K=4 run must equal a separate K=2 run bit for bit
  (eval mode). No dropout/stochastic depth at inference.
- Fixed threshold 0.5. No ensembles, TTA, per-K checkpoints, outside data, or outside models other than the
  encoder: pretrained encoders from anywhere are allowed (professor, 2026-10-16; DECISIONS D002).
- Data: only the staff-supplied package and its split manifests. Never look for, download
  or reconstruct evaluation labels (the data derives from a public dataset — do not fetch it).
  Crops stay in their tile's split. Seed 523 is the staff stress seed; never train with it.
- Val is split by tile into dev (tuning) and holdout (DECISIONS D003). The holdout is no longer
  untouched: all labelled data may be used (D030), it sits inside the 5-fold CV (KL-122), and 86 holdout
  tiles train the val_like H0 (D042). Open it for midway/final numbers only with `--allow-holdout`
  (name-only guard, KL-043), and make no untouched-holdout claim in the report.
- Final hand-in (professor, 2026-11-29, `docs/STAFF_ANSWERS.md`): pretrained weights used unchanged are not
  submitted, only a download link in the Gradescope comments; our own checkpoints are submitted. The final
  package downloads the pinned DINOv3-L revision or takes `--encoder-weights` (D064). Do not edit
  `handin/final/` without rebuilding and re-checking the package (`scripts/qsub/w6_final_package_check.qsub`).

## AI use (course policy, handout §11)

AI may assist coding and research. **The report and slides are written by us**; AI is
limited to grammatical clarity there. No AI in presentations or quizzes. Every member
must be able to explain every submitted line. Disclose AI and code use in the report.
So: Claude does not draft report or slide prose.

## Engineering

- Python 3.12, pinned versions in `cli/requirements.txt` (torch 2.6.0, scikit-image 0.25.2).
  Use the team conda env `/projectnb/ec523kb/students/phitro/envs/ec523-roadseg`. Never
  `pip`/`conda install` into it by hand: edit `environment.yml`, commit, rebuild with
  `env/build_env.qsub` (DECISIONS D005).
- Tests (in a qsub job or the env, not on a login node): staff suite
  `cd cli && python -m unittest discover -s tests` (27 tests), ours `python -m pytest tests -q`,
  lint `ruff check .`. Keep them green.
- Every reported number comes from a committed script plus an output artifact, with seed,
  git hash, GPU-hours and peak memory logged. No hand-typed numbers in tables.
- Every control gets a written prediction **before** it is evaluated (outline §9; `DECISIONS.md` D009:
  the prediction gates evaluation, not training).
- Known limitations live in docs/KNOWN_LIMITATIONS.md; every new one gets a row there.
- **DINOv3-L runs need `ROADSEG_ENCODER_MODULE=roadseg.encoders.side_v3l`**, passed with `qsub -v ...,ROADSEG_ENCODER_MODULE=roadseg.encoders.side_v3l` (weights: `$TEAM/weights/dinov3_l16_1024`). Without it every script silently uses DINOv2. From PR w12 on, CV manifests record the encoder and refuse a mismatch.

## BU SCC

- SGE project for this course: `-P ec523kb`. Target GPU: one L40S (48 GB).
- Never train, run test suites or anything long on a login node — submit with `qsub`.
- Data, checkpoints, caches and venvs stay out of git and out of `$HOME` (10 GB quota).
  `*.safetensors`, `data/`, `outputs/`, `runs/` are gitignored.
