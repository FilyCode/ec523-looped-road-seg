# Decision log

## D001 — Repository layout (2026-10-06)

**Decision**: One private repo, `FilyCode/ec523-looped-road-seg`, containing the staff starter
kit exactly as distributed (`cli/`, `handout/`, `README.md`, `VALIDATION.md`) plus team
scaffolding. Staff-owned files stay unmodified so diffs against the official release stay clean.

**Data and weights are never committed** (`.gitignore`): course data, checkpoints
(`*.safetensors`), runs and caches live on SCC project storage. Results that go into the report
are reproduced from committed scripts and configs.

**Claude Code**: the repo carries only project rules (`CLAUDE.md`, `.claude/settings.json`).
Personal agents/skills of individual members stay outside the repo.

## D002 — Frozen DINOv2-B/14 as stand-in encoder (2026-10-15)

**Decision**: Proceed with a frozen DINOv2-B/14 at 896 px as the encoder E (plus our small conv
head H0). Switch whenever staff's written answer or the staff encoder (arrives with midway
validation, Nov 2) requires it.

**Why**: Whether a publicly pretrained encoder is allowed (handout: no outside-model advantage in
the main track) is **unconfirmed with staff**. Waiting would stall the refiner work.

**Consequences / open points**: Get the answer in writing before any leaderboard checkpoint. A
switch means retraining the refiner (about one GPU day). Encoder details live in
`roadseg/active_encoder.py`, but switching is **not yet a one-file edit** (final review F2:
`roadseg/train.py`, `roadseg/train_h0.py`, `scripts/train_refiner.py`, `scripts/gpu_checks.py` and
`scripts/save_encoder.py` import dinov2 directly). See the plan, "Switching encoders".

## D003 — Val split by tile: dev / holdout (2026-10-15)

**Decision**: Val is split by tile into dev 1112 (tuning) and holdout 557, seed 20261014; the
300 probe tiles are forced into dev. Train (2522) is untouched. The split is `splits/roadseg_v1.csv`.
The holdout is opened only for midway/final numbers, only with `--allow-holdout`.

**Why**: One untouched set for the numbers we report, while dev stays free for tuning.

**Consequences / open points**: Holdout tiles are same-district and spatially adjacent to dev, so
holdout is not an independent-site test (seat measurement, plan Task 11 Step 4b). Label it that
way in the report. Never tune on holdout. The only code guard is the name check in
`scripts/run_eval.py`, so this rule is also in `CLAUDE.md`.

## D004 — Refiner location and readout init (2026-10-15)

**Decision**: The refiner lives in `cli/submission/refiner.py`. The readout is initialised with
normal std 1e-4, not zero.

**Why**: Staff `predict.py` hashes only `cli/submission/`, so code outside it would not be part of
the submitted hash. A zero readout makes an untrained K=4 run equal K=0 and fails the staff tests
`test_updates_change_prediction` and `test_feedback_interventions_change_demo`.

**Consequences / open points**: `refiner.py` stays frozen through the midway run.

## D005 — Environment policy (2026-10-15)

**Decision**: One shared conda env, `/projectnb/ec523kb/students/phitro/envs/ec523-roadseg`. Never
`pip` or `conda install` into it by hand (env drift incident 2026-10-10). To add a package: edit
`environment.yml`, commit, rebuild with `env/build_env.qsub`. No rebuild before midway (ruling R12:
a rebuild between the feature-cache build and the GPU checks risks cache != live).

**Why**: Reproducibility; the cache and GPU checks were certified on the live env.

**Consequences / open points**: `env/requirements-lock.txt` is a freeze of the live env (it still
lists notebook/jupyterlab, which `environment.yml` dropped). Clean rebuild and re-freeze are
deferred to 2026-11-03.
