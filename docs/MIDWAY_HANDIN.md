# Midway hand-in (Gradescope, due 2026-11-02)

Staff requirements: `docs/STAFF_ANSWERS.md` (Piazza, 2026-11-01). Model: the D020 midway model, screen arm `strip`
seed 13 (`REPORT_FACTS.md` §8d), unchanged.

## The package

Code on branch `feat/midway-handin` (worktree `worktrees/midway-handin`, commit f90c716):

| Path | Role |
|---|---|
| `handin/midway/infer.py` | the grader's command: file or folder in, `masks/<id>.png` out (1 = road, 0 = non-road, input size) |
| `handin/midway/README.md`, `requirements.txt` | setup, usage, outputs; pinned versions (Python 3.12, torch 2.6.0, timm 1.0.30) |
| `handin/midway/dinov2_encoder.py` | encoder constants + weight-hash check; bundles `dinov2_core.py` (copy of `roadseg/encoders/dinov2.py`) |
| `scripts/build_midway_package.py` | builds the folder + zip; refuses weights whose sha256 differs from the evaluated midway model |
| `scripts/qsub/verify_midway.qsub` | builds, then verifies on 40 dev tiles (below) |
| `tests/test_midway_handin.py` | shim constants equal `roadseg.active_encoder`; the weight hash detects one changed value |

Built package: `$TEAM/handin/midway_2026-11-02/` and `$TEAM/handin/midway_2026-11-02.zip`.

- Weights inside: `refiner.safetensors` (= `$TEAM/runs/v2s_strip_s13/refiner_ema.safetensors`, sha256 b1b65433…),
  `h0.safetensors` (the `head.*` tensors of `baseline_h0_v1.safetensors`, sha256 5b8a77b3…),
  `encoder_tensors.sha256`.
- Encoder weights are **not** included (owner, 2026-11-01): `infer.py` downloads DINOv2 through timm (Hugging Face
  Hub) and stops unless every tensor matches the training copy. To include them instead:
  `build_midway_package.py --with-encoder` (about +355 MB).
- `infer.py` runs in two phases, as staff suggested: encode all images to `out/_features/`, free the encoder,
  then H0 + exactly K steps (default 4). Non-1024 inputs are resized to 1024 for the model and the probability is
  resized back.

## Verification (job 8389536)

`verify_midway.qsub` on 20 urban + 20 rural dev tiles. Result: `$TEAM/handin/midway_2026-11-02.verify/VERIFY_RESULT.json`,
log `$TEAM/runs/logs/rs_midway_verify.8389536.log`.

- K=4 and K=0 masks vs the staff runner's masks of the same model (`v2s_strip_s13/eval_dev_submission/pred_k{4,0}`,
  job 8324848): pixels differing must be 0.
- Run with an empty HF cache (so the encoder is really downloaded and hash-checked).
- Single-file mode equals the folder run; a 700×800 input gives a 700×800 mask.
- Fresh python3.12 venv from `requirements.txt` only, unzipped package in an empty folder: identical masks.

## Handing in

1. Copy `$TEAM/handin/midway_2026-11-02.zip` to a laptop (scp or SCC OnDemand).
2. Gradescope, "Midway Submission": upload the zip, group submission, add the teammates.
3. Gradescope, "Midway Report": the report (syllabus template; method + future ideas, `IMPROVEMENT_IDEAS.md`).
