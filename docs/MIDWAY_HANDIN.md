# Midway hand-in (Gradescope, due 2026-11-02)

Staff requirements: `docs/STAFF_ANSWERS.md` (Piazza, 2026-11-01). Model: the D020 midway model, screen arm `strip`
seed 13 (`REPORT_FACTS.md` §8d), unchanged.

## The package

Code on branch `feat/midway-handin` (the worktree `worktrees/midway-handin` is removed, the code stays on the branch; f90c716 plus fixes 7017ab7 and the
miniconda-unload fix, then 68e7405 for the staff coding FAQ of 2026-11-01):

| Path | Role |
|---|---|
| `handin/midway/infer.py` | the grader's command: file or folder in, final masks `masks_K4/<id>.png` out (1 = road, 0 = non-road, input size); `--all-rounds` adds `masks_K0..K3` |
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

## Staff coding FAQ (Piazza, 2026-11-01) and what changed

The FAQ asks that the output folder say which refine round it holds, that the refiner assert the intermediate
results are present, and that the zip hold nothing unneeded. Commit 68e7405: final masks go to `masks_K<K>/`
(`run.json` names it), `--all-rounds` writes every round from one loop run, phase 2 asserts every feature file
(64x64 grid) before refining, and the builder drops `__pycache__`. Hardware in the FAQ: one 48 GB GPU, 32 GB RAM,
16 cores; features stay on disk, one image in memory at a time. The first package (8390657) is kept in
`$TEAM/handin/superseded_v1/`.

## Verification (job 8392064: PASS, 2026-11-01 23:35; supersedes 8390657)

Earlier attempts: 8389536 (build bug, dinov2_core import; also stuck in queue on mem_per_core=16G),
8390621 (part A passed, 0 differing pixels; part B hit an Lmod miniconda/python3 conflict). Zip: 9.8 MiB.

`verify_midway.qsub` on 20 urban + 20 rural dev tiles. Result: `$TEAM/handin/midway_2026-11-02.verify/VERIFY_RESULT.json`,
log `$TEAM/runs/logs/rs_midway_verify.8390657.log`. Result: K4 and K0 masks 0 pixels differing from the
staff runner (40 tiles, 41,943,040 px each); fresh venv 0 differing; single file = folder run; 700x800 in -> 700x800 out;
`--all-rounds` folders masks_K0..K4 and its masks_K0 = a separate K=0 run (0 differing); zip without `__pycache__`
(16 entries, 9.8 MiB). Log `rs_midway_verify.8392064.log`.

- K=4 and K=0 masks vs the staff runner's masks of the same model (`v2s_strip_s13/eval_dev_submission/pred_k{4,0}`,
  job 8324848): pixels differing must be 0.
- Run with an empty HF cache (so the encoder is really downloaded and hash-checked).
- Single-file mode equals the folder run; a 700×800 input gives a 700×800 mask.
- Fresh python3.12 venv from `requirements.txt` only, unzipped package in an empty folder: identical masks.

## Handing in

1. Copy `$TEAM/handin/midway_2026-11-02.zip` to a laptop (scp or SCC OnDemand).
2. Gradescope, "Midway Submission": upload the zip, group submission, add the teammates.
3. Gradescope, "Midway Report": the report (syllabus template; method + future ideas, `IMPROVEMENT_IDEAS.md`).

## Submitted

2026-11-02: Philipp uploaded the zip (sha256 37d8f6d39879790c…, verify 8392064) to Gradescope "Midway Submission" and the
report PDF to "Midway Report".
