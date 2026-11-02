Status: Archived 2026-11-02: done (implemented as docs/history/plans/2026-10-14-refiner-v1.md).

# Refiner v1 — design (through midway, Nov 2)

Status: approved 2026-10-14; deviations recorded in the plan's "Spec corrections" (`docs/history/plans/2026-10-14-refiner-v1.md`).
Next step after approval: an implementation plan (`docs/superpowers/plans/`).

## 1. Goal and success

A simple, working, reproducible pipeline for the midway comparison, built so we can
improve it afterwards and so teammates can swap in their own parts:

- frozen encoder **E** + initial head **H0** → looped refiner (course contract) → staff
  `predict.py` / `evaluate.py` / `score.py`;
- one command scores any implementation on the same data, so ours and the teammates'
  versions compare fairly;
- success for midway: a trained refiner whose dev score at K=1,2,4 beats K=0 (H0 alone),
  with the K-sweep, the stress score and a first failure gallery.

Not in scope here: the final experiments (state reset, feedback removal, matched
non-recurrent control, H1 study), the report text (students write it — course AI policy),
the encoder upgrade (see §3).

## 2. Team model

Mixed: Philipp builds this reference implementation; teammates build their own variants,
reuse parts of ours, test and review. Everything shares the interfaces below, the data
split, the feature cache and the evaluation harness. The team picks one version (or merges
the best parts) after comparing on `dev`.

## 3. Encoder and H0

- **E = frozen DINOv2-B/14** (`timm` `vit_base_patch14_dinov2.lvd142m`), input resized
  1024→896 so the grid is 64×64 (same as 1/16), 768 channels, ImageNet normalisation.
- **H0 = small head** (two 3×3 conv, 128 ch, GroupNorm, GELU, 1×1), trained on all of
  Train, bilinear upsampling to 1024. Deliberately simple, close to what a staff baseline
  likely looks like, so refiner gains are honest.
- Evidence (throwaway probe, job 8059822, `scratch/probe/probe_results.json`; 400 Train
  tiles, 300 Val tiles 150/150, one seed): quality A = 0.454 (DINOv2 small head) vs 0.412
  (ConvNeXt-T small head); road IoU 0.540; boundary IoU 0.060 for every run because of
  1/16 bilinear upsampling. Not comparable to published LoveDA numbers (different split,
  binary task, subset).
- **Staff encoder:** released after the midterm; owner's reading is that it is a baseline
  and we may keep (and later improve) our own. Our E/H0 follows the staff adapter contract,
  so both can be run and compared. Encoder improvements come after midway.
- License-clean: no checkpoint trained with LoveDA labels (e.g. RemoteCLIP is excluded).

## 4. Interfaces that do not change

- **Encoder adapter** = staff baseline contract: `forward(rgb[B,3,H,W] in [0,1]) ->
  (features[B,C,h,w], logits[B,1,H,W])`, attribute `feature_channels`. Ours:
  `roadseg/encoders/dinov2.py`.
- **Refiner** = course contract (`build_refiner(feature_channels)`, `initialize(f, y0)`
  without calling the core, `step(f, z, y)` calling `model.core` exactly once). Ours lives
  in `roadseg/refiner.py`, exposed by `cli/submission/model.py`. A teammate's refiner can
  live in its own `submission_<name>/`.
- **Runner integration without editing staff files:** `scripts/predict.py` replaces
  `baseline.load_official_baseline` with our adapter loader, then calls the staff
  `predict.main()` unchanged. `run.json` then records our encoder checkpoint hash as the
  baseline hash.

## 5. Data, split, cache

- Data: `/projectnb/ec523kb/projects/RoadSeg/dataset/{Train,Val}/{Urban,Rural}`; road=3,
  ignore=0, rest non-road. Our own loader (staff `code/dataset.py` clips class 7).
- **Committed split file** `splits/roadseg_v1.csv` (split, domain, id, image sha256, mask
  sha256), checked against disk. **Val is split by tile, stratified by domain, fixed seed:
  `dev` 2/3 (tuning) and `holdout` 1/3 (opened only for midway and final numbers).** Train
  is for training only.
- Staff-format manifests are generated from the split file, never hand-edited.
- **Feature cache** of frozen-E features (fp16/bf16, 64×64×768 ≈ 6.3 MB per tile, ≈ 26 GB
  for Train+Val) in the team folder
  `/projectnb/ec523kb/students/phitro/team_shared/features/` (ACL: rrquiroz, tblst800;
  not visible to the class). H0 runs on cached features, so y0 is not cached. Stressed
  copies (staff `make_stress` functions, our seeds, never 523) need a size budget — decide
  in the plan from measured numbers.
- Cache files carry the encoder name, checkpoint hash and preprocessing in their metadata;
  a reader refuses a mismatch.

## 6. Evaluation harness

`scripts/evaluate.py`: one command → predict K = 0,1,2,4,6,8 and stress K=4 → staff
`evaluate.py` → staff `score.py` → one report with per-domain and per-stress-family
numbers, time and peak memory. Every implementation is scored by this command.
Every training run writes config, seed, git hash, GPU-hours, peak memory and metrics to
`team_shared/runs/<name>/` (not git).

## 7. Refiner v1

Per step (`roadseg/refiner.py`):

1. **Tokenise y:** PixelUnshuffle(16) → 256 values per 16×16 block → linear to d. Keeps
   sub-token detail (audit: rural road width median ≈ 14 px, below one token).
2. **Fuse:** `proj(f)` (computed once in `initialize`) + `proj(y-tokens)` + `z`.
3. **Core:** 2–3 window-attention blocks, d = 192, plus a few global tokens for long-range
   context. Explicit attention (matmul + relative bias + mask + softmax), not fused SDPA,
   to keep runs bit-exact under `torch.use_deterministic_algorithms(True)`. One call per
   step.
4. **Decode at full resolution:** linear → PixelShuffle(16) → Δ at 1024²;
   `y ← y + 4·tanh(Δ/4)`, tanh last, head zero-initialised so K=0 equals H0.
5. **State:** `z ← core output`.

No step counter, no K input, no dropout or randomness in `step()`.

## 8. Training

- Reads cached features; H0 frozen after its own training.
- Loss per step: BCE + Lovász hinge (valid-pixel mask, fp32) + soft clDice (skeleton
  iterations set from measured road widths, not the library default). K sampled from
  {1,2,4} with some 6 for stability. Default: backprop through all K steps; fall back to
  detaching between supervised steps (TRM-style) if the memory profile requires it.
- EMA weights; one checkpoint valid at every K.
- Augmentation: flips / 90° rotations applied to features and labels alike (approximate
  for a ViT — checked on dev); stress copies so the stress term (20 % of the score) is seen.
- Corrupted-ground-truth pretraining: optional, later ablation only.

## 9. Checks before and during

- Tokeniser round-trip ceiling: ground truth → tokens → decode → clDice/BIoU ceiling.
- Overfit 8 tiles at K=1, then K=4.
- GPU prefix bit-exactness (K=2 equals the first two steps of K=4) for E+H0+refiner.
- Memory profile at K=4 on full 1024² tiles; crops only if a tile does not fit 48 GB.
- CPU compliance tests with random weights in `tests/` (contract, core-once, prefix,
  z changes, y feedback) — fast gate on every change, plus `ruff`.

## 10. Proposed layout

`roadseg/` (package: data, encoders, refiner, losses, train), `scripts/` (CLI entry
points, qsub files), `splits/`, `configs/`, `tests/`, `experiments/` (pre-registered
predictions + results). Big files never in git.

## 11. Open points for the plan

- Stress-cache budget (§5) and whether to compute stressed features on the fly.
- Number of global tokens and window size (start small; tune on dev).
- Exact GPU-hour budget per run (no course cap announced yet).
