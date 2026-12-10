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

**Why**: Waiting for the staff encoder would stall the refiner work. **Eligibility confirmed 2026-10-16**
(professor, in writing, relayed by the owner): "You can use pretrained encoders from anywhere, or you may train an encoder to use. Also after the midterm, you can feel free to use our provided baseline encoder, which is up to you."

**Consequences / open points**: DINOv2 is eligible; using the staff baseline encoder after the midterm is
optional (team choice, not required). A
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

## D006 — Controls: run all three, A first, then B and C (2026-10-16)

**Decision**: Run all three control runs from `PROJECT_STATE.md` O1. **A** (matched one-step control:
same model and recipe, trained with K=1 only, `configs/refiner_v1_k1.json`) runs first. After A is done
and any adjustments are made, **B** (one-step control with per-step cap 16) and **C** (non-recurrent
unrolled control, 4 untied cores) follow as heavier runs.

**Why**: Each control separates a different explanation of an A(4) − A(1) gain. A is config-only, costs (estimate, O1)
under 1 GPU-hour and runs through the staff runner, but leaves the cap confound (K=1 cannot flip a pixel
with |y0| > 4; plan "Final review F1"). B removes the cap confound (same reach as 4 looped steps).
C tests whether weight sharing matters (looped vs unrolled with untied cores). Together they test whether
the refiner and weight sharing work.

**Consequences / open points**:
- Every control gets its written prediction **before** it runs (`CLAUDE.md`, outline §9): the team
  commits it in `experiments/` (for A: in `experiments/E0_refiner_v1_midway.md`) before the job is
  submitted; the git timestamp is the proof. **Amended 2026-10-18 by D009:** the prediction gates the
  evaluation, not the training.
- A is ready: config plus comparison tooling (`scripts/paired_bootstrap.py --compare`,
  `scripts/strata.py`; commits `bf0adff`, `0bea77b`). Commands: plan Task 11.
- B needs a persistent cap in `cli/submission/refiner.py` so the staff-runner evaluation sees it, and a
  GPU-check rerun (the refiner is frozen through the midway run, D004). B is being built by rrquiroz in
  her own clone (GPU checks job 8171153), not yet in this repo. C has about 4× the core parameters and
  cannot run in the staff runner as a submission, so it is evaluated offline (designed 2026-10-18, below).
  **Amended 2026-10-22 by D010:** B is implemented with Rocio's own `*_capb` scripts, not in
  `cli/submission/refiner.py`; trained in job 8250419.
- **Added 2026-10-16 (owner): control 2c, retrained no-feedback** (team outline control 2c). What: the
  same model and recipe as the main run (`configs/refiner_v1_nofb.json` differs from
  `configs/refiner_v1.json` only in `name` and `"feedback": "initial"`), trained with y0 fed to every
  step instead of the previous output; the state z is still carried (`roadseg/train.py:unroll_loss`).
  Why: the staff `--ablation no-mask-feedback` feeds y0 every step, and our step is
  y = previous_logits + 4 tanh(delta/4), so under that ablation each step outputs y0 plus one capped
  delta; a model trained with feedback is evaluated off its training path. 2c trains exactly that
  path, which removes this residual-path confound from the feedback comparison. How evaluated:
  `scripts/run_eval.py --ablation no-mask-feedback` (qsub `ABLATION=no-mask-feedback`), i.e. the staff
  runner on the path it was trained on (CPU test: `tests/test_train.py::test_feedback_initial_matches_staff_no_mask_feedback`);
  staff `score.combine` refuses any ablation, so its `report.json` has `"score": null` and per-K results
  (KL-066). Order: after A; B, C and 2c are the follow-up controls. Its prediction goes into
  `experiments/` (the E0 pre-registration) before any control is evaluated.
- **Added 2026-10-18 (owner): control C design.** Untie only the core: 4 `Core` modules, one per step;
  fproj, ytok, readout and global tokens stay shared (same seeded init as the main run). Evaluated
  offline through our runner wrapper plus the unchanged staff evaluate (`scripts/run_eval.py --variant
  untied`, qsub `VARIANT=untied`), at K in {0,1,2,4} only. `configs/refiner_v1_untied.json` differs from
  the main config only in `name`, `"p_k6": 0.0` and `"variant": "untied"`. Code `roadseg/unrolled.py`
  (d9bb438); trained as job 8171751 (git dc6d8ea, clean). Known confounds: core parameters 5,356,104,
  over the 5M target (KL-072); recipe not exactly matched because `p_k6` is 0 (KL-071); other limits
  KL-070, KL-073, KL-074.

## D007 — G1 and G2: audit by scripts, no role assignment, G2 for every member (2026-10-16)

**Decision**: Gate G1 (data audit + memory table) is done by committed scripts:
`scripts/data_audit.py` and `scripts/memory_table.py` (job 8140985) generate `docs/DATA_AUDIT.md` and
`docs/MEMORY_TABLE.md` (commit `aae1d06`). The outline's roles A/B/C are not assigned; everybody
participates. Gate G2: every member runs the end-to-end smoke `scripts/qsub/g2_smoke.qsub` on their own
SCC account, from their own clone.

**Why**: Numbers in the repo come from a committed script plus an artifact (`CLAUDE.md`). G2 is meant to
show that the pipeline runs for each of us, which includes each account's access to the team folder and
the shared env; a run on the owner's account cannot show that.

**Consequences / open points**: The owner's G2 passed (job 8140986: pytest 99 passed, staff 27 OK,
`G2_OK`). Teammates (SCC `rrquiroz`, `tblst800`) have not run it yet; step-by-step in
`docs/GETTING_STARTED.md` §6. Teammates work in their own clone, because the owner's checkout is not
writable for them. `DATA_AUDIT.md` and `MEMORY_TABLE.md` are regenerated by
`qsub scripts/qsub/data_audit.qsub`, never edited by hand.

## D008 — Crop size: full 1024 px tiles for training and evaluation (2026-10-16)

**Decision**: The refiner trains and is evaluated on full 1024 px tiles (64x64 token grid). No crops.

**Why**: The 1024 px training step fits: 21.69 GiB at batch 8, 6 steps (14.70 GiB at 4 steps), job
8135452, `$TEAM/runs/gpu_checks/result.json`; handout target <= 32 GiB. Evaluation is always on full
tiles. Training on full tiles keeps the token-grid extent identical in training and evaluation, which
matters because `fproj` uses GroupNorm over the whole grid (ruling R5; with crops it would have to
become per-token LayerNorm and be retrained). 512 px is measured for the record only, by
`scripts/memory_profile.py` (`scripts/qsub/memory_profile.qsub`): job 8149459 (512 px: 5.51 GiB at 6 steps, 3.76 GiB at 4 steps; 1024 px re-measured 21.39 / 14.37 GiB); rows land in
`docs/MEMORY_TABLE.md`.

**Consequences / open points**: If the 512 px row shows a large saving it does not change this
decision unless a later control (B, C) no longer fits at 1024 px; then revisit with R5 in mind.

## D009 — The pre-registration gates evaluation, not training (2026-10-18)

(Superseded in part by the amendment below.)

**Decision**: `experiments/E0_refiner_v1_midway.md` (predictions for the main run, controls A, 2c and C,
and the two staff ablations) is committed before **any dev or holdout evaluation** of these checkpoints,
staff ablations included. Training may come first. Control B's prediction is committed before B is
evaluated.

**Why**: The main run, control A, 2c and C were trained (jobs 8149369, 8149370, 8171438, 8171751) before
E0 was written. Training produces no dev number, and no evaluation artifact (`report.json`,
`eval_k*.json`) existed for these four checkpoints when this was decided (the only ones under `$TEAM/runs`
are G2 smoke outputs of an untrained refiner), so the predictions can still be
proven wrong. This amends D006 and the `CLAUDE.md` rule, which said "before it runs".

**Consequences / open points**: Nobody runs `run_eval` or `run_ablations` on dev or holdout before E0 is
in git (a warning stands above the commands in `docs/GETTING_STARTED.md` §7; no code guard, owner
choice). Any report that calls the predictions pre-registered states that they came after training but
before evaluation (KL-077).

**Amendment (2026-10-24)**: The rationale above was true on 2026-10-18, but the main run was evaluated on dev
on 2026-10-20 (job 8199927, from a dirty tree at `81e1e46`) before `experiments/E0_refiner_v1_midway.md` was committed,
and that file first said no evaluation artifact existed. The main-run K-curve is therefore a retrospective observation,
not a prediction (E0 rewritten as a retrospective record, 2026-10-25). Registered tests: E1, E2, E3 and control B.
Controls A and 2c are evaluated and interpreted under E2/E3; control C is exploratory. A clean main-run re-evaluation
exists (`$TEAM/runs/refiner_v1_s11/eval_dev`, git `a544025`, `git_dirty: false`) and is the one used for comparisons.

**Amendment (2026-10-25)**: Control B's pre-registration (`experiments/E0_refiner_v1_rocio.md`, first commit `2138b35`,
2026-10-23 19:03) is later in git than B's first evaluations (2026-10-23); the text states it was written on 2026-10-20,
but git is the only proof. The team adjudicates how the report words B's order (KL-077).

## D010 — New refiner arms are LoopRefiner subclasses; control B keeps its own scripts (2026-10-22)

**Decision**: The E1 average-pooling arm is `roadseg/variants.py:AvgPoolRefiner`, a `LoopRefiner` subclass
that changes only the answer tokeniser (`avg_pool2d(tanh(y/4), 16)` → `Linear(1, 192)`; 48,960 fewer
parameters). It is selected by config `"variant": "avgpool"` (`roadseg/unrolled.py:builder`) and by
`scripts/run_eval.py --variant avgpool`, and runs through the unchanged staff runner by replacing
`predict.build_refiner` (the control C pattern). Control B is trained and evaluated with Rocio's own scripts
(`train_refiner_capb.py`, `run_eval_capb.py`, `run_predict_capb.py`; B trained at `db806d6`, B's clean evaluation at
`1b2f2c1`, cap16k4's at `db806d6`, same `submission_capb_source_sha256`), with an
assert that the checkpoint holds `cap` = 16.0 and her `source_hash()` recorded.

**Why**: One train/eval path for every arm keeps report fields uniform for `paired_bootstrap`, `strata`,
`stress_regions` and `width_recall`; the subclass is 30 lines and tested for prefix bit-exactness, one core
call per step and within-token invariance (`tests/test_variants.py`). B was already written, GPU-checked
and trained (job 8250419) through its own scripts.

**Alternatives**: a copied submission package with a `sys.modules` redirect (B's pattern; rejected for E1:
duplicates the refiner and the eval script); a `CapRefiner` copy of B for the shared path (rejected in plan
critique: ~70 lines plus an equivalence test for one run).

**Consequences / open points**: Two eval paths exist (run_eval vs run_eval_capb), KL-087. Revisit if B
needs more tooling than those two scripts.

## D011 — E1 width instruments (2026-10-22)

**Decision**: GT road = label 3, valid = label ≠ 0, prediction = staff mask ∧ valid (as
`cli/metrics.py:image_counts`). On the Zhang skeleton of GT road, `w2 = 2·EDT(GT road)`. For straight
roads `w2 = w` (even w) or `w + 1` (odd w), so 15- and 16-px roads both read 16. Bins: narrow `w2 ≤ 16`
(at most one 16-px token wide), wide `w2 > 16` (`--narrow-max`). Per bin: staff hit rule (bins sum
exactly to `skeleton_recall_hits`), a 2-px tolerant hit, and on narrow hit pixels the width ratio
`Σ 2·EDT(pred) / Σ w2`. Pixel IoU and clDice use staff `summarize`; width-bin pools that are empty are
`None`. Seeds 11, 12, 13 per arm. Implemented in `scripts/width_recall.py`.

**Why**: Staff-rule recall alone cannot see geometry: a prediction that fills whole 16-px tokens still
hits every narrow centreline (plan critique, domain finding F1); the width ratio and tolerant recall
expose it. The bin edge follows the token stride.

**Alternatives**: `w2 < 16` (puts 15-px roads in "wide"); narrow-bin skeleton precision (deferred, KL-082).

**Consequences / open points**: The edge is design-specific (token stride 16); revisit if the encoder
stride changes (staff encoder, Nov 2). Roads running along a tile edge read +2 px (KL-086).

## D012 — E2 regions and stress inputs (2026-10-22)

**Decision**: Stress inputs are staff `make_stress` for the dev manifest and seed 1002, generated in each
`run_eval` out dir; analyses refuse dirs whose stress `manifest.json` sha256 differ. Regions: `box` =
`rectangle_xywh`; `affected` = box grown by 32 px (2 tokens), clipped to the tile; `outside` = valid px not
in `affected`. Region clDice: skeletons on the full tile, counts inside the region, staff ratio convention.
Road-bearing box = GT road inside `box`; road-free = no GT road inside `affected`. FP rate = predicted road
px / valid px in `box`. Blur has no rectangle in `make_stress`, so blur is reported whole-tile only.
Locality is also measured as a difference-in-differences against the clean prediction of the same tile
and region. Each control is compared at its own K (`--model NAME=DIR[:K]`; A at K=1). Implemented in
`scripts/stress_regions.py`.

**Why**: Raw in-box gain is confounded by headroom (the occluded box starts near zero); the clean
reference removes that (plan critique, domain F4). Full-tile skeletons avoid crop artefacts.

**Alternatives**: a single shared stress dir (dropped: `run_eval` already generates identical sets per
seed); cropped-region clDice (rejected: skeleton artefacts at the crop border).

**Consequences / open points**: Road-bearing occlusion boxes are few: 56/370 (shadow 141/372), so
intervals are wide. Single stress seed (KL-081). Revisit the 32-px margin if the token stride changes.

## D013 — Paired contrasts and seed rule (2026-10-22)

**Decision**: Paired tile bootstrap, 2000 draws, seed 7, the same draw order as
`scripts/paired_bootstrap.py` (`bootstrap_stat`); pooled counts; 2.5/97.5 percentiles; draws where the
statistic is undefined are counted (`n_undefined`) and the interval is `None` if any. E1 pairs seeds by
number (main s11 ↔ avgpool s11, …): per-seed D_s with tile interval, mean of D_s, and the sign rule
"all three D_s > 0". One-seed arms (B, E2 models) get tile-only intervals, conditional on one training run.

**Why**: Three seeds are too few for a two-level (seed then tile) bootstrap to be honest; per-seed values
plus a sign rule show seed spread directly.

**Alternatives**: hierarchical bootstrap (deferred, KL-079); block bootstrap for spatial correlation
(deferred, KL-004/KL-080).

**Consequences / open points**: Revisit if a reviewer or the E1 text requires a single pooled interval.

## D014 — Seed allocation and the seed-swap rule (2026-10-25)

**Decision**: Main and avgpool have 3 seeds (s11–13); controls A, B, 2c, C and cap16k4 have one seed (s11). Every
main-vs-control contrast and the E3 interaction are also computed with main s12 and s13 in place of s11 (controls
unchanged), and `docs/RESULTS_TABLES.md` §5b prints "sign holds on k/3 main seeds" and "CI excludes 0 on k/3". A
between-model difference is cited as a finding only if its sign holds on all three main seeds; a single-run CI is
printed as "CI excludes 0 (one training run per arm)", never as a bare significance flag.

**Why**: The 2026-10-25 review found that s11 is the best main seed and that every between-model CI excluding zero
used s11 (E3 interaction s11 −0.0079 [−0.0126, −0.0034]; s12 −0.0041 [−0.0086, 0.0002]; s13 −0.0018 [−0.0061, 0.0027];
`analysis_2026-10-24/e3_interaction.json`, `analysis_2026-10-25/e3_interaction_s1{2,3}.json`). Training-seed variance
is larger than the tile CI width for these contrasts.

**Alternatives**: more seeds for every control (≈0.2–0.6 GPU-h each; deferred until the staff encoder, KL-003);
hierarchical bootstrap (KL-079).

**Best practice**: report seed variance alongside test-set resampling intervals (Bouthillier et al., "Accounting for
Variance in Machine Learning Benchmarks", MLSys 2021).

**Revisit**: at G3 (Nov 8), when deciding which controls get 3 seeds on the new y0.

## D015 — E3 interaction computed with `contrast_bootstrap.py` (2026-10-25)

**Decision**: The E3 four-term interaction [A(4, cap16k4) − A(1, B)] − [A(4, main) − A(1, A)] and its secondary
contrast are computed by `scripts/contrast_bootstrap.py` (terms with signs, shared tile draws, D013 settings), not by
`scripts/paired_bootstrap.py --compare` as the E3 text names.

**Why**: `paired_bootstrap.py --compare` pairs one other run against the main eval directory; a four-cell interaction
needs all four cells resampled with the same draws in one statistic.

**Alternatives**: combining two `--compare` outputs (wrong: independent draws, CI too wide or too narrow).

**Revisit**: if the E3 text is revised (team).

## D016 — Latency definition (2026-10-25)

**Decision**: Time per tile is the median over dev tiles of the staff per-image `seconds_with_trace_transfer` in
`pred_k{K}/run.json` (staff `timing_note`: includes CPU trace transfer, no warm-up, not an official latency
benchmark). Wall seconds of the whole predict call are a secondary column.

**Why**: Wall time per tile is dominated by model loading, image I/O and mask writing (review of 2026-10-24, F2).

**Alternatives**: a warmed-up GPU timing loop (not the staff path; deferred).

**Revisit**: if staff publish an official latency protocol.

## D017 — Deferred to the staff encoder: H0′ staff scoring and a pinhole-free readout (2026-10-25)

**Decision**: H0′ (head retrained with the refiner loss) stays a labelled point estimate (`RESULTS_TABLES.md` §1b) and
is not scored through the staff path on the stand-in y0. The pinhole artefact (KL-094) is measured and reported
(`analysis_2026-10-25/pinholes.json`, all 1112 dev tiles) but not fixed before the midway; a readout change is decided at
G3 and folded into the retrain on the staff encoder. Hole filling inside the submission is rejected.

**Why**: The staff encoder (Nov 2) replaces y0 and forces a retrain of every arm; work on the stand-in y0 would be
discarded. The artefact moves pooled A by about 0.002–0.003, while it reverses the sign of the K1→K4 clDice and BIoU
changes, so it changes which component claims may be made, not the headline A.

**Alternatives**: fix the readout now and retrain all arms on the stand-in y0 (≈6 GPU-h, discarded on Nov 2);
post-hoc hole filling (a change to the submitted predictor, not an honest model property).

**Revisit**: G3 (Nov 8).


## D018 — v2 screen: one-change arms, seed staging and decision rules (2026-10-25)

**Decision** (owner-approved 2026-10-25): test 38 one-change arms against `base` (v1 retrained from clean 893cffe,
seeds 11–13, jobs 8280322–4); design `docs/history/specs/2026-10-25-v2-screen-design.md`, plan
`docs/history/plans/2026-10-25-v2-screen.md`. Seed 11 first; an arm gets seeds 12 and 13 if its s11 dev score is
≥ score(base_s11) − margin. With d_s = score(arm, s) − score(base, s): an addition **passes** if d_s > 0 on 3/3 seeds and
is **confirmed** if the paired tile-bootstrap CI of A4 also excludes 0 on 3/3 (D013, D014); a simplification is
**removable** if mean d_s ≥ −margin and no seed is below −2·margin. Margin 0.25 score points (half the main seed range
49.16–49.71, dataset-specific), recomputed from base's own s11–s13 range before round 2. Wave 2 = base + passing
additions − removable parts, retested under the same rules. Eval at K 0, 1, 2, 4, 8 and stress K4, dev only; at most 6
jobs at once.

**Why**: v1's weak points are measured (A4 − A1 ≈ 0, BoundaryIoU 0.073 with the pinhole lattice, empty first guess on
rural tiles), and many candidate fixes exist (`docs/IMPROVEMENT_IDEAS.md`). One change at a time against a retrained
control shows which earn their place; simplification arms keep the final model no larger than it needs to be. The seed
rule follows D014 (s11 is the best main seed). D017 assumed the staff encoder forces a retrain; under D002 the switch
is optional, so screen results on the stand-in y0 are not discarded by default.

**Alternatives**: a factorial design (too many runs for the interactions it would resolve); all 3 seeds at once
(owner chose staging); single-seed screening without the 3-seed rule (rejected by D014).

**Best practice**: one-factor ablations against a re-run control with multiple seeds (Bouthillier et al., MLSys 2021,
as in D014).

**Revisit**: when base s11–s13 are evaluated (margin), and before wave 2.

**D018 amendment (2026-10-25, owner-approved before any screen-arm evaluation; base evals 8280473–5 only)**
— after the plan-critique wave (config repo `.superpowers/findings/2026-10-25/ec523-v2plan-*.md`):
- Arms: 38 = 36 arms with one change each + 2 combinations (`kitchen`, `big`: kind *combo*, reported, no verdict),
  plus 2 placebo arms (`placebo_draw`: one extra unused draw from the training generator per batch; `placebo_param`:
  one unused parameter, which shifts the init stream). Their d_s measures the real seed-paired null spread; arm
  definitions live in the plan (`docs/history/plans/2026-10-25-v2-screen.md`, Task 6).
- `nostate` is diagnostic only: the handout requires the state to carry the previous computation, so it is never
  removed in wave 2.
- Promotion to seeds 12/13: s11 score ≥ mean(base s11–s13 score) − 0.25 (not base s11, the best seed).
- Margin fixed at 0.25: training is bit-deterministic (base s11/s12 loss logs equal main's, max |diff| 0.0 over 183
  points; base dev scores 49.713/49.384/49.164 equal main's), so a recomputed base range adds nothing; the placebos
  give the real spread.
- "Passes" means "not excluded": at 3/3 signs a null arm passes with probability 1/8, about 4 of 32 additions. Wave 2
  admits every passing addition, then drops each part once (leave-one-out) and keeps it only if the drop costs score.
- Readout arms (`smooth`, `icnr`, `convex`, `twostage`): the verdict uses the hole-filled (fill16) score, because the
  staff score rewards the pinhole lattice by about 0.3 points (`pinholes.json`, main s11: A 0.4986 raw vs 0.4961
  fill16 at K4); what ships is decided on the staff score.
- The wave-2 dev gain is selection-biased (best of many arms) and is never quoted as the improvement; the winner and v1
  are compared once on holdout (D003).
- If no addition passes, v1 ships (the readout fix question stays with D017).
- Verdicts for y0 and readout arms hold for the stand-in encoder; if the team switches encoders (D002), they are
  re-screened.

**D018 amendment 2 (2026-10-28, owner-approved before any wave-2 evaluation; wave-2 array 8314640 at f121516)**
— wave 2 is leave-one-out from `kitchen` instead of "admit every passing addition":
- Why: kitchen (8 changes) is the strongest arm on seeds 11/12 and the only one with A4 − A1 clearly above 0, while
  some of its parts fail alone (edgeloss dropped at s11, progress negative at s11); a stack of single passers would
  miss that interaction. Alternatives: passers only (the original rule; loses kitchen's gain), both side by side
  (about 40 runs, more false passes). Plan: `docs/history/plans/2026-10-28-wave2-loo.md`.
- Arms (`scripts/screen.py` WAVE2): kitchen minus one part each (smooth, gate, mixffn, dw7, y0noise, progress, edge
  loss, orientation head), `k_strip` (dw7 → strip; both pass alone, they are one option), `k_placebo`. Seeds 11–13;
  reference = the screen's kitchen runs, same seed.
- Rules, d = score(arm, s) − score(kitchen, s), staff score: a part **earns its place** if d < 0 on 3/3 seeds;
  **removable** if mean d ≥ −0.25 and no seed below −0.5; otherwise **unclear** and kept. `k_strip` replaces dw7 if
  d > 0 on 3/3. k_placebo has no verdict (null spread). A null part shows "earns" 1 time in 8.
- Final recipe = kitchen − every removable part (+ strip if it passes). If it differs from kitchen it is trained on 3
  seeds and must pass the removable rule against kitchen; then winner vs v1 once on holdout (D003), port (KL-100).
- Exploratory, never a verdict (owner ruling 2026-10-28): `docs/SCREEN_RESULTS.md` shows each wave-1 arm's mean minus
  the pooled controls (base + both placebos, every seed, unpaired), because all 4 placebo d_s known on 2026-10-28 were
  negative (mean −0.35, n 4), which suggests a high base draw. Revisit trigger: the s13 placebos.

## D019 — Midway holdout for v1, encoder check, wave 3 scope, PR timing (2026-10-28)

Owner rulings of 2026-10-28 (interactive), each with the options shown to the owner:
- **Holdout opened once for v1** (the midway model, `refiner_v1_s11`): job 8324044 from pinned worktree
  `worktrees/holdout-d0d7f3a` (commit d0d7f3a), output `$TEAM/runs/refiner_v1_s11/eval_holdout/`. Why: the midway
  gets one number on data never used for tuning; the final compares the winner with this same v1 number, so
  holdout is opened once more, for the winner only (D003). Alternatives: dev only (slightly optimistic numbers);
  ask the team first (risks the Nov 2 date). Revisit: none; a second v1 holdout eval is not allowed.
- **Encoder (D002)**: decide on Nov 2 after measuring the staff first guess (H0) on dev (about 1 h). Alternatives:
  keep DINOv2 (no retrain; leaderboard footing unconfirmed); switch now (about 1 GPU-day, screen verdicts may not
  carry over). Revisit trigger: the staff encoder release.
- **Wave 3** after wave 2, on top of the wave-2 recipe: + gridflip, + axial / mixffn variants, simpler core (depth1 /
  noglobal), and arms from a research pass on gaining more per added step (findings
  `.superpowers/findings/2026-10-28/ec523-research-iterative-gain.md` in the config repo). Its arms and decision rules
  are fixed in a plan before any wave-3 eval (D009). Measured fact behind the request: kitchen's quality A rises from
  K1 to K8 on all 3 seeds while base peaks at K1–K2 (`report.json` ordinary.<K>.overall.quality of
  v2s_kitchen_s11..13 and v2s_base_s11..12).
- **PR #12** merges after wave 2, with the final tables, a last local gitleaks scan and a suite job. Alternatives:
  merge now (partial tables on main); keep open until the final (long-lived branch).

## D020 — Midway model = strip s13; no holdout at the midway (2026-10-28)

**Decision** (owner, interactive): the midway submission is screen arm `strip`, seed 13 (refiner v1 + strip local
mixer), ported into `cli/submission/` (ca3f301, b478a82). Holdout is not opened at the midway; this supersedes the
D019 holdout bullet (the v1 holdout job 8324044 was deleted before it started; no holdout output exists).

**Why**: the owner wants a model that works well and is robust but is not the best one, leaving room for the
December final. `strip` is `confirmed` on 3/3 seeds (D018) with the smallest seed spread among the confirmed arms;
seed 13 is its median seed. Alternatives shown: dw7 (also confirmed, lower mean), keep v1 (no visible progress), a
wave-2 model (near the best; larger port). Holdout alternatives: midway model only; both v1 and the midway model.

**Consequences**: variant names change meaning safely: `looped` = refiner v1 everywhere, `submission` = whatever
`build_refiner` builds; `run_eval.check_checkpoint` refuses a checkpoint that does not fit its variant. Verified:
staff-loader dev re-evaluation reproduces the screen score exactly (job 8324848); suite 559 passed, staff suite OK,
hand-in dry run OK (job 8324847). Revisit: none for the midway; the final port replaces the recipe (KL-100).

## D021 — Wave-3 verdicts against pooled controls; PR #12 before the midway; midway figures (2026-10-29)

Owner rulings of 2026-10-29 (interactive, options with pros and cons shown):
- **Wave-3 rules**: two placebo arms (`w3_placebo_draw`, `w3_placebo_param`) and verdicts against the pooled controls
  (R + both placebos, seeds 11–13, n 9, unpaired); rules in `docs/history/plans/2026-10-28-wave3.md` §3. Why:
  placebos fell below their reference in the screen (5 of 6 d_s) and in wave 2 (3 of 3), so seed-paired d > 0 is a
  moving bar (KL-104). Alternatives: D018 rules + a placebo column; "beat the one placebo on 3/3". Revisit: if the
  pooled-control sd differs from the screen's (0.233, n 9) by more than 2x.
- **PR #12** merges now (before the Nov 2 hand-in), after a full-suite job at 40a5807 (job 8338528) and a local
  gitleaks scan; it supersedes the D019 "after wave 2" timing because main must hold the verified midway model.
- **Wave 3** code and the 3 rotation caches start now; training runs start once the wave-2 recipe verdict (k_final vs
  kitchen) fixes R.
- **Midway figures** (facts only): K-curve v1 vs strip vs kitchen, screen overview, per-step diagnostics, and a model
  architecture figure.

**D021 amendment 1 (2026-10-30, owner ruling, before any seed-12/13 wave-3 run): futility cut of the r2 stage.**

- **Scope.** After seed 11, 30 of 32 arms cleared the promotion bar (mean(k_final s11–13) − 0.25 = 50.27; promote
  output 2026-10-30). Seeds 12/13 run for 21 arms:
  - the two placebos;
  - window4, gridd4, gridflip, znoise, smooth5, skeltok, d96, stress50, noglobal, axial, twostage;
  - rotcache, big, flipcache, dirfield, skelrecall, d256;
  - the identification pair ktrain, karch.
- **Not run: featmask, resid, global16, icnr, conn, depth6, y0strong, cldice07, subsetroad, convex.**
  - Each has an estimated pass probability ≤ 0.03. Together that is about 0.2 expected passes.
  - The probability is the predictive chance that the mean of seeds 12/13 reaches what the rule needs, with x =
    the s11 score.
  - Assumptions: pooled within-arm seed sd 0.190 (49 arms with 3 seeds); control mean estimated as 50.589 from 5
    control runs; flat prior.
  - The estimate is optimistic: it ignores the "every seed > C" condition and the seed-11 offset of +0.086, and
    readout arms were estimated on the staff score, not fill16.
  - These arms are reported as "seed 11 only: futility cut", with no verdict.
- **Why.** The owner asked for an efficiency audit before a 2-day GPU block. The cut saves about 33 GPU-h, and
  the GPUs go to the iterative-gain arms (spec `docs/history/specs/2026-10-29-iterative-gain-design.md`).
- **Alternatives:**
  - all 60 runs as registered (about 100 GPU-h);
  - tier A only (26 runs).
- **Best practice:** futility stopping in group-sequential designs, fixed before the next stage's data.
- **Revisit:** if the realised seed sd of the r2 arms is more than 1.5 × 0.190, re-check whether any cut arm
  could have passed.
- **Audit script:** session scratch `audit_r2.py`, to be copied to `scripts/` if it is ever re-run.

## D022 — Iterative-gain pre-registration: two bases, gate G1, probes first (2026-10-30)

Owner rulings of 2026-10-30 (interactive, options with pros and cons shown), after the plan-critique wave
(`architect-setup-overlapping-claude-copilot-useage/.superpowers/findings/2026-10-30/ec523-ig-plan-*.md`). Plan:
`docs/history/plans/2026-10-29-iterative-gain.md` revision 2. Fixed before any ig eval (D009).

- **Two bases, paired (OD1).** Arms run on B = `k_nogate` (`ig_*`) and N = `k_noedge` (`ign_*`). Evidence: mean
  dev `score` s11–13 N 50.769, k_final 50.520, B 50.395 (`v2s_*/eval_dev/report.json`); N beats B on 3/3 paired
  seeds. `score` uses K1, K2, K4 and stress K4, not K8.
- **Verdicts.** D021 rules unchanged, per base: controls = base s11–13 + its two placebos s11–13 (n 9, unpaired);
  NOT_EXCLUDED if every seed > C and m − C > 0.25; CONFIRMED if also m − C > 2·SE; REMOVABLE if m ≥ C − 0.25 and no
  seed < C − 0.5. An arm is judged only against its own base's pool. Passing against B is not beating the best
  recipe (N).
- **K-curve columns are report-only (OD4):** A0/A1/A2/A4/A8; share_k1 = (A1 − A0)/(A4 − A0), a diagnostic, not a
  quality signal; the K1 + K2 score contribution; per-term (IoU, clDice, BIoU) K8 − K4 signs, n positive of 3. No
  `monotone` column: B's K4 → K8 quality gains (+.0021, +.0008, +.0055) are inside seed noise.
- **Gate G1 (OD3)**, read after the P1/P3 probes, before the arm table is built. Inputs: the token-resolution
  ceiling A 0.8097 (n 1112 dev tiles, job 8356570, `$TEAM/probes/ceil_token_full.txt`) and P1 (train A4 vs dev A4,
  per base, per domain, after the dev positive control reproduces `report.json` within 0.002 A).
  - (a) train − dev > 0.03 on both bases: build the augall arm; roles only if the owner keeps it; denoise only
    after its register fixes (KL-107).
  - (b) gap ≤ 0.03 and train A4 far below 0.81: cut roles and denoise; augall only; report the fit limit to the
    owner (encoder question).
  - (c) gap 0.02–0.04 or the bases disagree: augall only; the owner decides the rest.
  - (d) P3 at lambda 1: A after the steps < A of the injected input on both bases: cut denoise.
- **Encoder (OD2):** the team sends the staff email; no encoder work under this plan.
- **Why.** Three review seats rate the roles/denoise priors low (similar signals failed: y0 noise, answer subset,
  fixed_point_w, late weights); the token ceiling (~81) shows the 1/16 grid is not what holds the score at ~51;
  probes cost about one GPU-day against 25–40 GPU-h of arms.
- **Alternatives:** one base only (B, owner's earlier pick; or N, best score); build all arms in parallel; drop
  roles/denoise now; keep the 40–60 % K1-share target (domain estimate: costs 0.2–0.5 points at equal K4).
- **Thresholds:** G1 gap 0.03 A is a declared single choice (domain-reviewer suggestion), dataset-specific; its
  grey zone defaults to "augall only". Margin 0.25 as D018; n 9 as D021.
- **Best practice:** Bouthillier et al. 2021 (as D014); pre-registered stopping gates as in D021 amendment 1.
- **Revisit:** if P1 lands in the grey zone; if the encoder switches; if the staff answer allows an RGB branch.

## D023 — Disk cleanup: one shared stress set, aug caches deleted, refiner screening stopped (2026-10-31)

Owner rulings of 2026-10-31 (interactive, options with pros and cons shown), after the course TA flagged our
575 GB (class total 2292 of 2300 GB; other student folders mean 29 GB, median 9 GB, `pquota -u ec523kb`).

- **One shared dev stress set.** `scripts/run_eval.py` writes the staff stress set (dev manifest, seed 1002)
  once to `$TEAM/stress/eval_<manifest-sha12>_seed1002/` and links each run's `stress_data/images` to it; each
  run keeps its own `manifest.json` (b80ba83). 242 per-run copies proven identical (manifest equal ignoring image
  paths, every image size equal) were deleted: 325.4 GiB (dry run `cleanup_candidates_2026-10-31.tsv`, apply
  log `$TEAM/cleanup_log_2026-10-31.tsv`). 52 smoke stress sets with another manifest and 4 dirs owned by
  rrquiroz were kept.
- **Re-encoded aug caches deleted** (`features/…/aug_{hflip,vflip,rot90,rot180,rot270}`, 79.3 GB, log
  `$TEAM/cleanup_log_2026-10-31_aug_caches.tsv`). Why: random d4 flips of the cached feature grid beat them
  (dev score mean s11–13: w3_gridd4 51.28, w3_rotcache 50.82, w3_flipcache 50.51, k_final 50.52) and stored
  augmentation is static (TA advice). The owner overrode the script's refusal while CPU analysis jobs ran (they
  do not read features). `train.fit` now names the deleted dir and the re-encode command
  (`qsub -v VARIANT=<v> scripts/qsub/build_cache.qsub`).
- **Also deleted:** `resume.pt` of 234 finished runs (6.4 GiB; a run with `metrics` is never resumed,
  `screen.train_action`) and weights/masks of smoke-test dirs (7.0 GiB; their JSON and logs kept).
- **Not done:** packing prediction folders (55 GiB, 12 of them the probability maps of v2s_base and the midway
  model `v2s_strip_s13` read by `paired_bootstrap.py`); about 10 analysis scripts cannot read packed runs.
- **Refiner architecture screening stops.** About 80 arms fall within 48.7–51.3 at seed SD 0.2–0.4; only gridd4
  cleared the placebos (findings `.superpowers/findings/2026-10-31/ec523-bestpractice-internal.md` F2). The new
  reference recipe is k_final + gridd4. GPU time goes to the first guess H0, region-based folds, the encoder A/B
  and the Train+Dev final model (spec to follow).
- **Alternatives:** keep everything (class disk full); pack predictions too; re-encode augmentation each epoch
  (a DINOv2-B pass per tile per epoch, slower than any run).
- **Best practice:** on-the-fly random augmentation, intermediates deleted (TA; Karpathy 2019 recipe).
- **Revisit:** if a cache-based arm is ever needed again (re-encode on the fly, or a 15 GB cache built and
  deleted within one job).

**Amendment 1 (2026-10-31, owner, interactive):** probability maps deleted, not packed. 18 `pred_k*/probabilities`
dirs in 6 eval folders (v2s_base_s11–13, v2s_strip_s13/eval_dev_submission, refiner_v1_s12/s13 eval_dev_e2stress):
83.96 GB, log `$TEAM/cleanup_log_2026-10-31_probmaps.tsv`. Why: no script reads them (`paired_bootstrap.py` reads
masks; KL-112 corrected) and evaluations re-run exactly at about 0.16 GPU-h. Kept: the 2 capb eval folders (files
owned by rrquiroz). `scripts/qsub/run_eval.qsub` now keeps no probabilities unless `KEEP` is set. Alternative: keep
until Nov 6 (owner chose delete now). Revisit: an analysis that needs probabilities re-runs that evaluation.

**Amendment 2 (2026-10-31, owner, interactive):** request only the cores a job uses. The team held 2378 of the
class's 2736 used SUs; over 30 days our jobs reserved about 4700 core-hours and used about 950 (qacct). GPU training,
eval, smoke and H0 qsubs go from 8 to 3 cores (DataLoader workers = NSLOTS - 1, `roadseg/train.loader_workers`; the
dataset's random draws are keyed by seed, epoch and tile, so the worker count does not change results); screen_boot and
disk_cleanup from 4 to 1; the waiting tasks of array 8376975 were qalter'ed to 1 core. Memory is not tight on SCC.
Best practice: workspace skill `running-sge-jobs` (1 core for non-parallel work). Unmeasured scripts: KL-113.
Revisit: a GPU job whose time per epoch rises against k_final s11.

## D024 — RGB input, step count in z, post-processing allowed (2026-11-02)

TA answer 2026-11-01 (`docs/STAFF_ANSWERS.md`: "image is also another sort of feature", "you may count your steps",
post-processing "quite important"); owner approved the rule change 2026-11-02 (CLAUDE.md c0b3542). The RGB image enters
as features through the adapter, never as per-step tokens; a step count may live in z (the runner still never passes
K); a fixed mask clean-up is allowed. Built: step counter T4 (f00ecf0), RGB readout T5 (b666538; RGB-guided product on
the full-resolution update, not a concatenation, so RGB alone adds no road), merge 5054c83. Alternatives: not use them.
Revisit: staff reverse an answer, or the prefix-consistency test fails with the RGB path.

## D025 — Wave-4 plan; reference arm w3_gridd4 (2026-11-02)

Owner: no fixed recipe-freeze date (the Nov 8 G3 was the team outline, not a staff deadline); test every allowed idea,
cheapest first, combine what is confirmed; a fixed model in about 2–3 weeks. Plan `docs/superpowers/plans/2026-11-02-wave4.md`.
Reference arm w3_gridd4 = k_final + random d4 flips of the feature grid (dev 51.356 / 51.378 / 51.104, mean 51.279,
`docs/SCREEN_RESULTS.md` §4). Full-length arms keep the D021 rule; their pooled controls are w3_gridd4 + two placebos on
it (w4_placebo_draw, w4_placebo_param), 3 seeds each. Alternative: freeze on Nov 8. Revisit: the combined recipe is not
confirmed on 3 seeds, or GPU hours run out.

## D026 — 10-epoch "not worse" short screen (2026-11-02)

Owner choice: a candidate runs 10 epochs (a third of full length), 3 seeds, against the 10-epoch controls w4s_ref +
w4s_placebo_draw + w4s_placebo_param; it passes on if its mean is at least the control mean − 0.25 and no seed is below
control − 0.50 (the removable bar of D018/D021). Survivors are re-judged at full length; combinations are built only
from survivors. Why: about 0.6 GPU-h per run, so many ideas fit. Alternatives: 15 epochs; full length only (3× GPU).
Known risk: ideas that pay off late can be dropped. Revisit: short-screen passes fail at full length more than half
the time.

## D027 — Input enrichment scope (2026-11-02)

Owner: real re-encoding in the training code, on the fly (TA advice; nothing stored, D023); every change — d4
flip/rotation, brightness, contrast, colour, noise, blur — on every training image with random strength
(`roadseg/enrich.py`, config `enrich`, merge fa6becf). It is its own experiment (T6), not added to the other tracks'
runs, and a candidate for the final model's training. Cost measured: 0.73 s/step vs 0.74 cached, peak 25.2 GiB with
5 cores (job 8396650). Alternatives: feature-space stand-in (FroFA); a fraction of images (rejected by the owner).
Revisit: w4s_enrich fails the short screen and the full-length arm.

## D028 — Region folds (2026-11-02)

Abutting tiles share a fold: abutment edge matcher over all 4191 tiles (6172 pairs, null control 0, cross-domain 0),
55 Train components assigned to 2 folds balanced by count and domain, 0 straddling Train pairs (branch feat/w4-folds,
53bde44, job 8397668); region fold heads job 8397715 (out-of-fold A 0.5142 / 0.5172). The id-block rule
(`int(stem)//64 % 2`, KL-005) stays the default until merged and a new baseline is run. Alternative: keep the old rule
and disclose it. Revisit: N1 (job 8397714) shows no leak effect, in which case the new baseline is skipped.

## D029 — Post-processing: ship raw masks (2026-11-02)

Component removal × closing on w3_gridd4 s11–13 dev (20 settings, job 8396573, decc9fc): best T16_r0 +0.0115 vs raw
(pooled-control sd 0.197); every closing −0.11 to −0.23. The 30 worst tiles are rural with A_K4 = 0 (thin roads
missed entirely), which clean-up cannot fix. Alternative: ship T16_r0. Revisit: the final model shows another error
profile (for example many specks).

## D030 — All labelled data; neighbourhood k-fold cross-validation; amends D003 (2026-11-02)

The professor (2026-11-02, `docs/STAFF_ANSWERS.md`): all labelled data may be used and split however we want. Owner
choice: the quick screen keeps using dev; the final 2–3 candidates are compared by 5-fold cross-validation over all
4191 tiles, with folds built from abutment neighbourhoods (no fold tests on a neighbour of its training tiles),
semi-random and balanced by domain (urban/rural) and optionally by appearance cluster; the final model trains on all
labelled data with the full input enrichment (plan T10). Amends D003: the holdout is no longer kept closed for the
final model; no untouched test set remains and the reported estimate is the cross-validation score. Alternatives:
Train+dev final with the holdout kept (holdout abuts dev: 914 pairs); re-split everything now (all references re-run).
Revisit: staff state a different evaluation protocol for the final.

KL-100 closure: `cli/submission/model.py` builds `RECIPE` (k_final) by default and the midway model via `MIDWAY`
(24f4994, merge 5054c83); the bit-exact check against the screen evaluation is job 8396638.

## D031 — RGB readout becomes the base recipe (2026-11-04)

w4_rgb (w3_gridd4 + RGB readout, `cli/submission/v2.py` RGBGuide) passed the 10-epoch screen (+0.384, job 8399231)
and was CONFIRMED at full length under D021: 51.729 / 51.569 / 51.471, +0.318 vs the gridd4 pool (C 51.272, n 9,
2 SE 0.170; job 8410073). The gain grows with K (K1 +0.0008, K2 +0.0017, K4 +0.0041 quality) and is larger on rural
(+0.0061) than urban (+0.0029). New pooled controls: w4_rgb s11-13 + w4_rgb_placebo_draw + w4_rgb_placebo_param,
n 9, C 51.572, sd 0.092 (jobs 8427449; kind `rgb_placebo` so they never pool with the gridd4 base). window4 and the
step counter, added to RGB, scored below RGB alone on seed 11 (−0.20, −0.12, both −0.17; job 8418023) and are dropped.
Cost: 2.23 GPU-h per run (vs 1.79), peak 30.05 GiB (KL-116). Alternatives: keep gridd4 as base and stack later
(rejected: the confirmed gain would sit outside every later control pool). Revisit: the CV (D033) ranks RGB below
another candidate.

## D032 — Enrichment: owner exception, then colour-only with grid flips (2026-11-04)

Full enrichment (pixel d4 + colour/brightness/contrast/noise/blur, re-encoded, no grid flips) failed D026 at 10
epochs (−0.326, job 8398450); the owner ran it at full length anyway (exception to D026) and a half-strength 10-epoch
arm: full length 50.798, −0.473 vs the gridd4 pool (job 8410083), half strength −0.605 (job 8410165). Per domain it
helped rural (+0.004 K4) and hurt urban (−0.010). Cause: the re-encoded pixel rotations (wave-3 w3_rotcache, also
re-encoded rotations, scored 50.823). Colour-only enrichment (`enrich.d4` False, grid flips kept; commit 318faca)
passed D026 (+0.306, every seed above C; job 8418024); on the RGB base w4_rgb_enrich_color 51.693 / 51.611 / 51.724,
+0.104 vs the RGB pool, every seed above, 2 SE 0.091, below the 0.25 margin: REMOVABLE (job 8427448); rural K4
0.4242 vs 0.4189, stress K4 0.5163 vs 0.5143. Owner: the final model's enrichment is colour-only on the pixels with
mirror/rotate on the feature grid, not pixel rotations; whether enrichment is in the final recipe is decided by the
CV (D033). Revisit: an encoder that is rotation-robust (pixel rotations no longer cost).

## D033 — Cross-validation design (2026-11-04)

Folds: `splits/cv5_v1.json` (roadseg/abutment.py `cv_folds`, seed 0): 5 folds of whole abutment components over all
4191 tiles, greedy on squared count and per-domain deviation; 0 of 6172 abutting pairs split; 829-874 tiles, urban
share 0.420-0.502 (fold 4 is the floor set by component sizes, KL-117). First guess: leave two folds out (owner) —
10 H0 heads trained without each fold pair {j, k} give y0 to training tiles of fold j in round k; 5 heads trained
without fold k give the scored fold's y0 and are the out-of-fold heads of the final all-data model (commit fd44298;
heads job 8473232). Runner: `screen.py cv-make-configs` / `cv-manifest`, `screen_run.qsub`, `scripts/cv_table.py`
(per-fold scores, paired differences; commit 11e5c1e). Candidates (owner, cost about 15-17 GPU-h each): w4_rgb and
w4_rgb_enrich_color first; RGB + enrichment + step counter only if enrichment wins. Alternatives: nested 2-fold heads
(weaker training y0), reusing the Train-only heads (they saw 3 of 5 folds: optimistic). Revisit: the paired fold
differences are inside their SE (then the simpler recipe wins).

## D034 — The holdout is used for recipe selection (2026-11-06)

Follows from D030: the CV folds contain holdout tiles (KL-122), so the CV that picks the final recipe also sees the
holdout; no independent score remains for the final model (KL-124). The reported estimate is the CV score of the
chosen recipe, labelled as a selection-time estimate (optimistic by the selection among 2-3 candidates).
Alternatives: exclude the holdout from the CV (fewer tiles, and the holdout abuts dev: 76 shared components, KL-118).
Revisit: staff require an untouched test number.

## D035 — W3 encoder A/B switch rule, pinned before the run (2026-11-06)

Spec `specs/2026-10-31-data-h0-encoder-design.md` §W3/§8b.4 leaves the exact switch-rule number to the builder,
pinned in DECISIONS before the run. Rule: train the H0 head (current `roadseg/encoders/dinov2.H0Head` recipe) 5
epochs per arm on the W3 shard (`splits/shard_w3_v1.json`), 3 seeds (11/12/13, paired: same shard, same data
order per seed across arms), scored K0 on the shard's dev part. E-ctl (today's DINOv2-B/14 @896, last layer) is
measured first; its own spread over its 3 seeds (max − min of the 3 seed scores) is the noise measure, not the
D021 pooled-control SD (that rule is for full-length refiner runs, not a 5-epoch head). An arm (E-ml, E-v3, or
E-v3L if run) switches only if, at 5 epochs: (1) its 3-seed mean K0 dev A beats E-ctl's 3-seed mean by more than
E-ctl's own spread, (2) staff Q1/Q3 allow shipping it (Q1 already yes for our own encoder; Q3, DINOv3 licence and
multi-layer features, not yet asked), and (3) its licence permits hand-in (DINOv3 web weights: Meta's own "other"
licence, to disclose in the report). A pass then means: build that one feature cache, delete the old one, retrain
H0 and the reference refiner on it — not a mid-wave swap. Why this shape: the spec's own W3 section already states
rules (1)-(3); this entry only fixes what "more than the seed spread" and "allow shipping" compute to, before any
non-control arm's score is seen, so the threshold cannot be adjusted after the fact. Alternatives considered: the
D021 pooled-control rule (rejected — no pooled controls exist for a 5-epoch H0 screen, and building 2 placebo arms
at 5 epochs just to pool them would cost more GPU-time than the comparison itself); a fixed absolute bar like
D026's "−0.25" (rejected — that bar was calibrated to full-length refiner noise, not 5-epoch H0 noise, which is
unmeasured until E-ctl's 3 seeds run). Revisit: E-ctl's spread turns out close to 0 (every seed near-identical),
in which case almost any positive arm would "pass" on noise alone and the rule should add an absolute floor.

**Update (2026-11-06, same day, after `origin/feat/wave3` 83e72ad/2857cbf merged into view):** this entry was
written while building the W3 harness, concurrently with the owner's decision (KL-125, wave4.md T8 row) that
this wave's shipped recipe stays on DINOv2 — adopting a new encoder now would mean a new feature cache, a new
screen and a new CV, which the timeline does not fit. T8 itself is not cancelled: the owner handed encoder
comparison and encoder improvements to Rocio as her own track, independent of the CV critical path. The switch
rule above still applies to that track's own decision of whether to ship a switch (it just cannot feed this
wave's CV-selected recipe); no arm has been scored under it yet. The harness (`scripts/build_w3_shard.py`,
`scripts/train_h0_shard.py`, `scripts/w3_arms.py`, `roadseg/encoders/common.py`) is committed and tested.

**Measured 2026-11-08 (jobs 8512042 ctl, 8512861 ml, 8512862 v3; shard `splits/shard_w3_v1.json`, 697 Train /
300 dev, 0 tiles dropped for adjacency; artifacts `$TEAM/runs/analysis_2026-11-07_rrquiroz_w3/`):**

| arm | s11 | s12 | s13 | mean | own spread | vs E-ctl | verdict |
|---|---|---|---|---|---|---|---|
| E-ctl (DINOv2-B/14 @896, last layer) | 0.4584 | 0.4502 | 0.4464 | 0.4517 | 0.0120 | - | control |
| E-ml (same weights, last 4 layers, 3072 ch) | 0.4699 | 0.4471 | 0.4504 | 0.4558 | 0.0228 | +0.0041 | fails |
| E-v3 (DINOv3-B/16 @1024) | 0.4439 | 0.4421 | 0.4453 | 0.4438 | 0.0032 | -0.0079 | fails |

E-ctl's spread is 0.0120, so the bar is 0.4637. **Neither arm switches; the encoder stays DINOv2-B/14 @896,
last layer.** The rule's "Revisit" clause does not fire: the spread is far from 0, so no absolute floor was
needed and the rule was applied exactly as pinned.

E-v3 is negative on 3 of 3 seeds (-0.0145 / -0.0081 / -0.0011) with the smallest spread of any arm (0.0032):
stably worse, not noisily worse. E-ml is positive on 2 of 3 (+0.0115 / -0.0031 / +0.0040); its s11 score is the
best single number in the experiment, so a one-seed screen would have passed it, and its spread is nearly double
the control's. Four concatenated layers mostly bought variance. This is the clearest in-project argument for the
3-seed rule.

Conditions (2) and (3) were therefore never reached: staff Q3 (DINOv3 licence, multi-layer features) is still
unasked, and it no longer gates anything for this wave. KL-125 moves from "not tested" to tested-and-negative.
As a side effect this closes KL-003/anomaly A6 for H0 at this setting: the H0 seed spread, never previously
measured, is 0.0120 at 5 epochs on the shard.

**E-v3L measured 2026-11-09 (job 8531344; arm added after the above, D009 prediction registered in `f0538f8`
before this job ran): the optional arm passes.**

| arm | s11 | s12 | s13 | mean | own spread | vs E-ctl | verdict |
|---|---|---|---|---|---|---|---|
| E-v3L (DINOv3-L/16 @1024, web weights) | 0.4800 | 0.4658 | 0.4580 | 0.4679 | 0.0221 | +0.0163 | **passes** |

Paired per seed against E-ctl: +0.0216 / +0.0156 / +0.0116 — positive on 3 of 3, the same consistency pattern
that made E-v3's failure convincing now runs the other way. Mean (0.4679) clears the 0.4637 bar even though
E-v3L's own spread (0.0221) is nearly double E-ctl's, same shape as E-ml's higher spread but with the sign
that matters going the right way here.

**The registered prediction was wrong, stated plainly:** predicted −0.005 (range −0.015 to +0.010, "does not
clear the bar"); measured +0.0163, outside the range and the wrong sign. I expected the same-family DINOv3
pattern (E-v3's loss) to repeat at the larger size; a bigger frozen feature space evidently gave the 5-epoch
head more to work with rather than more to misfit.

**Condition (1) of the switch rule is met for the first time.** Conditions (2)/(3) are no longer moot for
E-v3L specifically: staff Q3 (DINOv3 licence, multi-layer features) is live for this arm, and its licence
(Meta's own "other", same as E-v3) needs disclosure if ever shipped. This does **not** reopen the wave's own
recipe decision — the owner's choice to stay on DINOv2 this wave (KL-125, wave4.md T8 row) was made for
timeline/logistics reasons (a switch means a new cache, screen and CV) independent of any arm's score, and
stands regardless of this result. What changes is the honest status of the underlying question: the encoder
was not merely "tested and found wanting" — one tested arm clears the pinned bar, and the project is choosing
not to act on it this wave for reasons unrelated to its merit. KL-125 is updated accordingly, not re-closed.

## D036 — W2 better-H0 decision rule, pinned before the run (2026-11-09)

The encoder question (W3) is closed (D035); W2 ("a better H0", `IMPROVEMENT_IDEAS.md` theme E, still
"Planned") is encoder-independent and is Rocio's own track, same as W3. Spec options: clDice-mix loss
(already implemented, `loss="mix"` in `roadseg/train_h0.py:fit`, one-seed number 0.4798 on record but never
given a seed spread — KL-003/anomaly A6), a bigger head (new, `H0HeadBig`), d4 grid-flip augmentation (the
refiner's proven wave-3 lever, never wired into H0 training — `train_h0.fit`'s own comment says flipping the
cached token grid doesn't flip each patch's content, which is exactly the claim this experiment tests rather
than assumes), and the 2026-11-03 meeting's oversampling idea (KL-018: miss rate is 69.6% below 2,000 road
px down to 1.3% above 120k, and the meeting notes state this can only move the number by changing what H0
learns, not the refiner).

Rule, modeled on D035: the baseline ("full" H0, today's shipped recipe -- bce loss, `H0Head`, no
augmentation, uniform sampling) is measured first, 3 seeds (11/12/13), on the full cached Train set, scored
K0 on the full dev split (not a shard -- the encoder is fixed, so there is no reason to subsample). Its own
spread (max - min) is the noise floor, exactly as E-ctl's was for D035; this also finally measures a seed
spread for H0 at all (KL-003). A variant (mix, bighead, gridflip, oversample) is a candidate for the H0
recipe only if its 3-seed mean beats the baseline's 3-seed mean by more than the baseline's own spread.
Variants are tested one change at a time against the shared baseline, not combined up front (same
discipline as D018/D021): a win is combined with other wins only after each is confirmed alone.

Every variant head is experiment-only, written under `$TEAM/runs/analysis_2026-11-09_rrquiroz_w2_h0/`, never
to `active_encoder.h0_file(...)` or `active_encoder.BASELINE_FILE` -- those are read by the real refiner
training and by every teammate's running job; nothing here may overwrite them.

Alternatives considered: reusing the D021 pooled-control rule (rejected, same reason as D035 -- no pooled
controls exist for a full H0 run, and building placebo arms to pool costs more than the comparison); a fixed
absolute bar like D026's (rejected -- H0's own noise at full length is unmeasured until the baseline's 3
seeds run, same as D035's reasoning). Revisit: the baseline's spread turns out near 0 (then an absolute
floor is needed, as D035 already flagged for its own case).

Predictions (K0 dev A, each variant vs the baseline's 3-seed mean), written before any job:

| Variant | Predicted Δ vs baseline | Range | Verdict predicted | Rationale |
|---|---|---|---|---|
| mix (clDice-mix loss) | +0.010 | +0.000 to +0.020 | clears the bar | the one-seed number already on record (0.4798 vs 0.4646, +0.0152) came from a single seed with no spread; predicting a smaller but still positive gap allows for regression to the mean once 3 seeds are measured |
| bighead (3 conv, 256 ch) | +0.000 | −0.010 to +0.010 | does not clear the bar | theme E's own prior note (web F1.4/B3) says simple heads generalise better on small data and capacity is not the lever; this is exactly that claim tested on H0 instead of the refiner |
| gridflip (d4, feature grid) | −0.005 | −0.020 to +0.010 | does not clear the bar | the refiner's win from the same transform (w3_gridd4) refines an already-roughly-correct y0, while H0 has to produce correct patch-level content from the raw token; the comment in the code is a real concern, not a stale one, so I expect it to cost more than it helps here even though I can't rule out a surprise (E-v3L just was one) |
| oversample (KL-018 band weights) | +0.005 | −0.005 to +0.020 | clears the bar | it directly targets the documented floor (low-road tiles miss far more often) and the meeting notes already argue this is the one lever that can move KL-018 by changing what H0 learns, not a guess |

**Measured 2026-11-09 (jobs 8537404 base, 8538518 mix, 8538519 bighead, 8538520 gridflip, 8538521
oversample; artifacts `$TEAM/runs/analysis_2026-11-09_rrquiroz_w2_h0/`): one variant passes.**

| variant | s11 | s12 | s13 | mean | own spread | vs base | verdict |
|---|---|---|---|---|---|---|---|
| base (today's recipe) | 0.4633 | 0.4739 | 0.4627 | 0.4666 | 0.0112 | - | control |
| mix (clDice-mix loss) | 0.4798 | 0.4798 | 0.4803 | 0.4800 | 0.0005 | +0.0133 | **passes** |
| bighead (3 conv, 256 ch) | 0.4671 | 0.4710 | 0.4675 | 0.4685 | 0.0039 | +0.0019 | fails |
| gridflip (d4, feature grid) | 0.4682 | 0.4762 | 0.4666 | 0.4703 | 0.0096 | +0.0037 | fails |
| oversample (KL-018 band weights) | 0.4627 | 0.4692 | 0.4658 | 0.4659 | 0.0065 | -0.0007 | fails |

Base's spread is 0.0112, so the bar is 0.4778. **mix is the only variant that clears it**, and clears it on
every seed paired against base (+0.0165 / +0.0059 / +0.0176, 3/3 positive) with by far the tightest spread
of any arm here (0.0005) -- the one-seed number already on record (0.4798) was not a fluke; three seeds land
within 0.0005 of each other. This also finally gives clDice-mix, and the baseline, a seed spread at all
(KL-003/anomaly A6).

**Predictions, both halves, stated plainly:**
- mix: predicted +0.010 (range 0.000 to +0.020, "clears the bar"). Measured +0.0133, inside the range,
 verdict correct.
- bighead: predicted +0.000 (range −0.010 to +0.010, "does not clear the bar"). Measured +0.0019, inside
 the range, verdict correct -- theme E's "simple heads generalise better, capacity is not the lever" held
 for H0 too.
- gridflip: predicted −0.005 (range −0.020 to +0.010, "does not clear the bar"). Measured +0.0037: inside
 the range but the wrong sign from what I expected, and positive on 3/3 paired seeds -- a small, consistent,
 real gain that still does not clear base's own noise. Verdict correct; my worry about patch-level content
 not surviving a flip was not borne out as a net negative, just not enough to win against base's spread.
- oversample: predicted +0.005 (range −0.005 to +0.020, "clears the bar"). Measured −0.0007, inside the
 range but the verdict is **wrong** -- essentially flat, not a win. KL-018's documented floor (low-road
 tiles miss far more often) did not translate into a better head once overrepresented, at least at this
 band-weighting and this training length; the meeting notes' argument that oversampling is "the one lever
 that can move it" is not supported by this measurement.

**Next step per spec:** W2 says "then one reference refiner on it, 3 seeds" for the surviving variant --
clDice-mix H0 as the training first guess for a full refiner run. Not done here; this entry only measures
the H0 head itself.

## D037 — W-loop decision rule, pinned before any run (2026-11-09)

The project's central question (handout/project_a.tex) is whether extra loop steps repair mistakes. Right
now they measurably don't: A4 − A1 (quality at K=4 minus K=1, same training run) is ≈0 or slightly negative
on all 3 main seeds, with bootstrap 95% CIs including 0 on every seed (`docs/RESULTS_TABLES.md` §5b;
`docs/REPORT_FACTS.md` forbids quoting A4−A1 as a real looping gain for exactly this reason). A separate
diagnostic (P3) shows a *perfect* y0 fed into the loop decays to ~0.70 quality by K4: the loop is net
overwriting a good answer, not just failing to add value.

This is Rocio's own track (same standing as W3/encoder and W2/better-H0, owner 2026-11-06), independent of
the CV critical path (T10). Three candidates, cheapest and most diagnostic first, each a genuinely different
mechanism from anything already tested or dropped (D023's iterative-gain tasks, the existing `gate` state
option, the global clDice-weight sweeps cldice03/w3_cldice07/nocldice, the dropped `randk` screen arm):

1. **delta_gate** (`roadseg/v2.py` `V2Options.delta_gate`): a per-pixel sigmoid gate multiplies the bounded
   logit update itself (not the state, unlike the existing `gate` option), so keeping the previous answer is
   the default and changing it must be learned. Targets the P3 decay directly.
2. **random_k** kmax 8 (`roadseg/train.py` `pick_weights`, mechanism already existed): equal-weighted random
   K in {1..8} per batch, so steps 1-8 must all stay individually correct rather than being tuned for one
   fixed training depth. Note: this is a near-duplicate of the dropped `randk` arm (kmax 6), which failed
   hard and alone at s11 (-0.555, `docs/SCREEN_RESULTS.md`) on the pre-RGB, pre-gridd4 base, never run past
   one seed. Rerun here on today's base (w4_rgb, D031), 3 seeds, framed against that prior result.
3. **cldice_from_step = 2** (`roadseg/train.py`, new config key): clDice (loss_weights[2]) is zeroed for
   steps 0-1 of the 4-step unroll, so only steps 2-3 are scored on connectivity. Distinct from the
   already-tested global clDice-weight sweeps, which changed the weight at every step including the first.

Rule, modeled on D035/D036 and D026 (the wave-4 10-epoch short-screen protocol): each candidate runs 10
epochs, 3 seeds (11/12/13), on today's base (w4_rgb) with one change, against new RGB-base short controls
w5s_ref + w5s_placebo_draw + w5s_placebo_param (none existed before this entry: wave 4's w4s_* short
controls predate the RGB base). A candidate passes the short screen if its 3-seed mean is at least the
3-seed control mean − 0.25 and no seed is below control − 0.50 (the D018/D021/D026 removable bar). A pass
is re-judged at full length (30 epochs, D021 pooled-control rule) before being called confirmed; only a
full-length confirmation would be proposed for the final recipe (T10 CV), not a short-screen pass alone.

Why this shape, not a bespoke one: D026's protocol is already the project's standard answer to "is this
candidate worth running at full length," and reusing it (rather than inventing a fourth variant) keeps this
track's verdicts comparable to every other wave-4/5 arm.

**GPU memory, measured (job 8541124, `w5_option_smoke.qsub`):** `w5s_deltagate` and `w5s_cldice2` both peak
at ~30 GiB, the RGB base's own known footprint (KL-116). `w5s_randk8` at `grad_accum: 1` (the worst-case
forced K=8 unroll, `screen.py probe_config`) peaked at **39.3 GiB**, over the 32 GiB training target --
applied the fallback this entry documented in advance: `grad_accum: 2` (same gradient, lower peak memory).

Alternatives considered: building full-length pooled controls directly (rejected — same reasoning as
D035/D036, this is an exploratory track and D026's cheap-first discipline exists precisely to avoid
spending ~1.8 GPU-h per seed on candidates that are not worse); combining all three changes up front
(rejected — same D018/D021 discipline of testing one change at a time before any combination).

Predictions (3-seed mean of the aggregate `score` field at K4, dev -- the ~0-100 scale `cli/score.py:combine`
reports, `score = 100 x (0.2.A1 + 0.2.A2 + 0.4.A4 + 0.2.A_stress4)`, the SAME scale as D021's C = 51.272 and
the same scale the "- 0.25" / "- 0.50" margins below are calibrated to -- NOT the 0-1 per-K `quality` field
that P3 and the gt_injection diagnostic use. The two are easy to conflate since both get called "A" in prose;
stated explicitly here because a 0.25 shift means something very different on each scale), each candidate vs
the w5s_ref/placebo pooled short-control mean, written before any w5s_* job runs:

**Pooled 10-epoch short-control stats (computed from the 9 existing runs, `v2s_w5s_{ref,placebo_draw,
placebo_param}_s1{1,2,3}/eval_dev/report.json`, trained and evaluated before this amendment):**
C_10ep = 50.6399, sd = 0.161, n = 9 (scores 50.744/50.938/50.363, 50.518/50.648/50.545, 50.715/50.617/50.670).

| Candidate | Predicted Δ vs short controls | Range | Verdict predicted | Rationale |
|---|---|---|---|---|
| w5s_deltagate | +0.10 | −0.05 to +0.30 | clears the removable bar | zero-init weight / bias +5 keeps the untrained model within ~1% of today's update (`test_delta_gate_near_identity_at_init`), so this mostly changes what gradient reaches `delta_gate` vs `_decode`/smooth/rgb_update, not a capacity jump; expect a small, uncertain effect at only 10 epochs, more likely positive than not since it directly targets the one named failure mode (P3 decay) but with no precedent on this codebase at all |
| w5s_randk8 | −0.30 | −1.0 to +0.10 | does not clear the removable bar | the closest prior evidence (`randk`, kmax 6) failed hard and alone (−0.555) on a weaker base; nothing about moving to kmax 8 on a stronger base changes the mechanism that plausibly hurt it (every step must now generalize to being "the last step" at unpredictable depths, diluting the gradient signal any one step gets); I expect it to fail again, possibly less badly on today's stronger base, hence the asymmetric range rather than predicting an equally bad score |
| w5s_cldice2 | +0.05 | −0.10 to +0.20 | does not clear the removable bar | it only reweights which steps get an already-tested loss term, on 10 epochs (a third of training) where steps 2-3 of 4 see noticeably less effective training signal from the start; I expect too little signal at this length to show a clean win, but I can't rule out a surprise (E-v3L already was one in this project) |

Why predict at all for a screen this short: D009 gates evaluation on a written prediction, not on
confidence that it is right.

**A second, separate prediction for delta_gate specifically, on P3 (the gt_injection decay, 0-1 `quality`
scale) -- the aggregate-score prediction above cannot tell you whether delta_gate's actual mechanism (keep
the previous answer by default, change must be learned) worked, since the aggregate score mixes P3-type
tiles with everything else and 10 epochs is short enough that a real mechanism fix could still be lost in
the noise of the former. Phrased as a difference so it does not depend on a baseline number that does not
exist yet (no P3/gt_injection run has ever used the w4_rgb base or the 10-epoch short-control checkpoints --
the existing 0.70/0.635 numbers are from an older pre-RGB base, `gt_injection_v2s_{k_nogate,k_noedge}_s11.json`):**

w5s_deltagate's K4 quality under `gt_injection --inject-at 1 --lambdas 1.0` (ground truth injected at step 1,
scored at K4) minus the matching 10-epoch short-control checkpoints' own K4 value under the same injection:
predicted **+0.08**, range **−0.05 to +0.25**, verdict "a detectable effect on the targeted mechanism, even
if the aggregate score above does not clear the removable bar." Rationale: delta_gate's default is to keep
the previous answer, so a perfect y0 should be *actively protected* rather than merely not actively
corrupted -- if the gate learns anything at all in 10 epochs, P3-type tiles are the ones it has the most
direct, unambiguous signal to learn from (the injected y is already correct, so "keep it" is always the
right move at every subsequent step), which is a much easier credit-assignment problem than the general
K4 score. Wide range because there is no precedent for this exact probe on this mechanism.

A4−A1 computed on Train (not just dev) and the per-step `correct_to_wrong`/`wrong_to_correct` transition
counts are read as **diagnostic context, not predictions**: they explain why the loop is flat today, so
the P3 and aggregate-score results above can be read correctly, but neither is itself a pass/fail test.
Measured on: the existing `w4_rgb_s11` checkpoint (context only -- it is a 30-epoch run, not comparable
epoch-for-epoch to a 10-epoch candidate) and on the w5s_ref/placebo 10-epoch control checkpoints (the
actual matching comparison for w5s_deltagate, once trained). The feedback-ablation diagnostic (feed y0
every step) is **not** run fresh here: control 2c (`refiner_v1_nofb_s11`) already exists as a properly
*trained* no-feedback run (an eval-only `--ablation no-mask-feedback` flag on an existing checkpoint is
explicitly confounded per DECISIONS.md's own 2c entry -- a model trained with feedback, evaluated off its
training path); 2c's existing, older-base result is cited as directional context, and a clean retrain on
the current base is deferred unless w5s_deltagate's result is ambiguous enough to need it.

**Diagnostics measured 2026-11-11/12 (job 8586115, after fixing KL-136; artifacts
`$TEAM/runs/analysis_2026-11-11_rrquiroz_w5_diagnostics/`): a real correction, and a real nuance.**

A4-A1 confirms the correction a teammate raised: on `w4_rgb_s11` (30 epochs, today's actual base), A4-A1
is clearly positive on both dev (+0.0157/+0.0118/+0.0101 raw, seeds 11/12/13, `eval_dev/report.json`) and
Train (+0.0175, `trainfit`) -- a different scale entirely from the pre-RGB "main" arm this track's own
motivating paragraph cites (≈0, CIs including 0, `RESULTS_TABLES.md` §5b). **The loop does measurably
repair mistakes on the current base; it did not on the old one.** That motivating paragraph is accurate
for "main," not for `w4_rgb`, and is left as written above only as the historical reason this track exists,
not as a live claim about today's base.

But the SAME correction does not show up yet at the 10-epoch screening length: the 9 `w5s_*` 10-epoch
controls' own A4-A1 on Train is 0.0002/0.0014/-0.0028/0.0009/0.0014/-0.0013/0.0018/0.0014/-0.0012 --
pooled mean 0.0002, indistinguishable from the old pre-RGB pattern. **The RGB-driven loop improvement
has not emerged yet at 10 epochs; it is there by 30.** This is good news for the short-screen methodology,
not bad: D037's premise (the loop doesn't yet repair mistakes, at this training length) still holds for
the thing actually being screened, so a 10-epoch candidate that accelerates this emergence is still a
real, detectable effect to look for -- it is not chasing a problem RGB has already solved.

P3 (gt_injection, ground truth at step 1, scored at K4) complicates a simple "RGB fixed it" story: `w4_rgb_s11`
scores **0.6618** -- lower than the historical pre-RGB number (~0.70, `REPORT_FACTS.md` §8e) -- while the
10-epoch controls score higher still, 0.6975-0.7382 (pooled mean **0.7193**, sd 0.0136, n=9). The likely
reading: a less-trained model is closer to identity and so preserves an already-correct answer better by
default, which is a training-length artifact, not evidence that less training is "better at the loop."
RGB readout, fully trained, does not fix (and may very slightly worsen) the specific failure P3 probes --
overwriting an already-perfect answer -- even though it clearly helps the loop's performance on its own,
realistic, imperfect first guess (A4-A1 above). These are different failure modes and need not move together.

**This pins the P3 comparison baseline for w5s_deltagate**, per D037's prediction phrasing (a difference
against "the matching 10-epoch control checkpoints' own K4 value, under the same injection"): the 10-epoch
pooled P3 mean is **0.7193** (sd 0.0136, n=9). w5s_deltagate's own P3 is judged against this number, not
against `w4_rgb_s11`'s 0.6618 (context only, wrong epoch count) or the historical ~0.70 (wrong base entirely).

Per-step transition counts (`transitions`, all 10 checkpoints): every checkpoint, `w4_rgb` and all 9
10-epoch controls alike, has `correct_to_wrong > wrong_to_correct` on the 4->8 step (net regression from
K4 to K8), consistent with the project's existing K8-below-K4 pattern elsewhere; 0->1, 1->2 and 2->4 are
net improving for every checkpoint. Read as background texture, not a new finding on its own.

**Short-screen results, measured (all 18 `v2s_w5s_*` runs, `eval_dev/report.json`'s aggregate `score`
field -- the 0-100 scale the predictions above are calibrated to, not the 0-1 `quality` field):**

| arm | s11 | s12 | s13 | mean | own spread | vs pooled control | passes the removable bar (-0.25/-0.50)? |
|---|---:|---:|---:|---:|---:|---:|---|
| w5s_ref (control) | 50.744 | 50.938 | 50.363 | 50.682 | 0.575 | - | control |
| w5s_placebo_draw (control) | 50.518 | 50.648 | 50.545 | 50.571 | 0.130 | - | control |
| w5s_placebo_param (control) | 50.715 | 50.617 | 50.670 | 50.667 | 0.098 | - | control |
| w5s_deltagate | 50.287 | 50.265 | 50.501 | 50.351 | 0.237 | -0.289 | **fails** (below control - 0.25) |
| w5s_randk8 | 50.748 | 50.758 | 50.773 | 50.760 | 0.025 | +0.120 | passes |
| w5s_cldice2 | 50.495 | 50.684 | 50.742 | 50.640 | 0.247 | 0.000 | passes (not worse) |

Pooled 9-seed control: mean **50.640**, sample sd **0.161** (matches the pre-registered `C_10ep` exactly --
the same 9 runs, unchanged). w5s_deltagate's -0.289 vs control is inside the "-0.25 to -0.50" removable-bar
band, so it is marked a soft fail (worse than ref, not catastrophically so) rather than a hard kill;
w5s_randk8 and w5s_cldice2 both clear the bar comfortably.

**Against the registered predictions:** deltagate predicted +0.10 [-0.05, +0.30] clears the bar; measured
-0.289, **outside the range and the wrong sign** -- the targeted mechanism (protect a correct answer by
default) did not produce even a small positive aggregate effect at 10 epochs, worse than the "more likely
positive than not" prior. randk8 predicted -0.30 [-1.0, +0.10] fails; measured **+0.120, inside the range
but the wrong side of zero** -- kmax 8 did not repeat the old `randk` kmax-6 failure (-0.555) on today's
stronger RGB base, the opposite of what was expected; worth noting the prediction's own reasoning
("diluting the gradient signal") evidently does not transfer from the old base to this one. cldice2
predicted +0.05 [-0.10, +0.20] fails; measured **0.000 vs control, inside the predicted range** -- matches
the "too little signal at 10 epochs for a clean win" reasoning most closely of the three.

**Loop gain G = A4-A1 (the project's own D039 "does this help the loop itself" measure, separate from the
removable-bar screen above), per seed, 0-1 `quality` scale:**

| arm | s11 | s12 | s13 | mean |
|---|---:|---:|---:|---:|
| pooled control (9 values, 3 arms x 3 seeds) | - | - | - | **0.0146** |
| w5s_deltagate | 0.0125 | 0.0078 | 0.0116 | 0.0106 |
| w5s_randk8 | 0.0141 | 0.0170 | 0.0131 | 0.0147 |
| w5s_cldice2 | 0.0159 | 0.0181 | 0.0187 | **0.0176** |

Pooled control G has its own sd 0.0031 across the 9 values (SE 0.0010, 2SE ~= 0.0020). Only **cldice2**
clears both D039 bars at once: +0.0030 vs the pooled control mean (above 2SE) **and** sign-consistent
3/3 seeds (every cldice2 seed's own G exceeds the pooled control mean, not just the 3-seed average) --
matching this track's prior informal note (`docs/TEAM_TODO.md`, Philipp's computation) almost exactly.
deltagate's G is *below* the control mean on all 3 seeds (-0.0040) -- consistent with its aggregate-score
failure, not a case where the aggregate score and the loop-gain-specific measure disagree. randk8's G
(+0.0001 vs control) is indistinguishable from the pooled control's own spread -- "not worse," same verdict
as its aggregate score, no real loop-gain effect either way.

**Verdict: only w5s_cldice2 is a genuine candidate for a full-length (30-epoch, D021 pooled-control)
confirmation run** -- it is the one arm clearing the removable bar on the aggregate score, matching its
own (admittedly modest) prediction, *and* clearing the loop-gain bar D039 added after this entry was first
written. w5s_randk8 clears the removable bar too but shows no loop-gain effect (a wash on the mechanism
this track actually cares about) and contradicts its own prediction's reasoning outright -- not proposed
for a full-length run on the strength of this result alone. w5s_deltagate fails both bars and its own
prediction; the delta_gate mechanism does not show up at 10 epochs either in the aggregate score or in the
loop gain it was specifically designed to target.

**Still open, not measured here:** the second, mechanism-specific prediction registered above (w5s_deltagate's
K4 quality under `gt_injection --inject-at 1 --lambdas 1.0`, vs the pinned 10-epoch pooled P3 baseline
0.7193) -- no `gt_injection` eval was ever run against the `v2s_w5s_deltagate_s1{1,2,3}` checkpoints. Given
deltagate already fails both the aggregate-score and loop-gain bars above, and is not being proposed for a
full-length run, this probe is no longer decision-relevant and is left unmeasured rather than spending GPU
time confirming a mechanism that will not be carried forward.

## D038 — one reference refiner on clDice-mix H0, pinned before the run (2026-11-09)

D036 found clDice-mix is the only W2 H0 variant that clears its bar (+0.0133 K0 dev A, tight spread).
Per the spec's own W2 text, the next step is "one reference refiner on it, 3 seeds": retrain the
reference arm (`w3_gridd4` = k_final + random d4 grid flips, the wave-4 gridd4-base arm) with its
training first guess (`oof_y0`) coming from two new clDice-mix fold heads instead of today's bce
`fold0`/`fold1`, to see whether the better K0 first guess survives into a better K4 score or decays
(P3: a perfect y0 fed into the loop decays to ~0.70 by K4 -- the loop is a net overwriter, not just
inert).

**This changes only the frozen input the refiner trains against** -- the refiner's own recipe, loss,
architecture and augmentation are bit-for-bit `w3_gridd4`, unchanged. D021's "an arm is judged only
against its own base's pool" rule exists to null recipe-level noise a *recipe* change introduces
(RGB readout, enrichment each got their own fresh placebo pair); nothing about the trained recipe
differs here, so (the owner's call) this is compared directly against the **existing, standing
gridd4-base pooled controls** already used for every other gridd4-based arm (w4_window4 included):
C = 51.272, sd = 0.116, n = 9 (`w3_gridd4` s11-13 + `w4_placebo_draw` + `w4_placebo_param`,
`docs/superpowers/plans/2026-11-02-wave4.md` Results) -- not a freshly-built pool.

Rule, the standing D021 rule applied to this pool exactly as it is applied to every other gridd4-based
arm: CONFIRMED if every seed beats C, mean − C > 0.25, and mean − C > 2·SE where
SE = sqrt(sd_C²/9 + sd_arm²/3); REMOVABLE if mean ≥ C − 0.25 and no seed < C − 0.50; otherwise worse.

Mechanics: two new fold heads (`scripts/train_h0_mixfold.py`), same id64 two-fold split and seeds
(2, 3) as today's production `fold0`/`fold1`, same `loss="mix"` recipe D036 already confirmed, saved
under a new tag `mix_fold{k}` (`ae.h0_file("mix_fold0")`/`ae.h0_file("mix_fold1")`) -- new files,
never overwriting the production `fold0`/`fold1`/`mix` tags every other running job's `oof_y0` or H0'
depends on. The training config (`scripts/make_w3_gridd4_mixh0_config.py` -> `configs/w3_gridd4_mixh0.json`)
is `scripts.screen.make_config("w3_gridd4")` with only `fold_heads`/`name` overridden -- never an edit
to `configs/refiner_v1.json` or `scripts/screen.py`'s arm registry. Eval is the standard
`scripts/run_eval.py` path against the unchanged `active_encoder.BASELINE_FILE` (only training's y0
source differs, not eval's K0 baseline).

Alternatives considered: building 2 fresh placebo arms for a from-scratch pooled control (rejected,
owner's call -- no recipe-level noise source exists here to null out, and the existing gridd4-base
pool is the literal standard every other gridd4-based arm is judged against); editing
`configs/refiner_v1.json` directly or adding this as a new `scripts/screen.py` arm-registry entry
(rejected -- both are shared files the whole team's running jobs read; a standalone generated config
avoids any risk of a bad edit to either). Revisit: if a later reviewer argues this is itself a recipe
change (not just a y0 change) and should get its own pool, same rule D021 already states.

**Prediction, written before any training job:** K4 dev quality vs the pool mean C = 51.272:
+0.05, range −0.20 to +0.30, verdict "removable, not confirmed" (every seed likely above C but inside
the 0.25 margin). Rationale: D036's K0 gain (+0.0133 on a 0-1 quality scale, roughly the same units as
the staff score's K0 component) is real and tight, but P3 already shows the loop overwrites a good y0
substantially by K4 (perfect y0 -> ~0.70 quality, well below a perfect 1.0), so most of a K0-only gain
is expected to wash out over 4 unrolled steps; I don't expect a clean miss either; a confirmed win here
would be a genuine surprise on the scale of E-v3L.

**Measured 2026-11-10 (job 8543447; mix fold heads oof_A 0.5738/0.5846; artifacts
`$TEAM/runs/v2s_w3_gridd4_mixh0_s1{1,2,3}/`): worse, not removable.**

| seed | K0 | K1 | K2 | K4 | K8 | stress K4 | score |
|---|---|---|---|---|---|---|---|
| s11 | 0.4646 | 0.5032 | 0.5112 | 0.5120 | 0.5084 | 0.5039 | 50.847 |
| s12 | 0.4646 | 0.5031 | 0.5107 | 0.5133 | 0.5065 | 0.5055 | 50.921 |
| s13 | 0.4646 | 0.5031 | 0.5103 | 0.5111 | 0.5090 | 0.5034 | 50.784 |

Mean 50.851, every seed below C (51.272): mean − C = −0.4212, about 3.8× the 2·SE margin (0.1107) in the
negative direction -- confidently worse, not a noise-level miss. By the standing rule this is neither
CONFIRMED nor REMOVABLE (mean is below C − 0.25 = 51.022): **worse.** Paired directly against the
original w3_gridd4 seeds (51.356/51.378/51.104) the drop is −0.51/−0.46/−0.32 -- consistent across all
three, not one bad seed.

**The registered prediction was wrong, stated plainly:** predicted +0.05 (range −0.20 to +0.30,
"removable, not confirmed"); measured −0.4212, outside the range on the worse side, and the verdict is
"worse" not "removable." P3 (the loop overwrites a good y0) predicts washout toward neutral, not a net
loss below the standing baseline -- this result needed a different explanation.

**Most likely mechanism, stated as a hypothesis, not yet confirmed:** eval's K0 is always scored against
the unchanged `active_encoder.BASELINE_FILE` (quality 0.4646, identical across all three seeds above,
by construction -- it is the same frozen head for every run), but the mix fold heads that generated the
*training* y0 score oof_A 0.5738/0.5846 -- a training first guess roughly 0.12-0.14 quality points
better than what the refiner is ever actually given at test time. This is a train/eval y0 **mismatch**,
not merely "a good y0 decays" (P3): the refiner may have learned a correction behavior calibrated to a
stronger, more-confident starting point than eval ever supplies, which could plausibly make it handle
the weaker real y0 worse than a refiner trained on a y0 of matching quality would. This does not by
itself separate "clDice-mix H0 is bad for the refiner" from "this particular wiring creates a mismatch
nobody controlled for" -- confirming it needs a controlled follow-up, logged as KL-132.


## D039 — Loop arms are judged on the total score AND on the per-seed loop gain A4 − A1 (2026-11-11)

(D036-D038 are taken on Rocio's branch `feat/refiner-rrquiroz`, not yet merged; this entry uses D039 so the
numbers do not collide.)

**Decision (owner, 2026-11-11)**: an arm whose stated purpose is to change how the loop behaves over steps (a
"loop arm"; say so in its arm comment before it runs) passes only if both hold, against its own base's pooled
controls (reference + 2 placebo arms, 3 seeds each, as D021):
1. **Total score not worse**: 3-seed mean >= C - 0.25 and no seed < C - 0.50 (the D021/D026 removable bar).
2. **Loop gain better**: per run, G = A(K=4) - A(K=1) on clean dev (staff quality, same run). With the
   controls' G values (mean G_C, sd s_C, n_C runs) and the arm's 3 values (sd s_a): every seed's G > G_C,
   and mean(G) - G_C > 2 SE, SE = sqrt(s_C^2 / n_C + s_a^2 / 3).
A 10-epoch short screen (D026) that passes both sends the arm to full length (30 epochs); "confirmed" is only
ever said at full length. Every loop-arm result also reports A(K=8) - A(K=4) and, when the masks exist, G
after hole filling (KL-094), so pinholes cannot fake a loop gain.

**Why**: on the current recipe everything the loop adds after step 1 is worth about 0.66 score points
(100 x (0.2 (A2 - A1) + 0.4 (A4 - A1)) on dev, 3-seed means of `v2s_w4_rgb_enrich_color_s1{1,2,3}`), and the
D021 confirmation margin is 0.25 points. A loop arm would have to improve that whole contribution by 30-40%
before the total-score rule could see it, so real but moderate loop improvements were invisible by
construction (handbook review 2026-11-10, `.superpowers/findings/2026-11-10/ec523-handbook-review.md`).
G is measured on the same runs at no extra cost and is far less noisy relative to its effect: on the D037
10-epoch RGB-base short controls (`v2s_w5s_{ref,placebo_draw,placebo_param}_s1{1,2,3}`, n 9) G_C = +0.0146,
sd 0.0031.

**Illustration on existing data (computed 2026-11-11 from the D037 runs' eval_dev/report.json; not a verdict
on Rocio's track, which applies its own D037 rule)**: w5s_cldice2 G mean +0.0176 (+0.0160 / +0.0181 /
+0.0187), +0.0030 vs G_C, 2 SE 0.0026, every seed above, total score +0.000 vs C 50.640 -> passes both;
w5s_deltagate G +0.0106 (-0.0040; total -0.289, fails the total-score bar); w5s_randk8 G +0.0147 (+0.0001,
not better; total +0.120).

**Alternatives**: total score only (rejected: blind to moderate loop gains, the project's central question);
G reported but not deciding (rejected by the owner: an arm that improves the loop but not the score would
still be dropped); a fixed absolute margin on G (rejected for now: the control spread is measured, so 2 SE
against it is the same shape as D021).
**Best practice**: one pre-registered primary contrast per hypothesis, judged against a pooled null
(Bouthillier et al., MLSys 2021, as D018/D021); a second pre-set criterion is acceptable when it measures
the hypothesis directly rather than through a diluted aggregate.
**Revisit**: if a loop arm passes on G but loses more than 0.25 on stress K=4, or if the hole-filled G
disagrees in sign with the raw G for a passing arm.

## D040 — Final run stops at epoch 33 of a 60-epoch cosine (paired 1-SE rule) (2026-11-11)

**Decision (owner, 2026-11-11)**: the final all-data model trains the current recipe with a 60-epoch cosine
schedule and stops after epoch 33 (arm pattern `w4_rgb_enrich_color_e60s33`), the epoch chosen by the paired
one-standard-error rule in `scripts/cv_epoch.py` on the 5-fold cross-validation (`$TEAM/runs/cv5_stop_epoch.json`).
Closes KL-127.

**Why**: the schedule test (owner 2026-11-11; seed 11; per-epoch dev A at K=4 from `epoch_log.json`) asked
whether the 60-epoch gain is only the learning-rate position (anomaly F2). Both plans peak near the middle of
their cosine and then decline on dev: 30-epoch plan stopped at 15: peak 0.5241, score 52.013
(`v2s_w4_rgb_enrich_color_e30s15_s11`, job 8575435.1); stopped at 22: peak 0.5245 at epoch 16, best-epoch score
52.026 (`_e30s22_s11`, job 8575435.2); the full 30-epoch run scores 51.693. The 60-epoch plan peaks higher, 0.5327
at epoch 33, best-epoch score 52.634, 51.828 at epoch 60 (`v2s_w4_rgb_enrich_color_e60_s11`). So the longer plan
gains beyond LR position, and its dev peak coincides with the paired-rule epoch 33. The textbook rule picks 28
(dev 0.5312 on this seed).

**Alternatives**: textbook unpaired 1-SE rule, epoch 28 (ESL 7.10; more conservative, 0.0015 lower on the seed-11
dev curve); two more 60-epoch dev seeds before deciding (about 10 GPU-h; rejected: CV already picks 33 on 5 folds).
**Best practice**: choose the stopping point by cross-validation and a one-SE rule (Hastie, Tibshirani, Friedman,
ESL 7.10); the paired variant uses the per-fold differences, which removes the fold-difficulty variance the
folds share. The report states the variant.
**Revisit**: if the final recipe changes (a wave-5 arm is adopted), re-run the CV stop-epoch selection for it; if
dev seeds 12/13 of a 60-epoch run peak more than 5 epochs away from 33.

## D041 — DINOv3-L/16 full-length H0 + refiner + K-curve, pinned before the run (2026-11-12)

KL-125's own "Fix trigger" column named the next step after D035's 5-epoch H0 shard screen: "Re-run
at full length first (a 5-epoch shard screen, same caveat as the other arms)." This entry pins and
reports that re-run, isolated from the shipped recipe via `roadseg/encoder_select.py` +
`roadseg/encoders/side_v3l.py` (commit 8b733c0): a `ROADSEG_ENCODER_MODULE` env var redirects
`active_encoder` for an opted-in job only, identity-equal to `roadseg.active_encoder` when unset, so
no other job or test is affected. The DINOv3-L/16 feature cache lives at
`$TEAM/features/dinov3_l16_1024-02b19d2521fc/` (job 8591948, 53 GB), keyed separately from the DINOv2
cache by `roadseg/cache.py:path_for`'s encoder+weights-hash naming -- structurally unable to collide.

Two stages, each pre-registered in `experiments/T8_v3l_refiner.md` before its own dev evaluation
(D009): Stage 1, full-Train H0 (`scripts/train_h0.py --fold-scheme id64`) scored on real dev; Stage 2,
the reference refiner (`configs/refiner_v1.json`, unmodified) trained and K-swept on the same cache,
at the project's standard 3 seeds (D014).

**Why this shape:** D035 already established the sign-consistency-plus-own-spread standard for
judging whether an encoder arm's effect is real (3/3 seeds, effect bigger than the arm's own spread).
This entry applies that same standard one level up -- at full-Train H0 and at the full-refiner K4
level -- rather than trusting the 5-epoch shard number, which is exactly the gap KL-125 flagged.
**Alternatives considered:** skip the full retrain and ship a decision off the shard screen alone --
rejected, that is precisely the caveat KL-125 named. **Revisit:** if a later staff answer to Q3 changes
what's eligible to ship, this entry's measurements (not its non-decision about shipping) are the ones
to re-read.

**Measured 2026-11-12 (jobs 8591948 cache, 8593120 H0, 8595624/8598467/8598468 refiner train,
8597983/8598705/8598707 refiner eval; artifacts under `$TEAM/runs/{h0_v1,refiner_v1_v3l_s1{1,2,3}}`):**

| stage | quantity | DINOv2 (standing) | DINOv3-L/16 (measured) | delta |
|---|---|---:|---:|---:|
| H0 | dev_A (full head) | 0.4646 | 0.4883 | +0.0237 |
| Refiner | A(4), mean of 3 seeds | 0.4986 | 0.5085 | +0.0099 |

Refiner A(4) per seed: s11 0.5068 (+0.0082), s12 0.5081 (+0.0095), s13 0.5105 (+0.0119); own spread
0.0037, every delta exceeding it. **Positive on 3 of 3 seeds at both stages.** Both predictions
(`experiments/T8_v3l_refiner.md`) landed inside their registered ranges.

**The H0-level gain does not pass through linearly to K4** (+0.0237 at H0 vs +0.0099 at K4, a ratio of
about 0.42), consistent with `REPORT_FACTS.md` §8f's P3 probe (an injected near-perfect y0 decays
toward the refiner's own equilibrium under iteration) and with the cross-experiment observation that
most refiner variants on record converge to a K4 quality in the 0.49-0.52 band regardless of
architecture or input changes. This run's own K4 values (0.5068-0.5105) sit at the upper edge of that
band rather than clearly outside it.

**This does not reopen the shipped recipe.** KL-125's reasoning for shipping DINOv2 this wave is
logistics (a switch means a new cache, screen and CV), stated as independent of any arm's score -- the
same non-reopening logic applies here, now with a full-length, 3-seed-replicated result instead of a
5-epoch shard number. **This does not clear D035's switch-rule conditions (2)/(3)**: staff Q3 (DINOv3
licence, multi-layer features) is still unasked, and the Meta "other" licence for the web weights
still needs disclosure before any shipping decision. KL-125 is updated with this evidence, not closed.

## D042 — H1 step B: Val-like imagery in H0, full D038-lesson-clean refiner retrain (2026-11-13)

`docs/H0_ENCODER_TASKS.md` §2 ranked H1 (put Val-like imagery into H0 training) first among Rocio's H0
tasks: on dev, the Train-only shipped head draws no road at all on 198/202 road-bearing tiles, and the
refiner does not recover them (road IoU ~0.005 in every arm tried). H1 step A (job 8606240, no new
training: reused existing CV5 fold-head K0 masks) confirmed the premise -- rural empty-K0 share drops
from 43.3% (Train-only) to 6.9%/5.0%/2.0% (dev/holdout/train) once the head sees other-region imagery.
Step B "count first" (job's own script, `scripts/count_val_components_without_dev.py`) found only 86
of 557 holdout tiles sit in abutment components with no dev tile (KL-118: the other 1349 mix dev and
holdout and must stay excluded) -- a +3.4% addition to Train's 2522 tiles, much smaller than "Val-like
imagery" suggests.

Trained H0 on Train+86 (`scripts/train_h0_val_like.py`, job 8608232): of the 198 fully-missed dev road
tiles, 78.3% now get some road (mean IoU 0.127, up from 0); of the 224 correctly-empty dev tiles, 81
(36%) now draw some false road -- a real recall gain, real but smaller cost.

**The D038 lesson, applied this time instead of ignored:** D038 (KL-132) showed that training the
refiner on a better fold-head's OOF first guess while still evaluating K0 against the old production
head gives a meaningless, misleadingly negative result (train/eval y0 mismatch). This entry does it
correctly: `scripts/train_h0_val_like_fold.py` trains OOF fold heads (`val_like_fold0/1`, id64 scheme,
on Train+86, new tags via `ae.h0_file` -- never overwriting production `fold0`/`fold1`/`mix`, D036) and
bundles the already-trained full head with the unchanged DINOv2 encoder into its own baseline file
(`dinov2.save_baseline`, new path, never `ae.BASELINE_FILE`). `scripts/make_refiner_v1_val_like_config.py`
sets `configs/refiner_v1.json`'s `fold_heads` to the new prefix (mirrors D038's own
`make_w3_gridd4_mixh0_config.py`) -- `train_refiner.py` already reads an arbitrary `fold_heads` prefix,
so the refiner trainer itself needed no code change. The reference refiner (unmodified architecture,
30 epochs, 3 seeds) trained on this config and was evaluated with `--baseline` pointing at the new
bundled file, so training and test-time y0 come from the same head this time.

**Measured 2026-11-13 (jobs 8615066-68 train, 8615523-25 eval; `$TEAM/runs/refiner_v1_val_like_s1{1,2,3}/`):**

| seed | A(0) | A(1) | A(2) | A(4) | A(6) | A(8) | A(4) vs main (0.4986) |
|---|---:|---:|---:|---:|---:|---:|---:|
| s11 | 0.4873 | 0.5221 | 0.5229 | 0.5208 | 0.5161 | 0.5131 | +0.0222 |
| s12 | 0.4873 | 0.5209 | 0.5194 | 0.5172 | 0.5128 | 0.5082 | +0.0186 |
| s13 | 0.4873 | 0.5186 | 0.5173 | 0.5173 | 0.5147 | 0.5122 | +0.0187 |
| **mean** | 0.4873 | 0.5205 | 0.5199 | **0.5184** | 0.5145 | 0.5112 | **+0.0198** |

Own spread (max − min of A(4)): **0.0036**, every seed's delta far exceeding it -- **positive on 3 of 3
seeds**, same sign-consistency-plus-own-spread standard D035/D041 applied at the encoder level, now
applied here. A(0) = 0.4873 exactly matches the H0-only measurement in all three seeds: no D038-style
mismatch this time.

**This gain (+0.0198 mean at K4) is larger than the DINOv3-L/16 encoder swap's (+0.0099, D041), and the
architecture here is plain `refiner_v1` -- no RGB readout, no colour enrichment, no feature-grid flips.**
Mean score (~51.79) is comparable to or slightly above the team's current best recipe
`w4_rgb_enrich_color`'s historical dev scores (51.693/51.611/51.724, mean ~51.68), despite having none
of that recipe's architecture additions. The H0-level fix, on its own, moved K4 quality about as much as
the team's entire wave-4 architecture program.

**Caveat raised, now checked:** per the task doc's own "do not retry / risks" note, dev is no longer a
clean held-out set once Val-origin tiles enter training even indirectly -- the 86 added holdout tiles
are not in dev's own abutment component, but they share the same broader acquisition region and domain
distribution as dev. The task doc's own open question 2 ("is F5 coverage or same-source leakage? ... a
leave-one-region-out check would settle it") applied directly.

**Leave-one-region-out check (2026-11-14, job 8619252, `scripts/train_h0_val_like_region_holdout.py`):**
held out an entire CV5 region (fold 0: 429 of 2522 Train tiles, 17 of the 86 safe tiles -- 2162 tiles
remain) from H0 training entirely, then measured the recall gain specifically on fold 0's own 264 dev
tiles, which the model had now never seen anything from, directly or by component adjacency (not just
"not abutting" but zero exposure to anything in that whole region).

| | all dev (n=198/224) | fold-0-only dev (n=30/43) |
|---|---|---|
| Recall on fully-missed tiles | 79.3% | **96.7%** |
| False-road cost | 39.7% | 44.2% |

**The recall gain is as strong or stronger on the region held out entirely, not weaker.** Same-source
leakage predicts the opposite: a region with zero training exposure should recover less than tiles
whose broader neighbourhood (other folds) was represented in training, not more. False-road cost is
comparable between the two. **This resolves the open question in favour of generalization, not
leakage** -- the gain reflects genuine coverage of other-region imagery (item 5 of
`docs/H0_ENCODER_TASKS.md` §1), not same-source similarity to the specific dev tiles scored. One fold
tested, n=30 road-bearing tiles in the fold-0-only breakdown; a result this clean on one held-out
region is reassuring but not the same as testing all 5.

**Does not reopen the shipped recipe or any encoder decision** (KL-125/D035/D041 stand unchanged --
this is an H0-level, not encoder-level, change). **Does** directly answer H1's own research question
(does Val-like imagery in H0 training help) with a clear, replicated, mechanistically-correct yes at
the H0-recall and full-refiner level alike, now with the leakage-vs-generalization question checked
and resolved toward generalization.

## D043 — H2: colour-jitter H0 augmentation, negative on the D036 bar (2026-11-14)

`docs/H0_ENCODER_TASKS.md` H2 (rank 2): test the same suspected dev-rural colour-cast cause H1 (D042)
partly fixed, but without touching any Val label -- shift Train images toward Val's measured blue-red
statistic, re-encode, train H0 on originals + the shifted copy. Independently re-measured the cited
external statistic first (`scripts/measure_bluered_shift.py`, job 8672942: Train-rural-road mean
blue-red 0.0106, dev 0.0436, dev share above 0.04 is 49.5% -- reproduces the external report almost
exactly), then calibrated the shift delta (0.03) against the measured gap rather than the external
report's unexplained "+0.17" figure. `roadseg/enrich.py:blue_red_shift` + `COLOUR_VARIANTS`,
`scripts/build_cache.py --variant aug_bluered` (Train-only, isolated cache key, same guarantee
`AUG_VARIANTS` already gives), `scripts/train_h0_colour.py` (3 seeds, D036-compliant: never writes
`ae.BASELINE_FILE`/`ae.h0_file("fold0"/"fold1"/"mix")`).

Unlike H1 step B, this head is genuinely Train-only (no real Val pixels, only a synthetic colour-shifted
copy of Train's own images), so the D036 bar (K0 dev A mean over 3 seeds > 0.4778) directly applies and
dev stays a clean held-out set throughout -- the comparison to H1 is apples-to-apples on method, not
just outcome.

**Measured 2026-11-14 (job 8687469, prediction `experiments/H2_colour_jitter_h0.md` registered first,
D009):**

| | dev_A_mean | dev_A_mean_rural | recall on 198 missed | false-road cost (/224) |
|---|---:|---:|---:|---:|
| H2 (this entry) | 0.4666 | 0.3647 | 22.6% | 34.0 (15.2%) |
| H1 (D042, for comparison) | n/a (not Train-only) | n/a | 78.3% | 81 (36%) |

**Does not clear the D036 bar** (0.4666 vs 0.4778). A real but modest recall gain (22.6%, vs H1's
78.3%) at a modest false-road cost (15.2%, vs H1's 36%) -- direction and rough magnitude matched the
registered prediction (which predicted a smaller, more uncertain effect than H1, and did not expect the
bar to clear). Two secondary numbers missed their predicted ranges on the pessimistic side (rural
dev_A 0.3647 just under the predicted [0.37, 0.41]; false-road cost 34 tiles above the predicted
[10, 25]) -- the recall-to-cost trade here (roughly 1.5:1) is less favourable than H1's (roughly 2.2:1).

**Why this result is informative despite not clearing the bar:** it isolates how much of H1's gain the
colour statistic alone explains. H1 added real Val-origin tiles (texture, content, acquisition
conditions, and colour, all at once) and got a 78.3% recall gain that survived a full refiner retrain
with region-held-out validation (+0.0198 mean A(4), D042). H2 isolates just the colour statistic and
recovers only 22.6% -- confirming colour is a real but minor contributor, consistent with H1's own
step-A finding that "the Train-like colour tercile still misses 20.5% of road, about 10x the Train OOF
rate" even with real tiles present. Most of H1's gain is not explained by colour alone.

**Not pursuing further:** a second, larger-delta colour copy (the task doc's "1 to 2 copies") given the
wave-4 "extra copies per tile gave no gain for the refiner" precedent and this result's already-weak
showing -- a stronger shift risks moving further from Train's real distribution without a correspondingly
larger gain. **Does not reopen** the shipped recipe or any encoder decision (H0-level, Train-only
change, no Val labels touched).

## D044 — Combine D042's val_like H0 with the team's best recipe: gains stack, larger than predicted (2026-11-18)

D042's val_like H0 fix (+0.0198 mean A(4) on plain `refiner_v1`, no RGB/enrichment) and the team's best
recipe `w4_rgb_enrich_color` (RGB readout + colour/grid-flip enrichment, D031/D032; historical dev scores
51.693/51.611/51.724, mean 51.676) were independently confirmed gains from different mechanisms -- an
H0-level data fix vs a refiner-level architecture change -- never tested together. Retrained
`w4_rgb_enrich_color` unchanged except `fold_heads` pointed at D042's `val_like_fold` OOF heads
(`scripts/make_w4_rgb_enrich_color_val_like_config.py` -> `configs/w4_rgb_enrich_color_val_like.json`),
evaluated with `--baseline` pointed at D042's bundled `baseline_val_like.safetensors`. No refiner-trainer
or eval code change needed: `fold_heads` and `--baseline` were already generic (same mechanism as D038's
`make_w3_gridd4_mixh0_config.py` and D042's own `make_refiner_v1_val_like_config.py`). Prediction
registered first (`experiments/D044_combined_h0_recipe.md`): K4 dev A mean 0.527 (score ~52.7, range
52.5-53.0), "mostly additive."

**Measured 2026-11-18 (jobs 8732819-21 train, 8749452-54 eval; `$TEAM/runs/{v2s_w4_rgb_enrich_color_val_like_s1{1,2,3},eval_w4_rgb_enrich_color_val_like_s1{1,2,3}}/`):**

| seed | A(0) | A(1) | A(2) | A(4) | A(6) | A(8) | official score |
|---|---:|---:|---:|---:|---:|---:|---:|
| s11 | 0.4873 | 0.5268 | 0.5324 | 0.5326 | 0.5272 | 0.5221 | 53.102 |
| s12 | 0.4873 | 0.5251 | 0.5340 | 0.5344 | 0.5301 | 0.5238 | 53.173 |
| s13 | 0.4873 | 0.5250 | 0.5347 | 0.5367 | 0.5312 | 0.5253 | 53.299 |
| **mean** | 0.4873 | 0.5256 | 0.5337 | **0.5346** | 0.5295 | 0.5237 | **53.191** |

A(0) is bit-identical across all three seeds (0.48727739576353607) and matches D042's own A(0) exactly --
same bundled baseline, no train/eval y0 mismatch. Own spread (max-min) of the official score is 0.197,
dwarfed by the delta against both reference points: **+1.515 vs the recipe alone** (53.191 - 51.676) and
**+1.40 vs D042 alone** (53.191 - ~51.79) -- positive and far outside own-spread noise on 3 of 3 seeds,
same sign-consistency-plus-own-spread standard as D035/D041/D042.

**Exceeds the registered prediction** (0.527 / score ~52.7, range 52.5-53.0; measured 0.5346 / 53.191, a
larger stack than expected per the prediction's own "what would count against this" note). Checked for a
wiring bug before trusting it, per that same note: each seed's `report.json` records its own matching
checkpoint and `run.json`, the shared `baseline_val_like.safetensors` path, `rgb_features: true`, and
`v2_options` exactly matching the recipe (`ffn: mixffn, local: dw7, rgb_readout: true, smooth: true`) --
no mismatch found. The two mechanisms appear to be closer to fully additive than "mostly additive":
RGB-readout/enrichment improves how the loop refines whatever first guess it is handed, and does not
depend on which head produced that guess, so a better H0 and a better refiner architecture compound
rather than trade off.

**This is the best dev score on record for this project at the time of writing**, ahead of the production
recipe (51.676), D042's plain-refiner result (~51.79), and the 60-epoch/stop-33 final-schedule candidates
being evaluated in parallel on `docs/w5-final-schedule` (reference 52.447, long-progress-loss 52.594) --
though that comparison is not apples-to-apples: this run is the plain 30-epoch schedule, not the final
60-epoch/stop-33 one, so a like-for-like comparison needs D044's combination re-run on that schedule
before any recipe decision.

**Does not reopen the shipped recipe by itself** -- this is Rocio's own H0 track result, not a team
decision; the final recipe (schedule, long-progress-loss, encoder) is still open (`docs/TEAM_TODO.md`,
18 Nov). **Does** strongly suggest the val_like H0 fix should be part of whatever recipe ships, and that
testing it should extend to the actual final-schedule candidate, not just the 30-epoch baseline tested
here.

## D045 — KL-135: the all-data H0 head for the final model (2026-11-18)

The final all-data model must ship with an H0 head trained on **every** labelled tile, not the
Train-only `baseline_h0_v1` (KL-135). Investigation found most of the mechanism already built: the
refiner-training side (`scripts/train_refiner.py`, `data.y0_head_folds(scheme, "final")`) already
consumes the 15 existing CV heads (`h0_cv5_v1_x0`..`x4`+pairs, job 8473232, D033) correctly over all
5 folds -- no code change needed there. The one genuinely missing artifact was a head trained on all
4191 tiles with **no** fold excluded at all, for the K0 the hand-in reads at inference; `cv_head_sets`
only ever produces heads that exclude at least one fold.

Added `scripts/train_h0.py:all_data_head` (`--fold-scheme cv5_v1 --all-data`), a new function parallel
to (not inside) `cv_heads()` -- that function's 15 artifacts are untouched. New tag `cv5_v1_all`, new
seed 35 (`CV_SEED0` + the 15 existing heads, never reused, never 523), bundled via `dinov2.save_baseline`
directly to a new file `baseline_h0_cv5_v1_all.safetensors` (never `ae.save_baseline`/`ae.BASELINE_FILE`,
D036). 7 new tests (`tests/test_cv_heads.py`): CLI wiring (`--all-data` requires a CV `--fold-scheme`),
the training-tile scope (all 5 tiles, no exclusion, correct tag/seed, never touches the production
baseline), and the duplicated diagnostic helpers (same convention as every other `train_h0_*.py` script
this track has used).

**Measured 2026-11-18 (job 8756239, commit 955c290; 0.218 GPU-h, peak 37.9 GiB host / 0.37 GiB CUDA --
trivially cheap, a single head on cached features):**

| | value |
|---|---:|
| dev_A ("descriptive only" -- see caveat below) | 0.7013 |
| recall on the 198 fully-missed dev road tiles (descriptive only) | 89.4% (n=198) |
| false-road cost on the 224 correctly-empty dev tiles (descriptive only) | 62/224 (27.7%) |

**These numbers are not a held-out estimate and must never be quoted as one.** This head's own training
set includes every dev tile by construction (that is the entire point of KL-135), so its high dev_A and
high recall are partly genuine out-of-distribution generalization and partly the head having literally
seen these exact tiles' labels during training -- the two are not separable from this number alone. The
project's real generalization estimate for this track remains the CV number on record (D033); this run's
numbers are reported only as a sanity check (the head is not obviously broken) and as a point of
comparison against the Train-only production head's own well-known dev_A (0.4646) and recall (0%, KL-018)
on the same descriptive terms -- not as a replacement for the CV estimate.

**Closes the artifact gap in KL-135.** Updating KL-135's status: the one missing piece (the all-data
head itself) is built; the actual final-model training run (which recipe, which schedule, whether the
long-progress-loss candidate is adopted) remains a separate, larger, not-yet-decided team step -- this
entry does not take that step and does not reopen the final-recipe decision.

**Alternatives considered:** reusing one of the existing 4-fold heads (`baseline_h0_cv5_v1_x{k}`) as a
stand-in for "all data" -- rejected (confirmed with the user): it still withholds one fold's tiles, which
is not actually all-data and arbitrary in which fold to pick. **Revisit:** once the final recipe/schedule
is decided, a `cv_round: "final"` smoke run against this new baseline should be run before the real
all-data training commits GPU-hours (not yet done in this entry).

**Sequencing caveat, flagged after the fact:** this head (`cv5_v1_all`) and its bundled baseline are
built on the DINOv2 feature cache and the `cv5_v1` fold scheme as they stand today -- the *mechanism*
verified here (`cv_round: "final"` already correctly consumes out-of-fold heads over all 5 folds) holds
regardless of encoder, but the specific artifact does not. D046 (same day) measured DINOv3-L/16 beating
the DINOv2 reference by a real margin on the team's final recipe; if the team adopts it, this entry's
all-data head is stale and a DINOv3-L equivalent must be built before the real final-model run (same
cheap cost, ~0.2 GPU-h, just not yet done). In hindsight, resolving the encoder question (D046) before
building an encoder-specific artifact (this entry) would have avoided the possible rebuild -- noted here
for future sequencing, not as a correction of this entry's own result.

## D046 — DINOv3-L/16 on the final recipe: beats the DINOv2 reference, inside the predicted range (2026-11-19)

Owner assignment (18 Nov): test DINOv3-L/16 on the team's actual final recipe/schedule
(`w4_rgb_enrich_color_e60s33`, D040), compared against the DINOv2 reference score 52.447. T8/D041 had
only measured the encoder swap on a plain, stripped-down `refiner_v1` (K4 +0.0099) -- never on the real
final architecture (RGB readout + enrichment) at its real schedule (60-epoch cosine, stop 33).

**One real code gap found and fixed:** `roadseg/train.py:frozen_encode` (used only when `config["enrich"]`
is set, to re-encode augmented RGB on the fly) hardcoded `from roadseg import active_encoder`, bypassing
the T8 `ROADSEG_ENCODER_MODULE` redirect (`roadseg/encoder_select.py`). Never caught before because no
prior T8/D041 config ever set `enrich` -- `w4_rgb_enrich_color_e60s33` is the first config on this track
that does. Fixed to import from `roadseg.encoder_select` instead (behaviour-preserving when the env var
is unset, confirmed identity-equal via `sys.modules`); new test confirms the redirect is honoured. New
committed config `configs/w4_rgb_enrich_color_e60s33.json` (`scripts/make_v3l_final_config.py`,
unchanged from `make_config` -- the encoder swap is a pure env-var redirect, not a config key). Everything
else needed (feature cache covering all splits, DINOv3-L fold heads from D041's Stage 1, RGB-readout's
already-parameterized channel math) was already in place.

Prediction registered first (`experiments/D046_v3l_final_recipe.md`): score 53.4, range [52.8, 54.0],
reasoning from two measured reference points (the matched-architecture encoder gain, +1.498 score on
plain `refiner_v1`, vs D041's own H0-to-K4 attenuation ratio ~0.42) pulling toward full additivity
(~53.95) and partial attenuation respectively.

**Measured 2026-11-19 (jobs 8772248-50 train, 8791830-32 eval;
`$TEAM/runs/{v2s_w4_rgb_enrich_color_e60s33_v3l_s1{1,2,3},eval_w4_rgb_enrich_color_e60s33_v3l_s1{1,2,3}}/`):**

| seed | A(0) | A(1) | A(2) | A(4) | A(6) | A(8) | official score |
|---|---:|---:|---:|---:|---:|---:|---:|
| s11 | 0.4883 | 0.5235 | 0.5329 | 0.5343 | 0.5304 | 0.5262 | 53.121 |
| s12 | 0.4883 | 0.5235 | 0.5349 | 0.5387 | 0.5356 | 0.5324 | 53.459 |
| s13 | 0.4883 | 0.5226 | 0.5345 | 0.5365 | 0.5355 | 0.5346 | 53.256 |
| **mean** | 0.4883 | 0.5232 | 0.5341 | **0.5365** | 0.5338 | 0.5311 | **53.279** |

A(0) is bit-identical across all three seeds (0.48830750907373255) and matches D041 Stage 1's measured
`dev_A` exactly -- confirms the v3l baseline loaded correctly, no mismatch. Each seed's `report.json`
carries its own matching `checkpoint`/`train_run`, `git_dirty: False`, `rgb_features: True`. Own spread
(score, max-min) is 0.339, far smaller than the delta against the DINOv2 reference (+0.832), positive
on 3 of 3 seeds -- same sign-consistency-plus-own-spread standard as D035/D041/D042/D044/D045.

**Falls inside the registered prediction range** (53.279 vs predicted 53.4, range [52.8, 54.0]), closer
to the "partial attenuation" reading than the "full additivity" one: the naive full-additivity estimate
(52.447 + 1.498 ≈ 53.95) overshoots the measured result by about 0.67, while the matched-architecture
encoder gain (+1.498 on plain `refiner_v1`) only partly carries through onto the richer recipe (+0.832
measured here) -- a pass-through ratio of about 0.56, between D041's own H0-to-K4 ratio (0.42) and full
carry-through (1.0). Consistent with the recipe's own architecture (RGB readout, enrichment) being
tuned around DINOv2's feature space, as flagged as a risk in the prediction's reasoning.

**DINOv3-L/16 beats the DINOv2 final recipe by a real, replicated margin** (+0.832 score, 3/3 seeds,
own spread 0.339). This is a stronger, more directly relevant result than D041's plain-`refiner_v1`
test, since it is measured on the team's actual locked-in architecture and schedule, not a stripped-down
control. **Does not itself clear D035's switch-rule conditions (2)/(3)** (staff Q3 licence/multi-layer-
features still genuinely unasked; the "other teams use it" observation logged in `docs/STAFF_ANSWERS.md`
this session is explicitly not a substitute for that) and **does not reopen the owner's final-recipe
decision by itself** -- this is Rocio's own encoder-track result, handed off for the team to weigh
alongside the long-progress-loss candidate and the final-schedule decision still open as of 18 Nov.

**Not yet tested (confirmed scope with the user, cost-bounded):** the long-progress-loss candidate
(`w5g_prog16`, DINOv2 reference 52.594) on DINOv3-L, and resolution/downsampling adjustments to the
DINOv3-L cache the owner's note also flagged -- both cheap, natural follow-ups now that this result is
in, not committed to upfront.

## D047 — w5g_prog16 (long-progress-loss) on DINOv3-L/16: beats both references by a larger margin than predicted (2026-11-20)

Follow-up to D046 (DINOv3-L/16 beats the DINOv2 final-recipe reference, +0.832). Tests the second
owner comparison point: `w5g_prog16` (Philipp's long-progress-loss candidate, PR #29, merged; "leading
candidate" per `docs/TEAM_TODO.md` 18 Nov, not yet a formally adopted recipe) on the same DINOv3-L/16
encoder. No new code -- confirmed `w5g_prog16` differs from D046's arm only in `progress`
(`{"m": 16, "window": 4}` vs `{"m": 6}`) and `name`; `progress_loss` is pure loss-shaping over model
outputs, no encoder-specific path, so D046's `frozen_encode` fix already covers it.

Prediction registered first (`experiments/D047_v3l_prog16.md`): score 53.43 (range 53.0-53.9), reasoning
that a loop-dynamics loss change should transfer more cleanly across encoders than D046's architecture
gain did (0.56 pass-through ratio), landing closer to full additivity (52.594 DINOv2 reference + 0.147
own gain applied to D046's 53.279 base).

**Measured 2026-11-20 (jobs 8810863-65 train, 8820883-85 eval;
`$TEAM/runs/{v2s_w5g_prog16_v3l_s1{1,2,3},eval_w5g_prog16_v3l_s1{1,2,3}}/`):**

| seed | A(0) | A(1) | A(2) | A(4) | A(6) | A(8) | official score |
|---|---:|---:|---:|---:|---:|---:|---:|
| s11 | 0.4883 | 0.5261 | 0.5397 | 0.5398 | 0.5393 | 0.5389 | 53.647 |
| s12 | 0.4883 | 0.5251 | 0.5408 | 0.5453 | 0.5453 | 0.5447 | 53.980 |
| s13 | 0.4883 | 0.5260 | 0.5404 | 0.5489 | 0.5511 | 0.5513 | 54.190 |
| **mean** | 0.4883 | 0.5257 | 0.5403 | **0.5447** | 0.5452 | 0.5450 | **53.939** |

A(0) is bit-identical across all three seeds and matches D041/D046's known value (0.4883) exactly.
Each seed's `report.json` carries its own matching `checkpoint`/`train_run`, `v2_options` exactly
matching the recipe, and `run.json`'s training config confirms `progress: {"m": 16, "window": 4,
"alpha": 0.5}` loaded correctly -- no wiring mismatch, checked directly per the prediction's own
"what would count against this" flag (a score above 53.9 was named as needing this check).

**Exceeds the registered prediction** (53.939 vs 53.43, range [53.0, 53.9] -- just above the upper
bound). Own spread (score, max-min) is 0.543, far smaller than either delta below, positive on 3 of 3
seeds -- same sign-consistency-plus-own-spread standard as D035/D041/D042/D044/D045/D046.

| comparison | value | delta |
|---|---:|---:|
| vs DINOv2 `w5g_prog16` reference (52.594) | +1.345 | |
| vs D046 (DINOv3-L, no progress loss, 53.279) | +0.660 | |
| vs the progress-loss's own DINOv2-only gain (0.147) | | **ratio ~4.5x** |

**The long-progress-loss gain is roughly 4.5x larger on DINOv3-L/16 than on DINOv2** -- a substantially
stronger interaction than predicted, not just "closer to full additivity" as reasoned. A likely
mechanism, visible directly in the K-curve: on DINOv3-L, A(6) and A(8) are flat-to-rising relative to
A(4) (s13: 0.5489 -> 0.5511 -> 0.5513), the opposite of the falling K8-K4 pattern every other recipe on
record shows (including D046's own plain final-recipe run on this same encoder, A(8) 0.5311 < A(4)
0.5365). The richer DINOv3-L features combined with supervision out to 16 steps appear to let the loop
keep improving past K4 rather than degrade -- consistent with `w5g_prog16`'s own documented DINOv2-level
effect (K8-K4 rising, +0.0017) but far more pronounced here.

**This is the best dev score on record for this project.** Does not clear D035's switch-rule conditions
(2)/(3) (licence/multi-layer-features still genuinely unasked) and does not itself adopt `w5g_prog16` as
the final recipe -- that remains the owner's decision, now with a second, larger data point in its
favour specifically on DINOv3-L. **Open next step:** given the K8-K4 rising pattern here is stronger
than on DINOv2, a longer K-sweep (K up to 16, `scripts/eval_long_k.py`) on this specific run would be
worth running before concluding where this combination's own quality ceiling sits.

## D048 — Long K-sweep on D047: the "rising K8" pattern is a later, higher peak, not unbounded improvement (2026-11-21)

D047 noted A(6)/A(8) flat-to-rising relative to A(4) on the standard 5-point K curve (0,1,2,4,8) and
flagged a longer sweep as the open next step before drawing conclusions. This entry runs it
(`scripts/eval_long_k.py`, K=0..16) on all 3 of D047's seeds.

**Second instance of the encoder-redirect gap found and fixed:** `scripts/eval_long_k.py` also hardcoded
`from roadseg import active_encoder` (used to call `load_baseline` on the run's baseline file), the same
family of bug D046 found in `roadseg/train.py:frozen_encode`. On a v3l run this would call DINOv2's
`load_baseline_file` on a v3l-format file -- a loud preprocess-string mismatch, not silent corruption,
but it blocked this sweep entirely until fixed. Fixed to import from `roadseg.encoder_select`
(module-level import is correct here, since `ROADSEG_ENCODER_MODULE` is already set by qsub before the
process starts -- same pattern `scripts/train_refiner.py` already used correctly). New identity test
(`tests/test_w5k_longk.py`).

**Measured 2026-11-21 (jobs 8833440-42; guard check: every seed's A at K=0,1,2,4,8 matches
`eval_dev/report.json` to `abs_diff: 0.0` exactly, confirming the sweep scores the same model through
the same path):**

| seed | peak K | peak A | A(16) | peak -> K16 delta | holes<=16px at peak | holes<=16px at K16 |
|---|---:|---:|---:|---:|---:|---:|
| s11 | 3 | 0.5410 | 0.5333 | -0.0077 | 75,484 | 198,747 |
| s12 | 5 | 0.5455 | 0.5397 | -0.0058 | 64,595 | 146,926 |
| s13 | 7-8 | 0.5513 | 0.5473 | -0.0040 | ~64,500 | 118,226 |

**Every seed eventually decays** -- the same pinhole-driven mechanism documented throughout this
project (holes growing 3-4x from peak to K16 in every seed here too). D047's "rising K8" observation
was real but was a sampling artifact of the 5-point curve (0,1,2,4,8): each seed's actual peak sits at a
different K (3, 5, or 7-8), so A(8) alone looked like it was still rising for seeds whose peak falls at
or after K8 (s12, s13), while s11's peak (K3) had already passed by K4. **Refined reading: this
combination (DINOv3-L/16 + long-progress-loss) does not break the decay pattern every other recipe on
record shows -- it shifts the peak later and higher, and makes the post-peak decay slower and shallower**
(s13's peak-to-K16 delta, -0.0040, is noticeably smaller than D046's own plain-recipe decay rate on the
same encoder). This is still a genuinely favourable property (a wider, more forgiving K-window around
the loop's chosen operating point, K4), just not the "unbounded improvement" framing D047 raised as an
open question.

**Does not change D047's own K4-level result or verdict** (score 53.939, best on record) -- this entry
only refines the *interpretation* of the K6/K8 behaviour noted there, using the fuller sweep the file
itself flagged as the next step. Does not reopen the final-recipe decision.

## D049 — val_like H0 + the final recipe, on the final schedule: the DINOv2 control (2026-11-21)

Requested by the research-wave audit (PR #33): the matching DINOv2 control for D050 (DINOv3-L x
val_like). D044 already proved val_like H0 stacks with the recipe architecture (score 53.191), but only
on the plain 30-epoch base -- never on the actual final schedule (`w4_rgb_enrich_color_e60s33`, D040).
No new H0 training: reuses D042's existing `val_like_fold0/1` heads and `baseline_val_like.safetensors`
unchanged, combined with the new committed config `configs/w4_rgb_enrich_color_e60s33_val_like.json`
(= D040's schedule + D042's `fold_heads` override, identical mechanism to D044/D046).

**Measured 2026-11-21 (jobs 8845290-92 train, 8848895/897/899 eval;
`$TEAM/runs/{v2s_w4_rgb_enrich_color_e60s33_val_like_s1{1,2,3},eval_w4_rgb_enrich_color_e60s33_val_like_s1{1,2,3}}/`):**

| seed | A(0) | A(1) | A(2) | A(4) | A(6) | A(8) | official score |
|---|---:|---:|---:|---:|---:|---:|---:|
| s11 | 0.4873 | 0.5292 | 0.5390 | 0.5406 | 0.5368 | 0.5335 | 53.725 |
| s12 | 0.4873 | 0.5277 | 0.5394 | 0.5416 | 0.5383 | 0.5338 | 53.771 |
| s13 | 0.4873 | 0.5307 | 0.5397 | 0.5433 | 0.5390 | 0.5339 | 53.932 |
| **mean** | 0.4873 | 0.5292 | 0.5394 | **0.5418** | 0.5380 | 0.5337 | **53.809** |

A(0) is bit-identical across all three seeds and matches D042's own val_like A(0) exactly (0.4873) --
no train/eval y0 mismatch. Own spread (score, max-min) 0.208, far smaller than the delta vs D044's
30-epoch result (53.191): **+0.618**, roughly D040's own schedule effect, consistent with the prediction.
Loop gain G = A4-A1 per seed: 0.0113 / 0.0139 / 0.0126, mean **0.0126** -- the number D050 must be
compared against for the audit's own switch-decision criterion (score **and** loop gain not lower).

**Inside the registered prediction range** (53.809 vs 53.9, range [53.4, 54.4]). Notably close to D047's
own result (53.939, DINOv3-L + prog16, same schedule): two different H0/loss-level fixes, on different
encoders, land within 0.13 of each other -- worth watching once D050 (DINOv3-L + val_like, the third
combination on this schedule) lands, to see whether this is a genuine shared ceiling or coincidence.

**Does not reopen the shipped recipe by itself.** Closes the "matching control" gap the audit identified;
D050 (same day) is the paired comparison this entry exists to support.

## D050 — DINOv3-L/16 val_like H0 + the final recipe: fails the audit's own switch criterion (2026-11-21)

Requested by the research-wave audit (PR #33): the likely final model's own cell -- DINOv3-L/16
(D046/D047, Train-only H0) combined with D042's val_like H0 fix, never tested together. Stage-1 gate
passed (still-missed 36/207, well under the kill threshold of 60; false-road cost 98/231 = 42.4%,
higher than DINOv2's 36.2% but not itself a kill criterion). Paired against D049 (same config, same
schedule, DINOv2 + val_like H0).

**One real bug found and fixed along the way:** `scripts/train_h0_val_like_fold.py`'s baseline-bundling
step called `dinov2.save_baseline` directly, which unconditionally stamps DINOv2's own PREPROCESS string
regardless of the active encoder -- a third instance of the T8 encoder-redirect gap (after D046's
`frozen_encode` and D048's `eval_long_k.py`). Caught the hard way: the first eval attempt crashed loudly
with a preprocess mismatch inside `side_v3l.load_baseline` (a safe failure -- the training checkpoints
were unaffected, only the bundled baseline artifact needed rebuilding). Fixed by building the tensors/
metadata generically from whichever module `ae` resolves to; new test
(`tests/test_train_h0_val_like_fold.py`) confirms the metadata follows `ae`, not `dinov2`, directly.

Prediction registered first (`experiments/D050_v3l_val_like_e60s33.md`): score 54.7 (range [54.0, 55.4]),
reasoning from D049's own result plus D046's measured encoder-level gain (+0.832), with explicit note
that the audit's real decision criterion is score **and** loop gain (G), not score alone.

**Measured 2026-11-21 (jobs 8846593-95 train, 8867439-41 eval, after the baseline rebuild;
`$TEAM/runs/{v2s_w4_rgb_enrich_color_e60s33_val_like_v3l_s1{1,2,3},eval_w4_rgb_enrich_color_e60s33_val_like_v3l_s1{1,2,3}}/`):**

| seed | A(0) | A(1) | A(2) | A(4) | A(6) | A(8) | official score |
|---|---:|---:|---:|---:|---:|---:|---:|
| s11 | 0.5164 | 0.5341 | 0.5405 | 0.5432 | 0.5395 | 0.5352 | 54.015 |
| s12 | 0.5164 | 0.5299 | 0.5364 | 0.5391 | 0.5346 | 0.5306 | 53.627 |
| s13 | 0.5164 | 0.5325 | 0.5386 | 0.5381 | 0.5344 | 0.5307 | 53.635 |
| **mean** | 0.5164 | 0.5321 | 0.5385 | **0.5401** | 0.5362 | 0.5322 | **53.759** |

A(0) is bit-identical across all three seeds and matches this entry's own measured val_like H0 dev_A
exactly (0.5164, Stage 1). Each seed's `report.json` carries its own matching checkpoint/train_run, the
new corrected baseline path, `v2_options` exactly matching the recipe, `git_dirty: False` -- no wiring
mismatch. Own spread (score) 0.389.

**Falls below the registered prediction range** (53.759 vs predicted 54.7, range [54.0, 55.4]) -- the
"what would count against this" scenario registered in the prediction: *"a score at or below D049's own
result would mean the DINOv3-L encoder gain does not survive once val_like H0 is already providing most
of the recall benefit."* That is what happened:

| | D049 (DINOv2 + val_like) | D050 (DINOv3-L + val_like) | paired delta |
|---|---:|---:|---:|
| s11 score | 53.725 | 54.015 | +0.290 |
| s12 score | 53.771 | 53.627 | -0.144 |
| s13 score | 53.932 | 53.635 | -0.297 |
| **mean score** | **53.809** | **53.759** | **-0.050** |
| loop gain G (A4-A1), s11/s12/s13 | 0.0113 / 0.0139 / 0.0126 | 0.0091 / 0.0092 / 0.0057 | lower on 3/3 |

**Fails the audit's own switch criterion on both counts.** Only 1 of 3 seeds beats the paired D049
control on score (s11 only); the loop gain G is lower on every seed (mean 0.0080 vs D049's 0.0126).
Per the audit's own decision rule ("switch only if 3/3 seeds beat the paired cell and loop gain is not
lower"), this cell does not support switching encoders when val_like H0 is already in the recipe.

**Reading, consistent with the Stage-1 gate's own caveat:** val_like H0 and the DINOv3-L encoder gain
both work by improving recall on the same underlying weakness (dev-rural tiles the Train-only head
missed) -- val_like does it by adding real other-region training data, DINOv3-L does it by producing
richer features from the same (Train-only) data. Once val_like H0 is already supplying most of the
recall benefit, the additional encoder-level improvement has less left to contribute, and its own cost
(higher false-road rate, 42.4% vs 36.2%, Stage-1) is not offset by a clear quality gain here. This
contrasts with D046/D047, where DINOv3-L clearly won paired against the Train-only H0 baseline -- the
gain there is largely redundant with, not additive to, val_like H0's own fix.

**Does not reopen D046/D047's own results** (those remain the best encoder-level and loss-shaping
results on record respectively, each independently verified). **Does** answer the audit's own open
question directly: for the specific combination the owner is most likely to ship (val_like H0 + the
final recipe), DINOv3-L does not clear its own switch bar. The decision is the owner's; this entry
reports the number the decision rule asks for.

## D051 — DINOv3-L/16: val_like H0 + prog16 together fails to beat prog16 alone (2026-11-23)

Requested directly by Philipp's 21 Nov hand-off (request 1): the "likely final model," DINOv3-L +
val_like H0 + prog16 together, at the final schedule. D050 had only tested val_like H0 without prog16
(failed the switch criterion there too); this entry adds prog16 on top, reusing D050's already-built
val_like H0 and bundled baseline (no new H0 training).

Prediction registered first (`experiments/D051_v3l_val_like_prog16.md`): score 54.2 (range
[53.7, 54.8]), reasoning from two single-lever deltas measured on DINOv3-L (val_like +0.480, prog16
+0.660, naive-additive estimate ~54.42), with an explicit flag that the matching DINOv2 three-way
control does not exist yet and that D050's own result already warned against assuming stacking.

**Measured 2026-11-23 (jobs 8889499-501 train, 8896439-41 eval;
`$TEAM/runs/{v2s_w5g_prog16_val_like_v3l_s1{1,2,3},eval_w5g_prog16_val_like_v3l_s1{1,2,3}}/`):**

| seed | A(0) | A(1) | A(2) | A(4) | A(6) | A(8) | official score |
|---|---:|---:|---:|---:|---:|---:|---:|
| s11 | 0.5164 | 0.5377 | 0.5444 | 0.5483 | 0.5483 | 0.5479 | 54.463 |
| s12 | 0.5164 | 0.5297 | 0.5367 | 0.5364 | 0.5368 | 0.5369 | 53.486 |
| s13 | 0.5164 | 0.5351 | 0.5392 | 0.5418 | 0.5440 | 0.5441 | 53.934 |
| **mean** | 0.5164 | 0.5342 | 0.5401 | **0.5422** | 0.5430 | 0.5429 | **53.961** |

A(0) is bit-identical across all three seeds and matches D050's own measured val_like dev_A exactly
(0.5164). Each seed's `report.json` carries its own matching checkpoint/train_run, the correct baseline,
`v2_options` exactly matching the recipe, `git_dirty: False` -- no wiring mismatch. Own spread (score)
0.976.

**Inside the registered prediction range** (53.961 vs 54.2, [53.7, 54.8]) but at the low end, and the
comparison that actually matters -- against D047 (DINOv3-L + prog16 alone, no val_like) -- is a wash,
not a gain:

| | D047 (prog16 alone) | D051 (+ val_like H0) | paired delta |
|---|---:|---:|---:|
| s11 score | 53.647 | 54.463 | +0.816 |
| s12 score | 53.980 | 53.486 | -0.494 |
| s13 score | 54.190 | 53.934 | -0.255 |
| **mean score** | **53.939** | **53.961** | **+0.022** |
| loop gain G (A4-A1), s11/s12/s13 | 0.0137 / 0.0202 / 0.0229 | 0.0106 / 0.0067 / 0.0068 | lower on 3/3 |

**Verdict: val_like H0 does not reliably help once prog16 is already in the recipe, and may mildly
hurt.** Mean score delta (+0.022) is an order of magnitude smaller than the own-spread noise (0.976) and
has mixed sign across seeds (only 1 of 3 improves) -- not a confirmed gain by this project's own
sign-consistency standard. Loop gain is lower on every seed, the same pattern D050 showed without
prog16. This is now the third measurement on this track (D050, D051) in which val_like H0 fails to add
value once a DINOv3-L-side improvement (richer features alone in D050, richer features + prog16 here)
is already present -- consistent, not a one-off.

**Practical reading for the "likely final model" question:** the evidence so far points toward
**DINOv3-L + prog16 without val_like H0** (D047, 53.939, the best clean result on record, no extra H0
training/bundling/licence-disclosure overhead) rather than the three-way combination Philipp's hand-off
hypothesized. val_like H0 remains a real, useful fix *on DINOv2* (D042/D044/D049) where there is no
competing encoder-level recall improvement to overlap with -- the overlap specifically appears once
DINOv3-L's own richer features are already addressing the same dev-rural recall weakness.

**Does not decide the final recipe** (owner's call) and does not reopen D047's own result. **Open gap
still standing from D051's own registered prediction:** the matching DINOv2 three-way control
(val_like + prog16, no encoder change) has still never been run, so the audit's own switch criterion
cannot yet be checked for the *best* available cell on each encoder (DINOv2+val_like+prog16 vs
DINOv3-L+prog16) -- only for the specific three-way DINOv3-L cell tested here.

## D052 — KL-135 on DINOv3-L/16: the cv5_v1 CV heads and all-data H0 head (2026-11-23)

D051 shifted the "likely final model" toward **DINOv3-L + prog16, without val_like H0** (D047, 53.939) --
reopening KL-135 for this encoder specifically. D045 closed KL-135 for DINOv2 by building one all-data H0
head (`cv5_v1_all`) on top of the 15 existing `cv5_v1_x*` CV heads (job 8473232, D033); that entry's own
"sequencing caveat" flagged exactly this follow-through as still needed if DINOv3-L ships. None of the 15
CV heads existed yet for DINOv3-L -- only the cheaper `id64` 2-fold heads (T8/D041) and `val_like_fold0/1`
(D050). User's explicit choice: rebuild the full `cv5_v1` scheme on DINOv3-L (matching D033's own design),
not the cheaper shortcut.

**A fourth instance of the encoder-redirect gap found and fixed, before running (not after a failure this
time -- caught by inspection while scoping this entry):** `scripts/train_h0.py:all_data_head` bundled its
baseline via `dinov2.save_baseline(baseline_path, ...)` directly -- exactly the bug class D050 found and
fixed in `scripts/train_h0_val_like_fold.py` (`roadseg/encoders/side_v3l.py`'s own docstring names this
exact pitfall: `dinov2.save_baseline` hardcodes patch=14 and DINOv2's `PREPROCESS` string regardless of
what's passed in). D045 itself used this same buggy call path, harmlessly, because it ran on DINOv2 where
the hardcoded string happens to be correct; on a redirected encoder it would have produced a baseline file
whose own `load_baseline`'s preprocess check fails loudly (not silent corruption, but still broken on first
use). Fixed the same way as D050: build the tensors/metadata from `ae`'s own attributes and call
`save_file` directly, no longer importing `dinov2` at all in this script. Updated the existing
`test_all_data_mode_trains_one_head_on_every_tile_no_exclusion` (`tests/test_cv_heads.py`) to read the
written file back off disk instead of mocking `dinov2.save_baseline`, and assert `meta["preprocess"] ==
ae.PREPROCESS` (not dinov2's own). Full gate green (`SUITE_OK`, job 8900163) before running anything.
**Noted, not fixed (out of this entry's scope, unused by these jobs):** `scripts/screen.py:build_cv_baseline`
has the identical pattern (`dinov2.save_baseline` called directly) -- used for eval-time per-fold CV
baselines, not for training; flagged for whoever next touches DINOv3-L eval-baseline bundling.

Two new qsub wrappers (mirroring D050's v3l-variant pattern, since `train_h0_cv.qsub`/`train_h0_cv_all.qsub`
hardcode the DINOv2 weights dir in their own post-run verification): `scripts/qsub/train_h0_cv_v3l.qsub`,
`scripts/qsub/train_h0_cv_all_v3l.qsub`. No other code changes -- `splits/cv5_v1.json` is pure tile
geography, confirmed encoder-independent, reused as-is.

**Measured 2026-11-23 (job 8900374, 15 heads; job 8901763, all-data head; commit 9fb3c3d, both dirty --
`scripts/train_h0.py`/`tests/test_cv_heads.py` uncommitted at run time, committed alongside this entry):**

| job | GPU-h | peak host RAM | peak CUDA | wallclock |
|---|---:|---:|---:|---:|
| 15 heads (8900374) | 1.478 | 38.2 GiB | 0.41 GiB | 1h29m |
| all-data (8901763) | 0.233 | 49.1 GiB | 0.40 GiB | 14m |

**Memory note, worth flagging for future reruns:** the 6-core/48 GiB allocation (scaled from D033's own
measured 30.0 GiB DINOv2 peak by the channel ratio, estimated ~40 GiB) covered the 15-head job's
`peak_host_gib` (38.2 GiB) comfortably, but the all-data job's own peak (49.1 GiB) **exceeded** the 48 GiB
allocation outright -- `maxvmem` from `qacct` read 59.8 GiB. Both jobs still exited 0 (SCC did not kill
either), so this is not yet a hard failure, but the margin assumed in the plan was wrong in the all-data
job's case; a future rerun on a busier node could OOM. Revisit: bump the all-data wrapper's allocation
(e.g. 8 cores / 64 GiB) before the next time `train_h0_cv_all_v3l.qsub` runs, rather than relying on this
one success.

**15 CV heads, per-fold out-of-fold `A` (single-exclusion heads `x0`-`x4`; `metrics.heads.<tag>.oof`):**

| fold | 0 | 1 | 2 | 3 | 4 |
|---|---:|---:|---:|---:|---:|
| oof A | 0.5657 | 0.5145 | 0.5409 | 0.5490 | 0.5503 |

Mean 0.5441 (DINOv2's own D033 single-exclusion mean, for reference, was not re-derived here -- this
table's purpose is confirming the DINOv3-L heads trained and scored sanely, not a head-to-head encoder
comparison; that question is D046-D051's track, not this one).

**All-data head (`cv5_v1_all`, seed 35, descriptive only -- every dev tile is inside this head's own
training set, D045's own caveat applies identically here):**

| | value |
|---|---:|
| dev_A (descriptive only) | 0.7299 |
| recall on the 207 fully-missed dev road tiles (descriptive only) | 92.8% (n=207) |
| false-road cost on the 231 correctly-empty dev tiles (descriptive only) | 73/231 (31.6%) |

Baseline metadata confirmed correct on disk (`baseline_h0_cv5_v1_all.safetensors`): `preprocess ==
resize1024_bilinear_aa_imagenet_bf16_fp16_patch16` (side_v3l's own string, not DINOv2's), `patch == 16`,
`vit_name == vit_large_patch16_dinov3.lvd1689m` -- the exact fix above verified on the real artifact, not
just the test.

**Closes KL-135's DINOv3-L gap.** Both encoders now have a complete `cv5_v1` CV scheme and an all-data
head. Does not decide the final recipe or encoder -- that remains D046-D051's open question (DINOv3-L +
prog16 without val_like H0 is the current leading candidate). **Revisit:** once the final
recipe/encoder/schedule is decided by the team, re-run `all_data_head` one more time if anything about the
training recipe itself (not just the encoder) changes between now and the actual hand-in -- this entry's
all-data head is specific to the `cv5_v1` fold scheme and today's DINOv3-L cache, not to any particular
refiner training recipe.

## D053 — DINOv3-L/16: LR 5e-4 + interior-hole loss on top of prog16, new best clean result (2026-11-24)

Philipp's 21 Nov hand-off, request 2: `w6_lr5e4_hole2` (`scripts/screen.py`, PR #35) -- the two best DINOv2
w6 add-ons combined, on the DINOv3-L base. Re-derived both DINOv2-alone deltas directly from
`eval_dev/report.json` before predicting (matches Philipp's own numbers closely): LR 5e-4 alone +0.097
(2 seeds, `v2s_w6_lr5e4_s1{1,2}` vs the `w5g_prog16` DINOv2 reference 52.594), interior-hole loss alone
+0.402 (2 seeds, `v2s_w6_hole2_s1{1,2}`). No new code -- the arm already existed on `main`; the one new
file is `scripts/make_v3l_lr5e4_hole2_config.py` (mirrors `make_v3l_prog16_config.py`'s own pattern, same
reasoning: the encoder swap is a pure `ROADSEG_ENCODER_MODULE` redirect, not a config key). Train-only H0
(no `fold_heads` override), same baseline as D046/D047's plain v3l runs -- matches how Philipp asked for
this one ("run it the same way as your v2s_w5g_prog16_v3l runs").

Prediction registered first (`experiments/D053_v3l_lr5e4_hole2.md`): score 54.35, range [53.9, 54.9],
centered a little below the naive fully-additive estimate (53.939 + 0.097 + 0.402 ~= 54.44) -- both
DINOv2 deltas are only 2-seed measurements, this stacks three things at once (prog16 is already in the
`final()` base, plus these two) with no DINOv2 measurement of the full combination, and cross-encoder
transfer has been genuinely mixed on this track before (val_like failed twice, D050/D051; prog16 itself
transferred cleanly, D047). Reasoned the two new levers here (an LR change, an interior-pixel loss term)
are mechanistically unrelated to DINOv3-L's own channel/resolution differences, closer to D047's clean-
transfer case than D050's overlapping-mechanism case.

**Measured 2026-11-24 (jobs 8909666-668 train, 8916559-561 eval;
`$TEAM/runs/{v2s_w6_lr5e4_hole2_v3l_s1{1,2,3},eval_w6_lr5e4_hole2_v3l_s1{1,2,3}}/`):**

| seed | A(0) | A(1) | A(2) | A(4) | A(6) | A(8) | official score |
|---|---:|---:|---:|---:|---:|---:|---:|
| 11 | 0.4883 | 0.5274 | 0.5415 | 0.5452 | 0.5454 | 0.5452 | 54.033 |
| 12 | 0.4883 | 0.5272 | 0.5427 | 0.5473 | 0.5473 | 0.5466 | 54.158 |
| 13 | 0.4883 | 0.5289 | 0.5434 | 0.5489 | 0.5492 | 0.5480 | 54.320 |
| **mean** | 0.4883 | 0.5278 | 0.5425 | **0.5471** | 0.5473 | 0.5466 | **54.170** |

| Quantity | Predicted | Measured | In range? |
|---|---:|---:|---|
| Official score | 54.35 [53.9, 54.9] | 54.170 | **Yes, lower half of range** |

**Against D047 (prog16 alone):** paired by seed (D047's own per-seed scores 53.647/53.980/54.190, not its
pooled mean -- **corrected 27 Nov**, this entry originally compared each seed against D047's mean instead
of its matching seed, same error D054/D059 had; thanks to Philipp for catching it), +0.386 / +0.178 /
+0.130 -- positive on **3/3 seeds**, mean **+0.231** (unchanged -- the mean is the same either way, only
the per-seed values and spread were wrong), a real sign-consistent gain, not just inside the predicted
range by chance. Loop gain
G = A4-A1 (0.0178/0.0201/0.0200, mean 0.0193) is essentially unchanged from D047's own (0.0137/0.0202/
0.0229, mean 0.0189) -- not the lower-on-every-seed pattern D050/D051 showed when val_like H0 was stacked
on. Score holds cleanly K4-K8 (0.5471 -> 0.5466), same as D047's own behaviour -- the K8 decay prog16
targets is unaffected by adding these two levers.

**Verdict: the two DINOv2-measured add-ons transfer to DINOv3-L with only mild attenuation (+0.231 of a
naive +0.499 estimate) and no loop-gain cost.** New best clean (non-val_like) result on this track: 54.170,
ahead of D047 (53.939) and D046 (53.279). Updates the "likely final model" reading again: the leading
clean candidate is now DINOv3-L + prog16 + LR 5e-4 + interior-hole loss, still without val_like H0 (which
has failed to add value on DINOv3-L in every measurement so far: D050, D051). Does not decide the final
recipe (owner's call).

**Not run here (Philipp's own "if you have GPU time" aside, request 2):** whether this combination stacks
further on top of val_like H0 -- lower priority given val_like's consistent failure to help on DINOv3-L so
far, but worth checking once/if the team settles on this as the leading clean cell.

## D055 — corrections to D046/D047/D049-D051, per the team's 23 Nov review (2026-11-24)

Philipp's review (`team_shared/messages/2026-11-23_philipp_to_rocio.md`, Part C) found six issues in
entries above. Per their own convention ("we won't edit your entries"), this is a new entry, not an edit
to D046/D047/D049/D050/D051 themselves. Independently re-verified the two checkable-from-raw-data claims
before writing this up (not taken on faith): the control number (below) and the DINOv2 three-way control's
existence/mean, both confirmed exact from `eval_dev/report.json` directly.

1. **Control number was wrong.** D046/D047 (and `docs/TEAM_TODO.md`, `experiments/D046,D047,D049`) quote
   52.447 for the plain DINOv2 recipe. The three real runs (`v2s_w4_rgb_enrich_color_e60s33_s1{1,2,3}`)
   give 52.246 / 52.327 / 52.380, mean **52.317** (re-derived independently here, matches exactly).
   Consequences for anyone reading those entries: D047's "4.5x" framing becomes about 2.4x; the DINOv3-L
   encoder gain (D046 vs this corrected control) becomes **+0.961**, not +0.832.
2. **D051's "the DINOv2 three-way control was never run" is wrong.** `v2s_w6b_vl_prog16_hole2_s1{1,2,3}`
   exists (DINOv2 + val_like + prog16 + hole loss + grad-norm logging): re-derived mean **53.766**
   (53.889/53.582/53.826, matches exactly) against D049's 53.809 (val_like alone, no prog16) -- val_like
   and prog16 do not stack on DINOv2 either. **The stacking failure is therefore not DINOv3-L-specific**,
   a materially different reading than D050/D051 implied on their own.
3. **Wrong noise yardstick in D051.** D051 compared the mean difference (+0.022) against one arm's own
   max-min spread (0.976) -- not the right comparison. The correct yardstick is the standard error of the
   difference: D051-D047 is 0.022 +/- 0.324 (Welch SE); D050-D049 is -0.050 +/- 0.143. **Neither is
   resolvable at this sample size** -- D051's "may mildly hurt" framing is not supported by this SE.
4. **Loop gain (G=A4-A1) confounds H0 quality with the loop's own behaviour.** The team's domain reviewer
   found corr(A0, G) = -0.79 over 8 arms -- G mostly reads out which H0 a run started from, not something
   independent of it. D039's own "lower on 3/3 seeds" comparison was designed for comparing arms that
   share one H0; applying it across a val_like-vs-Train-only H0 change (D050/D051's "G lower on 3/3"
   framing) is expected mechanically from the H0 difference alone and is **not, by itself, evidence
   against val_like** the way D050/D051 presented it.
5. **"Rising K8" / "later peak" wording (D047/D048) is overstated.** The team's domain reviewer finds
   prog16's K-curve-flattening effect replicates across all four bases measured so far, not something
   specific to the framing used in those entries -- a wording correction, not a numeric one.
6. **KL-148 is resolved, not an open regression.** Philipp's side identified the cause as CPU-type
   dependence (enriched-RGB floats differing by CPU kernel), not a code regression: the pinned signature
   matches at all 8 commits on a Broadwell host (jobs 8898410, 8898802) and fails on Ivy Bridge (job
   8898677) and AVX-512 hosts. A test fix and the `docs/KNOWN_LIMITATIONS.md` row update are in progress
   on their side -- not re-verified independently here (would need access to specific CPU architectures
   this session doesn't have), reported as received.

**No action taken on D046-D051's own text** (their numbers stay as originally written, per the
no-edit convention) -- anyone citing them should read this entry alongside the originals, especially for
point 1 (the corrected control number) and point 2 (the three-way-control existence, which changes D051's
own "open gap" framing from "never measured" to "measured, same null result on both encoders").

## D054 — DINOv3-L/16: interior-hole loss alone is a wash, reversing the DINOv2-derived intuition (2026-11-25)

Owner decision (24 Nov, `team_shared/messages/2026-11-23_philipp_to_rocio.md`): D053 changed two things
against D047 at once (LR 5e-4 and the interior-hole loss) and can't say which one helped; the final CV
recipe is chosen from three DINOv3-L cells against D047 (53.939): prog16 alone, +hole (this entry), +hole
+lr5e4 (D053, 54.170). This entry isolates the hole loss.

Prediction registered first (`experiments/D054_v3l_hole2.md`): score 54.05, range [53.9, 54.3], reasoning
that the hole loss (DINOv2-alone delta +0.402) is the larger of the two DINOv2-measured levers (LR
5e-4 alone: +0.097), so it should account for most of D053's combined +0.231.

**Measured 2026-11-24/25 (jobs 8928612-614 train, 8935774-776 eval;
`$TEAM/runs/{v2s_w6_hole2_v3l_s1{1,2,3},eval_w6_hole2_v3l_s1{1,2,3}}/`):**

| seed | A(0) | A(1) | A(2) | A(4) | A(6) | A(8) | official score |
|---|---:|---:|---:|---:|---:|---:|---:|
| 11 | 0.4883 | 0.5256 | 0.5382 | 0.5428 | 0.5424 | 0.5413 | 53.768 |
| 12 | 0.4883 | 0.5275 | 0.5391 | 0.5418 | 0.5427 | 0.5429 | 53.799 |
| 13 | 0.4883 | 0.5268 | 0.5390 | 0.5452 | 0.5457 | 0.5459 | 53.959 |
| **mean** | 0.4883 | 0.5266 | 0.5388 | **0.5433** | 0.5436 | 0.5434 | **53.842** |

| Quantity | Predicted | Measured | In range? |
|---|---:|---:|---|
| Official score | 54.05 [53.9, 54.3] | 53.842 | **No -- below the predicted range** |

**Against D047** (paired against D047's own per-seed scores 53.647/53.980/54.190, not its pooled mean --
**corrected 27 Nov**, this entry originally paired against the mean; same fix as D053/D059, caught by
Philipp): **+0.121 / -0.181 / -0.231** -- negative on **2/3 seeds** (unchanged conclusion; the specific
per-seed values were wrong, the sign pattern and mean -0.097 were not). The hole loss alone is a wash on
DINOv3-L, not the clear positive lever it is on DINOv2 (+0.402 alone there). Loop gain G=A4-A1
(0.0172/0.0143/0.0184, mean 0.0166) sits close to D047's own (0.0137/0.0202/0.0229, mean 0.0189) -- no
clear pattern.

**Verdict: this reverses the DINOv2-derived intuition the hand-off was built on.** Since D053 (hole+lr5e4
together) gave +0.231 on 3/3 seeds while this entry (hole alone) is a wash, **LR 5e-4 -- not the hole
loss -- is the lever doing the work on DINOv3-L**, the opposite ranking from DINOv2 (hole +0.402 alone vs
LR +0.097 alone). The three-cell comparison the team asked for now reads: D047 (53.939, prog16 alone) ~
D054 (53.842, +hole, a wash) < D053 (54.170, +hole+lr5e4, the only cell with a real 3/3-seed gain).

**Practical recommendation for the final CV recipe: DINOv3-L + prog16 + LR 5e-4 + interior-hole loss**
(D053's exact recipe) -- it remains the best measured cell, though this entry shows the hole loss is not
independently earning its keep the way the DINOv2 evidence suggested; whether the hole loss does any
positive work *inside* the combination (vs. LR 5e-4 alone already capturing the full gain) is not
resolved by the three cells requested here -- would need a fourth cell (LR 5e-4 alone, no hole loss) to
settle, not run in this entry since it was not part of the requested comparison.

## D056 — H4: per-tile feature standardisation is a real K0 win on DINOv3-L (2026-11-25)

`docs/H0_ENCODER_TASKS.md` H4 (rank 4, previously UNVERIFIED): InstanceNorm2d (affine=False) ahead of
`H0Head`'s first conv, removing each tile's own per-channel offset -- the IBN-Net-style fix for
appearance shift. New `H0HeadStd` class (`roadseg/encoders/dinov2.py`), wired as a `"std"` variant in
`scripts/train_h0_w2.py` (same `head=` override mechanism as the existing `"bighead"` variant). Found and
fixed a sixth instance of this track's encoder-redirect bug in the same file (`train_h0_w2.py` imported
`roadseg.active_encoder` directly, bypassing `ROADSEG_ENCODER_MODULE` -- would have silently run every
variant, including this one, on DINOv2 features regardless of what was requested).

This is a cheap K0-only diagnostic (`scripts/train_h0_w2.py`, D036's harness): a head trained on Train,
scored on dev at K0, no refiner training involved. Not pre-registered with a numeric prediction (same
precedent as other W2-harness screens -- D036 itself establishes the base-first, spread-as-noise-floor
protocol rather than a point prediction).

**Measured 2026-11-25 (jobs 8937806 `base`, 8937807 `std`, on DINOv3-L/16;
`$TEAM/runs/analysis_2026-11-09_rrquiroz_w2_h0_side_v3l/`):**

| variant | s11 | s12 | s13 | mean | own spread |
|---|---:|---:|---:|---:|---:|
| base | 0.4843 | 0.4847 | 0.4828 | 0.4839 | 0.0019 |
| std | 0.4939 | 0.4961 | 0.4915 | 0.4938 | 0.0046 |
| **delta (std - base)** | **+0.0096** | **+0.0114** | **+0.0087** | **+0.0099** | - |

Positive on **3/3 seeds**; even the smallest per-seed delta (+0.0087) clears `base`'s own spread (0.0019)
by more than 4x -- a real, sign-consistent effect by this project's own standard (D035/D041), not noise.

**Caveats, same as every other W2-harness result:** this measures the first-guess head's own K0 quality in
isolation, not a trained refiner -- unlike D046-D054 (full refiner training + K-curve), this does not yet
show whether a stronger K0 translates into a better full loop (K4, K8, official score), or whether the
same effect holds once the head is actually bundled as a baseline and fed into refiner training (train/eval
y0 mismatch is exactly the kind of thing D038/KL-132 already warned this track about). The risk flagged in
the task doc (losing the tile-level road prior, more false road on correctly-empty tiles) was not measured
here -- only overall dev_A, not the recall/false-road breakdown `scripts/train_h0.py`'s diagnostic helpers
report for the production all-data head.

**Verdict: a real, cheap win on the metric measured, but not yet validated as a production change.** Before
adopting `H0HeadStd` for the shipped H0 (Train-only or all-data): (1) the recall/false-road breakdown
(mirrors D052's own descriptive numbers), (2) a full refiner-training run with a `std`-trained baseline to
confirm the K0 gain survives into the loop's own K4/K8 score, not just an isolated head comparison. Neither
done here -- this entry closes H4's "UNVERIFIED" status with a positive first signal, not a shipping
recommendation.

**Not yet run:** the equivalent `base`/`std` pair on DINOv2 (H4 was originally scoped there; this entry
tested DINOv3-L first since that is the team's current leading encoder).

## D057 — Long K-sweep on D053: the current best recipe decays gently too, no collapse by K16 (2026-11-25)

D047's own long-K behaviour (K0-16) was characterised in D048, but D053 (the actual best measured cell,
prog16+hole+lr5e4, 54.170) never had its own sweep -- the standard 5-point curve (K0,1,2,4,6,8) only
showed it holding flat through K8. Closes that gap before relying on D053 for anything past K8 (e.g. the
final hand-in's own K choice).

No retrain needed: D053's checkpoints already exist (jobs 8909666-668). The only wiring gap was a path
convention mismatch -- `scripts/eval_long_k.py` requires `<run>/eval_dev/report.json` nested one level
down, but D053's own eval jobs wrote a flat `report.json` at the run dir's top level (a different,
equally valid convention D046/D047's jobs didn't use). Fixed by copying the existing flat `report.json`
into a new `eval_dev/` subdirectory per seed (not a re-evaluation -- the file's own `ordinary[K]` values,
used only for the sweep's bit-identity guard, are unchanged either way).

**Measured 2026-11-25 (jobs 8940008/8940011/8940014, seeds 11/12/13; guard check: A at K=0,1,2,4,8 matches
`eval_w6_lr5e4_hole2_v3l_s*/report.json` exactly, confirming the sweep scores the same model):**

| seed | peak K | peak A | A(12) | peak->12 delta | A(16) | peak->16 delta | holes<=16px at peak | holes<=16px at K16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| s11 | 7 | 0.5454 | 0.5437 | -0.0017 | 0.5416 | -0.0038 | 60,409 | 105,020 |
| s12 | 4 | 0.5473 | 0.5429 | -0.0044 | 0.5385 | -0.0088 | 63,972 | 248,902 |
| s13 | 5 | 0.5493 | 0.5451 | -0.0042 | 0.5424 | -0.0069 | 58,425 | 131,493 |

**No collapse through K12 or K16 on any seed** -- same gentle-decay pattern D048 found for D047, not a
different (better or worse) shape. Peak-to-K16 decay (mean -0.0065) is the same order of magnitude as
D047's own (mean -0.0058, D048) -- the hole loss and LR change neither fix nor worsen the underlying
pinhole-driven decay mechanism documented throughout this project; they only shift the K4-K8 operating
point's absolute score upward. At K12 specifically, every seed is still comfortably above A(4) and far
above A(0)/A(1) -- the recipe remains clearly useful at that depth, just past its own per-seed peak (which
lands at K4, K5, or K7 depending on seed, same seed-dependent-peak pattern D048 documented for D047).

**One seed-level anomaly worth flagging:** s12's hole count grows 3.9x from peak to K16 (63,972 ->
248,902), markedly more than s11 (1.7x) or s13 (2.25x), or any of D047's own three seeds (1.8-2.6x in
D048). Its A score decay (-0.0088) is still only modestly larger than the other two seeds', so this isn't
an A-score anomaly, just a notably larger hole-growth rate for the same quality cost -- not investigated
further here (would need a per-tile breakdown to say why).

**Closes the long-K gap flagged for D053.** Confirms the current best recipe is safe to rely on through at
least K12 (and reasonably through K16) without a hidden collapse -- relevant for the final hand-in's own K
choice and for the 5-fold CV discussion (separate, still open with Philipp). Does not change D053's own
K4-level result or verdict (54.170, best on record).

## D058 — D056's H4 head in the full loop: fails Philipp's freeze-plan bar, D053 stays Train-only (2026-11-25/26)

Philipp's 25 Nov freeze-plan request (`team_shared/messages/2026-11-25b_philipp_to_rocio.md`, item 3):
validate D056's `H0HeadStd` (InstanceNorm2d-ahead-of-conv, a real K0 win: +0.0099 mean dev A, D056) through
an actual refiner-training run, not just the K0-only diagnostic. Bar, per the freeze plan: adopted only if
the paired difference against D053 exceeds 2 SE, 3/3 seeds.

**A real bug caught before training anything, not a design afterthought:** the original `H0HeadStd`
(InstanceNorm2d as a new `nn.Sequential` item ahead of `H0Head`'s conv stack) shifted every later layer's
state_dict key index, making it byte-incompatible with `H0Head`. Worse, every loader that reads a fold-head
or baseline file (`train_refiner.py`'s `_frozen_head`/`dev_validator`, `side_v3l.py`'s `load_baseline`,
`dinov2.py`'s `load_baseline_file`) hardcodes `H0Head(...)` construction -- so even with compatible keys,
the loaded object would have silently run as a plain `H0Head` (skipping the normalisation entirely) with
**no error at all**. Fixed by redesigning `H0HeadStd` as a forward-only subclass of `H0Head`: InstanceNorm
(affine=False, no learnable parameters) applied functionally in `forward`, never registered as a submodule,
so its `state_dict()` is byte-identical to `H0Head`'s. Added a `head_class` metadata field so the three
loading sites can tell which class to instantiate (absent/"plain" for every file predating this fix,
behaviour-preserving; "std" for `scripts/train_h0_std.py`'s files). New tests cover both the save/load
round-trip (`test_encoder.py`) and the fold-head metadata selection (`test_cv_heads.py`).

**New `scripts/train_h0_std.py`** reproduces `scripts/train_h0.py`'s id64 trio (`full`/`fold0`/`fold1`) with
`H0HeadStd` under new `std_*` tags, bundled as `baseline_h0_std.safetensors` -- never touching the
production `h0_fold0`/`h0_fold1`/`baseline_h0_v1` files (D036). `scripts/make_v3l_lr5e4_hole2_std_config.py`
wires D053's exact recipe (`w6_lr5e4_hole2`) onto it via `fold_heads: std_fold` (same mechanism as the
val_like configs).

**H0 training measured 2026-11-25 (job 8947624; corrected design, the first attempt's output was stale and
discarded):**

| | value |
|---|---:|
| dev_A (full std head, K0) | 0.4908 |
| recall on the 207 missed tiles | 60.9% (n=207), mean road IoU 0.0286 |
| false-road cost on the 231 correctly-empty tiles | 76/231 (32.9%) |

(vs the production Train-only head: dev_A 0.4883; D052's all-data head false-road cost for reference,
73/231 (31.6%) -- the std head's false-road rate is slightly higher but the same order of magnitude, not
a qualitatively worse regime.)

**Refiner training measured 2026-11-25/26 (jobs 8952576-578 train, 8964062-064 eval;
`$TEAM/runs/{v2s_w6_lr5e4_hole2_std_s1{1,2,3},eval_w6_lr5e4_hole2_std_s1{1,2,3}}/`, baseline
`baseline_h0_std.safetensors`, `fold_heads: std_fold` confirmed in every `run.json`):**

| seed | A(0) | A(1) | A(2) | A(4) | A(6) | A(8) | official score |
|---|---:|---:|---:|---:|---:|---:|---:|
| 11 | 0.4908 | 0.5296 | 0.5465 | 0.5522 | 0.5505 | 0.5493 | 54.564 |
| 12 | 0.4908 | 0.5269 | 0.5420 | 0.5466 | 0.5473 | 0.5472 | 54.113 |
| 13 | 0.4908 | 0.5263 | 0.5401 | 0.5465 | 0.5470 | 0.5475 | 54.067 |
| **mean** | 0.4908 | 0.5276 | 0.5429 | **0.5484** | 0.5483 | 0.5480 | **54.248** |

**Against D053 (Train-only H0, same recipe otherwise):** paired by seed, **+0.532 / -0.045 / -0.253**,
positive on only **1/3 seeds**, mean **+0.078** (sample SE ~=0.235 over the 3 paired differences). This
is far short of the freeze plan's own bar (paired diff > 2 SE ~= 0.47) and the sign is not consistent --
**fails the adoption bar outright.** Loop gain G=A4-A1 (0.0226/0.0197/0.0202, mean 0.0208) is marginally
higher than D053's own (0.0193), but moot given the primary score comparison fails.

**Verdict: the H4 InstanceNorm head's real K0-only gain (D056) does not carry through to a win in the full
loop.** s11's large positive (+0.532) is the only seed the result would look like a win from alone -- the
other two seeds are small losses, consistent with this track's repeated pattern (D050, D051, D054) of a
first-guess-level fix not surviving contact with the trained refiner. **Per Philipp's own stated action**:
D053 (Train-only H0, no further normalisation) stays the recipe for the 5-fold CV; the 5 CV heads and the
all-data head should NOT be retrained as `std` -- reported back so that prep work is skipped, not run
speculatively ahead of this result.

## D059 — LR 5e-4 alone completes the decomposition: the combination helps, interaction unresolved at n=3 (2026-11-26, wording corrected 27 Nov)

Philipp's "still open from this morning" item, report-only (does not block the CV): `w6_lr5e4` (LR 5e-4
alone, no hole loss) on DINOv3-L, 3 seeds -- the other half of D053's decomposition. D054 already showed
the hole loss alone is a wash (53.842, -0.097 vs D047). This entry checks the remaining lever.

Prediction registered first (`experiments/D059_v3l_lr5e4.md`): score 54.0, range [53.85, 54.15], reasoning
that with the hole loss ruled out (D054), LR 5e-4 was the only remaining candidate for most of D053's gain.

**Measured 2026-11-26 (jobs 8965109-111 train, 8968800-802 eval;
`$TEAM/runs/{v2s_w6_lr5e4_v3l_s1{1,2,3},eval_w6_lr5e4_v3l_s1{1,2,3}}/`):**

| seed | A(0) | A(1) | A(2) | A(4) | A(6) | A(8) | official score |
|---|---:|---:|---:|---:|---:|---:|---:|
| 11 | 0.4883 | 0.5290 | 0.5417 | 0.5455 | 0.5453 | 0.5447 | 54.062 |
| 12 | 0.4883 | 0.5257 | 0.5389 | 0.5438 | 0.5443 | 0.5435 | 53.863 |
| 13 | 0.4883 | 0.5283 | 0.5414 | 0.5466 | 0.5469 | 0.5464 | 54.105 |
| **mean** | 0.4883 | 0.5277 | 0.5407 | **0.5453** | 0.5455 | 0.5449 | **54.010** |

| Quantity | Predicted | Measured | In range? |
|---|---:|---:|---|
| Official score | 54.0 [53.85, 54.15] | 54.010 | **Yes, squarely in range** |

**Correction, 27 Nov (caught by Philipp, cross-checked and confirmed):** this entry originally paired each
seed against D047's *pooled mean* (53.939) rather than D047's matching per-seed score
(53.647/53.980/54.190) -- the same error made in D053 and D054's own "vs D047" comparisons. The mean
deltas below are unchanged (mean-of-paired-deltas equals pooled-mean-difference either way), but the
per-seed values and the sign-consistency count were wrong and are fixed here.

**Against D047 (prog16 alone), correctly paired:** +0.415 / -0.117 / -0.085, mean **+0.071** -- positive
on only **1/3 seeds** (not 2/3 as originally reported), a small, not sign-consistent effect, well short
of D053's own +0.231.

**Against D053 (hole+lr5e4 combined):** paired by seed, +0.029 / -0.296 / -0.216, mean **-0.160** -- LR
5e-4 alone falls well short of the combined recipe. (This comparison used D053's actual per-seed values
already, not its mean, so it was correct in the original write-up.)

**What the decomposition actually supports (revised wording, 27 Nov -- the original "genuine synergy"
framing overclaimed):** hole-alone (D054) is -0.097 vs D047 (2/3 seeds negative); LR-alone (D059) is
+0.071 vs D047 (1/3 seeds positive, now corrected). Neither lever clearly helps alone. Philipp's own
interaction-term analysis (combined - lr_alone - hole_alone, each already a delta vs D047): per seed
-0.150 / +0.477 / +0.446, mean **+0.258**, SE **0.204** -- about 1.3 SE, with **one seed negative**.
Combined with Tony's KL-150 (same-seed rerun noise up to 0.63 on this scale), this is not a resolved
positive interaction at n=3. **The honest reading: the combination helps (D053 vs D047, 3/3 seeds, mean
+0.231, roughly 3 SE by the same Welch-style estimate D055 used elsewhere); neither lever clearly helps
alone; whether they interact (beyond additively) is not resolved at this sample size.** This replaces the
original "genuine synergy, not either lever alone" claim, which asserted more than the data support. The
naive-sum observation itself still holds and is still worth noting: hole-alone + LR-alone = -0.026, well
below D053's own +0.231 -- but "the sum undershoots the total" is consistent with everything from "no
real interaction, just n=3 noise in the individual-lever estimates" to "a real but imprecisely-measured
interaction," and this entry cannot distinguish those at 3 seeds.

**No change to the practical recommendation** (D053's full recipe, now frozen with Tversky on top per the
team's 26 Nov decision) -- this entry only settles the "why" question raised in D054, closing it with a
cleaner, more interesting answer than either single-lever story.

## D060 — Matched one-step control on the frozen recipe: the shipped model's K-stability is earned, not free (2026-11-26/27)

Philipp's 26 Nov request, taken up as the offered "most useful" task: a direct control on the model the
team is actually shipping (D053 + Tversky, `w9_tversky_lr5e4_hole2`, now the frozen recipe training in the
5-fold CV) for the report's central claim -- that looping adds genuine value. Mirrors D006's original
Control A: same recipe, trained allowed only one refinement step.

Prediction registered first (`experiments/D060_v3l_frozen_k1_control.md`), including a deliberate,
explicitly-flagged departure: `progress` (prog16) removed entirely, not just `step_weights`/`p_k6` --
`progress_loss` draws its own depth independent of `step_weights`, so leaving it active would still
expose the model to rollouts up to 16 steps deep during training (gradient-truncated, but still exposed),
defeating the point of a true "trained for one step only" control.

**Measured 2026-11-26/27 (jobs 8968951-953 train, 8970747-749 eval;
`$TEAM/runs/{v2s_w9_tversky_lr5e4_hole2_k1_v3l_s1{1,2,3},eval_w9_tversky_lr5e4_hole2_k1_v3l_s1{1,2,3}}/`):**

| seed | A(0) | A(1) | A(2) | A(4) | A(6) | A(8) | official score |
|---|---:|---:|---:|---:|---:|---:|---:|
| 11 | 0.4883 | 0.5302 | 0.4837 | 0.4203 | 0.4039 | 0.3951 | 45.446 |
| 12 | 0.4883 | 0.5316 | 0.4367 | 0.2656 | 0.2468 | 0.2348 | 35.182 |
| 13 | 0.4883 | 0.5320 | 0.4681 | 0.3855 | 0.3679 | 0.3523 | 43.046 |
| **mean** | 0.4883 | **0.5313** | 0.4628 | 0.3571 | 0.3395 | 0.3274 | **41.225** |

**The official score (41.225) is not directly comparable to D053's/the frozen recipe's own score (54.170
/ ~54.3 with Tversky)** -- the staff score formula itself evaluates every submission at K1/K2/K4/stress-K4
regardless of what it was trained for, so a model trained for K=1 only gets scored at K's it was never
prepared for by construction. That is not a fair "which model is better" comparison; it is the control
working as designed.

**The two comparisons that actually matter, both as predicted and both clean, 3/3 seeds:**

1. **This control's own A(1) (0.5313) vs the frozen recipe's own A(1) under multi-step training (0.5299):**
   nearly identical (+0.0010 to +0.0016 per seed, mean +0.0014) -- multi-step training does not
   meaningfully help or hurt single-step capability. Single-step performance looks saturated regardless of
   training regime.
2. **Frozen recipe's A(4) (0.5483) minus this control's A(1) (0.5313):** +0.0162 / +0.0167 / +0.0183, mean
   **+0.0171** -- positive and consistent on 3/3 seeds, squarely inside the registered range [0.010,
   0.032]. Looping adds real value beyond what single-step training (at the same capacity, same recipe)
   achieves alone.

**The most striking finding, not explicitly predicted in these terms: this control's quality *collapses*
past K=1, far more severely than any other recipe on this track's post-peak decay.** A(2) already drops
0.05-0.10 below A(1); by A(8), quality is 0.23-0.40 -- on s12, *below the untouched baseline* sigma(y0)
(A(0)=0.4883). Compare this to D048/D057's gentle, slow decay for prog16-trained recipes (peak-to-K16
deltas of -0.004 to -0.009 on the SAME 0-1 scale) -- this control loses ten to thirty times more quality,
and far faster (by K4, not K16). **The shipped recipe's own stability across K is not a free, generic
property of the architecture -- it is specifically earned by multi-step training (prog16's depth-16
exposure in particular).** A model that has never practiced continuing from its own output doesn't merely
fail to improve when pushed further; it actively destroys an already-reasonable K=1 answer, immediately.

**For the report's main claim:** this is a clean, direct demonstration that looping genuinely helps
(comparison 2) and that the gain is not just "a bigger/better-trained model would have scored this well at
K=1 anyway" (comparison 1 rules that out -- the K=1-trained control's own A(1) matches the frozen model's).
The collapse pattern is a bonus finding, not originally asked for, that strengthens the same story from a
different angle.

**Not run:** Control B (one-step with cap 16, removing the cap confound) -- D006's own "A first, B only if
A warrants it" sequencing; A's result here doesn't obviously require B to make the main point, but it
remains a cheap, natural follow-up if the report wants the cap confound closed too.

## D061 — Tversky loss adopted into the frozen recipe; the 5-fold CV keeps the sign (2026-11-26, CV check 2026-11-28)

**What:** the frozen recipe is D053 (DINOv3-L/16 @ 1024, prog16, interior-hole loss `interior_w` lam 2 r 2,
lr 5e-4) plus a Tversky term `{w 1.0, alpha 0.3, beta 0.7}` (`scripts/screen.py:W9_TVERSKY`).

**Why (dev, 1112 tiles, seeds 11-13, paired per seed against D053):**

| seed | D053 | + Tversky | delta |
|---|---:|---:|---:|
| 11 | 54.033 | 54.113 | +0.081 |
| 12 | 54.158 | 54.342 | +0.183 |
| 13 | 54.320 | 54.447 | +0.127 |
| mean | 54.170 | 54.301 | **+0.130 (SE 0.030)** |

Sources: `$TEAM/runs/eval_w6_lr5e4_hole2_v3l_s1X/report.json` and
`$TEAM/runs/v2s_w9_tversky_lr5e4_hole2_v3l_s1X/eval_dev/report.json`, `score`. K8 - K4 quality moves from
-0.0005 (D053) to +0.0011 (3/3 seeds >= 0).

**CV check (owner, 2026-11-26: run a no-Tversky CV control at low priority).** Same folds, seed 11 and
commit (`5651362`) for both arms: `cv5_w9_cv_prog16_lr5e4_hole2_tversky_r0..4` vs
`cv5_w8_cv_prog16_lr5e4_hole2_r0..4` (array 8966496), paired per fold on `epoch_log.json` `a_k4`:

| epoch | Tversky - no Tversky, folds r0..r4 | mean | SE |
|---|---|---:|---:|
| 21 | +0.0023 / +0.0061 / +0.0048 / +0.0089 / +0.0019 | +0.0048 | 0.0013 |
| 33 (shipped stop) | +0.0046 / -0.0006 / +0.0027 / +0.0002 / +0.0069 | +0.0028 | 0.0014 |
| 60 | +0.0116 / +0.0007 / +0.0021 / -0.0061 / +0.0057 | +0.0028 | 0.0029 |

The full staff score of the epoch-60 models (`eval_cv/report.json`) differs by +0.164 (SE 0.209), inside
noise. The gain is small but keeps its sign on held-out folds at the shipped epoch (about 2 SE in A_K4,
roughly +0.17 score points at the score's A_K4 + stress weights), so the adoption stands.

**Alternatives:** stop at D053 (no Tversky); Dice-style overlap losses (not run). **Reference:** Salehi et
al. 2017, Tversky loss for imbalanced segmentation (alpha < beta favours recall on thin structures).
**Revisit if:** a future recipe change makes the dev gain or the CV sign disappear; same-seed GPU
nondeterminism reaches 0.63 score (Tony's KL-150, branch `tony`, not yet on main), so single-run differences
below that are not evidence.

## D062 — Stop epoch of the final model: 33, an owner override of the paired one-SE rule's 21 (2026-11-27)

**What:** the final all-data model trains the D061 recipe on the 60-epoch cosine schedule and stops at
epoch 33 (`scripts/screen.py` arm `w10_final_tversky_e60s33`, tests `tests/test_final_arm.py`, PR #54).

**Why:** `scripts/cv_epoch.py` (D040 procedure) on the 5-fold CV of the frozen recipe
(`$TEAM/runs/screen/cv_epoch_w9_cv_prog16_lr5e4_hole2_tversky.json`, job 8993290) gives argmax epoch 36
(mean A_K4 0.5890), plateau 21-53, and recommends 21, the earliest epoch whose paired per-fold gap to the
argmax is within one SE. It does so by a hair: epoch 21 gap 0.0048 vs SE 0.0050. Epoch 33 has gap 0.0008
(SE 0.0014), mean A_K4 0.5882 vs 0.5842 at epoch 21, and is the stop epoch of every dev result the recipe
was chosen on (D040, D053, D061). The owner chose 33 (2026-11-27).

**Alternatives:** 21 (the rule's output; 0.004 lower mean A_K4, decided by a gap 0.0002 below the SE);
36 (the argmax; selecting the maximum of a noisy curve, which the one-SE rule exists to avoid).
**Reference:** one-standard-error rule (Hastie, Tibshirani, Friedman, ESL 7.10). **Revisit if:** never for
this hand-in; a new recipe re-runs `cv_epoch.py` and states any override again.

## D063 — The final model and its hand-in package (2026-11-28)

**What:** `$TEAM/runs/cv5_w10_final_tversky_e60s33_final` (job 8993428, commit `e3638fd` = the tree of main
`24bc9e6`), cv_round `final`: all 4184 training items, seed 11, D061 recipe, stop epoch 33 (D062), first
guess = the all-data head `baseline_h0_cv5_v1_all.safetensors` (sha256 `008a02a4...`, D045/D052; run.json
`baseline_sha256` matches). 33/33 epochs, exit 0, 7.0 h. Refiner `refiner_ema.safetensors` sha256
`1594c7c00c8e...`.

**Package:** `$TEAM/handin/final_8996657/package.zip` (1.1 GB, sha256 `a355b682926d...`), built by
`scripts/build_final_package.py` with `--baseline` and `--encoder-licence $TEAM/weights/dinov3_l16_1024/LICENSE.md`;
it holds `LICENSE_encoder.txt` and the README line "Built with DINOv3" (KL-144) and bundles the encoder
weights (staff allow bundling, `docs/STAFF_ANSWERS.md`). Check: PACKAGE_OK twice -- job 8996657 (findings
copy) and job 8996939 (`scripts/qsub/w6_final_package_check.qsub` at `40ad40d`, PR #55): 0 differing pixels
against the evaluator and against `run_predict` at K 0/1/2/4/8 on 10 dev tiles, all-rounds = separate runs,
mask values {0, 1}; `SHA256SUMS` verifies.
**Superseded for the package (2026-11-29, D064):** the hand-in package no longer bundles the encoder; see D064.

**Score claim:** the model has no out-of-sample number (KL-124). Its dev evaluation (job 8996652, score
69.514) is in-sample and is not a result; it exists to pin the checkpoint hash and the package check's
reference masks. The recipe's estimate is its 5-fold CV (D061, D062), trained on about 80% of the tiles.

**Alternatives:** ship a Train-only seed of D061 (54.3 dev, but fewer training tiles and the Train-only
head that misses about 200 dev-like road tiles, KL-135). **Revisit if:** the staff leaderboard run fails
or exposes a test-time difference; the hand-in itself is uploaded by the owner.

## D064 — The final package ships without the unchanged DINOv3 encoder (2026-11-29)

**What:** `scripts/build_final_package.py` no longer writes `weights/encoder.safetensors` by default (commit
`87a9c31`). `weights/package.json` gains `encoder.download` = Hugging Face `timm/vit_large_patch16_dinov3.lvd1689m`,
file `model.safetensors`, revision `30c1109559f65dea34316b0d4842d35c5771fe11` (table `ENCODER_DOWNLOADS` in the
builder). `handin/final/infer.py` takes the encoder from `--encoder-weights PATH`, else a bundled file, else that
pinned download, and refuses any source whose tensor hash differs from `tensors_sha256` (`403748a6...`). The
package keeps our own trained files (h0 head, refiner), `LICENSE_encoder.txt` and "Built with DINOv3".
`--with-encoder` still builds the bundled form. Package: `$TEAM/handin/final_check_9020277/package.zip`
(11.1 MiB, sha256 `95db15a9cace...`), same final model as D063.

**Why:** the course rule for the final (professor, 2026-11-29, same as the midterm): pretrained weights used
unchanged are not submitted, only a download link in the comments; our own checkpoints are submitted; a file
too large for Gradescope goes by email with a link. Our encoder is frozen and unchanged.

**Evidence:** the public download equals the trained-with encoder: 318 tensors, `state_dict_hash` `403748a6...`
for timm `pretrained=True` (job 9020150) and for the raw `model.safetensors` at the pinned revision (job
9020200). The repo is public and not gated (HF API, `gated: False`). Package check PACKAGE_OK (job 9020277,
`w6_final_package_check.qsub` at `87a9c31`, offline with `--encoder-weights`): 0 differing pixels against the
evaluator and `run_predict` at K 0/1/2/4/8 on 10 dev tiles; package has no encoder file. Real download
(job 9020386, empty HF cache, network on): masks equal the offline ones (2 tiles, 0 differing pixels). Full
suite 1686 passed (job 9020384).

**Alternatives:** keep the bundled 1.1 GB package and email the professor a download link (against his
stated preference for unchanged weights; needs hosting); both forms (more to keep in sync). Best practice:
pin the remote artifact by revision and verify it by content hash before use.

**Revisit if:** the grader cannot reach Hugging Face (then send the bundled form by email, built with
`--with-encoder`), or the pinned revision disappears.

## D065 — Retrained controls on the frozen recipe: no feedback and untied cores (2026-11-29)

**What:** two controls trained and evaluated on the frozen recipe `v2s_w9_tversky_lr5e4_hole2_v3l` (dev, seeds
11-13, one run each), added after the freeze in PR #58 (merge `1f3b101`): (1) `w11_nofb_tversky_lr5e4_hole2`, the
same config with `feedback: initial` (every step is fed y0 in training and evaluation; same 4 core calls, state
carried, prog16 on); (2) `w11_untied_tversky_lr5e4_hole2`, variant `untied_v2` (one core per step,
`roadseg/unrolled.py:build_untied_v2`), which also drops the 16-step progress loss (an untied stack cannot run 16
steps) and the K=6 schedule term (`p_k6` 0.1 -> 0). Both are reported as controls, not as candidate recipes;
neither changes the final model (D063).

**Why:** the October controls (no feedback, untied, state reset) ran on the v1 refiner only. Staff run
interventions on the submitted model, and the report needs the controls on the architecture that is handed
in. A test-time intervention alone mixes the value of a component with a distribution-shift penalty; a
retrained control separates them.

**Evidence:** `docs/REPORT_FACTS.md` section 0.4 and 0.7; files in `docs/results/final_recipe_w9/`. Retrained
no-feedback A4 vs frozen -0.0119 / -0.0124 / -0.0131 (3/3); test-time no-feedback -0.0209, so about 0.008 of the
test-time drop is distribution shift. Untied score vs frozen -0.195 / -0.199 / -0.457 (unpaired mean -0.284, Welch SE
0.119), smaller than the +0.660 effect of the progress loss it lacks (D047): direction not determined (KL-158).
Neither control was pre-registered in `experiments/`; both were chosen after the freeze (KL-159). The readings
(direction not determined, distribution-shift share) come from the wave-15 review and were re-derived from the
report files.

**Alternatives:** test-time interventions only (confounded by distribution shift); a loss-matched untied
control (needs an untied core that runs 16 steps, or a tied K=4 model without prog16; not run, KL-158); running
the controls on the CV folds (held-out, but 5x the compute; not run, KL-159). Best practice: ablate by
retraining with one change and report the matched comparison next to the intervention.

**Revisit if:** the report wants a weight-sharing claim (then train the loss-matched pair), or a control delta
below 0.3 score / 0.003 A4 is to be stated as an effect (KL-159).

## D066 — Final hand-in package re-verified against the midway package (2026-12-05, corrected 5 Dec: the class leaderboard shows the opposite result)

**What:** ran both shipped packages' own unmodified `infer.py`, end to end, offline, over all 1112 dev tiles at
`--steps 4`: `$TEAM/handin/midway_2026-11-02` (model `v2s_strip_s13`) and `$TEAM/handin/final_check_9020277`
(model `cv5_w10_final_tversky_e60s33_final`). The final package's encoder was supplied with `--encoder-weights`
(local copy, tensor hash `403748a6...` matching `package.json`, no network); the midway package's encoder file
was a symlinked local copy of the same DINOv2 weights it ships with (hash `f0b5fdfe...` matching
`weights/encoder_tensors.sha256`). Per-tile quality A computed with `cli/metrics.py` (`image_counts` +
`summarize`), pooled over the dev split, the same way the staff score is built. Scripts and output:
`$TEAM/runs/analysis_2026-12-05_rrquiroz_midway_vs_final/` (`run_both_packages.qsub`, jobs 9118069/9118566,
`midway_vs_final_A.json`).

**Why:** raised after a report that "the best recipe is performing badly, worse than the midway hand-in." The
packages themselves, not run.json numbers, were re-run to rule out a packaging mistake (wrong checkpoint,
wrong config, a silent encoder substitution) rather than trusting recorded scores.

**Evidence:** pooled dev quality A (K4): midway 0.5031 (road IoU 0.575, clDice 0.667, boundary IoU 0.078),
final 0.7018 (road IoU 0.790, clDice 0.906, boundary IoU 0.174) — final ahead on every component. Per-tile,
among the 829 dev tiles with road: final scores higher on 802/829 (97%), lower on 18. By domain: rural 0.741
vs 0.481, urban 0.700 vs 0.514 (final vs midway). The final package's pooled 0.7018 is close to the previously
recorded in-sample dev number for this run (0.69514, job 8996652) — the shipped checkpoint is not a stray or
mismatched one. On our own dev tiles, the final package is substantially better than the midway package on
every measured axis. **This conclusion does not hold on the class leaderboard — see the correction below.**

**Correction (5 Dec):** the class leaderboard (team 443787862) scores our midway submission (rank 3) at 45.32
and our final submission (rank 6) at 43.57 — final is *lower*, driven mostly by IoU (K4 ordinary IoU 46.60 vs
midway's 49.39), the opposite of the dev-set result above. The encoding (KL-157/mask-value) and network
hypotheses raised earlier in this entry are ruled out by the owner; the leaderboard uses data we have no
access to and are not permitted to reconstruct (handout rule; no fetching or guessing evaluation labels), so
this cannot be re-verified directly the way the dev comparison above was. The leading candidate explanation is
not a packaging bug but a genuine generalization gap: the final recipe was chosen via dev-based screening of
about 200 arms (KL-159, "winner's-curse bias of unknown size"), then trained on every labelled tile we have,
including the former holdout (D030) — leaving no data on our side that is simultaneously (a) unseen by the
final model's training and (b) unseen by the recipe-selection process, so a case where the heavily-tuned final
recipe generalizes worse than the far-less-tuned midway model (`v2s_strip`, picked early, before most of the
dev-based search) would not have been caught by anything we could measure ourselves. On the leaderboard, K1->K4
for final *loses* 0.63 IoU while clDice/boundary tick up slightly -- the loop's behavior on whatever
distribution the leaderboard draws from differs from its behavior on our own dev/CV tiles, where more steps
consistently help. Read the "no regression found" conclusion above as true only for same-distribution dev
tiles, not as a statement about the leaderboard.

**A caveat surfaced while checking this:** the first pass of this comparison returned quality 0.0 for *both*
packages, which would have read as "both broken" or, naively, as "the final one regressed" if only the final
side had been inspected. The cause was a normalization bug in the comparison script, not the models:
`infer.py` saves masks as `{0,1}` uint8 (already hard-thresholded at 0.5), not `{0,255}` like the staff
evaluator's internal `pred_k4` folders used elsewhere in this project's analyses; dividing by 255 turns every
road pixel into ~0.4% probability, under the 0.5 threshold, so every tile reads as "no road predicted" for
both models equally. Anyone comparing the shipped masks by eye in a viewer that assumes 0-255 intensity (or by
any script that assumes that scale) would see the same illusion of total failure. This is recorded in case the
original "performing badly" report came from the same mix-up rather than a real defect.

**Alternatives:** trust the recorded run.json numbers without re-running the packages (faster, but does not
rule out a packaging-time mistake); a held-out comparison (not possible for the final model, which trained on
all labelled data, D030/D042 — the CV estimate, section 0.2 of `docs/REPORT_FACTS.md`, is the closest
apples-to-apples number, 57-59 score per fold, still well above midway's ~50).

**Revisit if:** the leaderboard regression is investigated further (e.g. a team discussion of whether other
groups see the same dev-vs-leaderboard reversal, or the report's generalization-gap framing is drafted); or the
Gradescope-side submission (KL-157) is confirmed to differ from `final_check_9020277/package.zip`.

## D067 — Fixed submission numbering; a mislabeled package was the 3rd real submission (2026-12-08)

**What:** every hand-in package this project has produced or will produce gets one fixed, sequential name:
1st submission = midway (`v2s_strip_s13`); 2nd = the currently-submitted final
(`cv5_w10_final_tversky_e60s33_final`); 3rd = candidate 1, original — **already submitted**; 4th =
candidate 1, corrected; 5th = candidate 3. Full table: `docs/HANDIN_CANDIDATES_COMPARISON.md` section
"Submission history."

**Why:** while verifying candidate 1's package this session (building the figures requested after
candidate 3 reached 3 seeds), its `weights/package.json` `source.run` was found to be
`v2s_w5g_prog16_v3l_s11` — DINOv3-L + prog16 only (no Tversky, no hole-loss, lr 3e-4) — not
`v2s_w9_tversky_lr5e4_hole2_v3l_s11` (the actual final-recipe-minus-CV model every doc described it as).
The owner confirmed the *original, wrong* package is what was actually submitted as the 3rd submission,
not a locally-caught error that never left the team's own files. The corrected package
(`analysis_2026-12-08_rrquiroz_candidate1_corrected/package.zip`, sourced from
`v2s_w9_tversky_lr5e4_hole2_v3l_s11`, `PACKAGE_OK` job 9167179) is the 4th submission, not yet sent.

**Evidence:** `source.run` and `checkpoint_sha256` of both packages cross-checked directly against each
training run's own `refiner_ema.safetensors` file (not assumed from the package's own metadata alone).
Config diff between the two source runs: lr 3e-4 -> 5e-4, `interior_w` (hole loss) absent -> `{lam: 2.0,
r: 2}`, `tversky` absent -> `{alpha: 0.3, beta: 0.7, w: 1.0}`. Dev score (seed 11): 53.647 (wrong model) vs
54.113 (correct model); 3-seed mean of the correct model: 54.30 (54.113/54.342/54.447). The current
submission (2nd) and candidate 3 (5th) were independently re-checked the same way and found correctly
sourced — this was not a systemic error, isolated to the one package.

**Alternatives:** silently swap the package and move on without recording the wrong one as a real
submission event — rejected, since the 3rd submission already happened and the report/team should know
which exact model is sitting on the leaderboard under that slot, not just which one was intended.

**Revisit if:** the leaderboard posts a score for the 3rd submission specifically (distinguishable from
the 2nd submission's own row) — compare it against candidate 1's internal numbers (53.647 single-seed /
54.30 3-seed mean) the same way D066 compared the 2nd submission against midway.

## D068 — Final model: the all-data run stopped at epoch 21 (6th submission) (2026-12-10)

**What:** the team's final model is `cv5_w12_final_tversky_e60s21_hedge_s11`: the frozen recipe (D061) trained on
all 4191 labelled tiles with the all-data first-guess head (`008a02a4...`), seed 11, 60-epoch cosine stopped at
**epoch 21**. Its run config equals the 2nd submission's (`cv5_w10_final_tversky_e60s33_final`, D063) except
`stop_epoch` (33 -> 21) and `name`. Package `$TEAM/runs/analysis_2026-12-06_rrquiroz_hedge_candidate/package.zip`
(sha256 `b09e4feb774b8db7c890deb390a49fae6ad84a4c7563acbc3aa39671a6a77ab3`), uploaded by Rocio on 2026-12-10 as the
6th submission (numbering D067). This reverses D062's override of the pre-registered stop epoch.

**Why:** (1) 21 is the epoch of the pre-registered paired one-SE rule (D062); (2) on the 5-fold CV of the recipe the
held-out fold loss (K=4 step loss) is lowest near epochs 15-20 and rises after about 25 (mean 1.438 at 21, 1.676 at
33, 2.903 at 60); (3) the epoch-33 all-data model scored below the midway model on the class leaderboard (43.57 vs
45.32, D066); (4) unlike the 5th submission (4 folds, Train-split head) it keeps all the data and the all-data head.
The measured cost on CV A_K4 is -0.0040 (0.5842 at 21 vs 0.5882 at 33; SE 0.0038, 3/5 folds lower), inside noise:
a judgement call, not a measured gain (KL-160). Owner decision.

**Evidence:** package PACKAGE_OK (job 9121208; 0 differing pixels at K 0/1/2/4/8 on 10 dev tiles vs the evaluator and
a live rerun); re-checked 2026-12-10: `SHA256SUMS` verify and the packaged refiner weights equal the run's
`refiner_ema.safetensors` (81 tensors, max difference 0.0). CV numbers re-derived from
`$TEAM/runs/cv5_w9_cv_prog16_lr5e4_hole2_tversky_r{0..4}/epoch_log.json` (`docs/REPORT_FACTS.md` 0.1-0.2).

**Alternatives:** keep the epoch-33 all-data model (2nd submission; CV A_K4 slightly higher, but leaderboard below
midway); the 4-fold epoch-21 model (5th submission; honest held-out score 56.58 on fold 0, but 20% less data and the
Train-split head); the Train-split model (4th submission; held-out dev 54.30). Rejected for the reasons above; all
remain uploaded, so the leaderboard can compare them.

**Best-practice reference:** early stopping by a one-standard-error rule on cross-validated error (Hastie,
Tibshirani & Friedman, ESL 7.10), applied as pre-registered.

**Revisit if:** the leaderboard scores the 6th submission: record it in `docs/HANDIN_CANDIDATES_COMPARISON.md` and
compare it with the 2nd and 5th submissions before any claim that epoch 21 generalises better. **Closed 2026-12-10:**
project complete; no further leaderboard scores are expected (the staff scored only the latest submissions), so
the trigger cannot fire. The report states epoch 21 as the pre-registered choice, not as a measured gain.
