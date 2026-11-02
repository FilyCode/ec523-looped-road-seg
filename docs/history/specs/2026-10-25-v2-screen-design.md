Status: Archived 2026-11-02: done (screen run, D018); screening stopped by D023.

# v2 screen: what adds value to the looped refiner (design, 2026-10-25)

Status: DRAFT for owner approval. Training may start before approval (D009: pre-registration gates
evaluation, not training); no dev evaluation of a screen arm runs before the owner approves §5.

## 1. Why

Refiner v1 (main, 3 seeds) gives score 49.4 ± 0.3 on dev (`RESULTS_TABLES.md` §2). Three weak points are
measured (REPORT_FACTS §8b, KL rows):
- later steps add nothing overall (A4 − A1 ≈ 0 on all 3 seeds);
- boundary IoU 0.073 (0.185 of A lost), partly a readout pinhole lattice (KL-094);
- rural tiles with an empty first guess stay empty (KL-018).
The research files (config repo `.superpowers/findings/2026-10-25/ec523-research-{architectures,refinement,
training-signals}.md`) list candidate fixes. This screen tests the cheap ones **one change at a time against a
retrained v1**, and tests **simplifications** of v1 the same way, so wave 2 combines only what earns its place.

## 2. Goals, non-goals, anti-goals

- Goal: for each arm, a 3-seed, seed-paired comparison with v1 on the staff score and on A4 − A1.
- Goal: find v1 parts that can be removed without loss (simpler model).
- Non-goal: the final model. Wave 2 combines the arms that pass; the recipe freezes at G3 (Nov 8).
- Non-goal: holdout. Dev only; holdout is opened once for the final model (D003).
- Anti-goal: a stack of changes whose individual value is unknown; a gain claimed from one seed.

## 3. Arms (each differs from `base` in exactly one thing; seeds 11, 12, 13; config otherwise refiner_v1)

| Arm | Change | Kind | Targets | Source |
|---|---|---|---|---|
| base | none: v1 retrained from clean 893cffe (jobs 8280322–4) | control | — | also checks reproducibility vs main (dirty tree, KL-076) |
| nostate | state is not carried: each step starts from the context tokens (as `initialize`) | simplify | is recurrent state needed? | refinement F1 (RAFT "no context" ablation) |
| noglobal | n_global 0 | simplify | are global tokens needed? (Outline H1) | — |
| depth1 | core depth 1 | simplify | is a 3-block core needed? | — |
| smooth | learned depthwise 3x3 conv on the full-res update after PixelShuffle, initialised to identity | add (arch) | pinholes, BoundaryIoU | architectures #1, refinement #6 |
| gate | GRU-style gate on the state: z' = z + g ⊙ (core(x) − z), g = sigmoid(Linear(core(x))) | add (arch) | A4 − A1 | refinement #1 (RAFT) |
| mixffn | depthwise 3x3 conv inside each block's MLP on the grid tokens | add (arch) | clDice, cross-window mixing | architectures #5 (SegFormer) |
| y0noise | training only: with p 0.5 per sample, corrupt y0 (erase road in random squares, add false blobs) | add (training) | KL-018, A4 − A1, repair | refinement #4, #12 (SegRefiner, Batra) |
| progress | training only: incremental-progress loss (n no-grad steps, then k graded steps; m 6, α 0.5) | add (training) | A4 − A1, every K | refinement #5 (Bansal 2022) |
| edgeloss | training only: L1 between Sobel gradients of sigmoid(y) and GT at each weighted step | add (training) | BoundaryIoU | refinement #3 (CascadePSP) |

Parameters stay under the proposed caps (core ≤ 5M, total ≤ 10M); each arm's count goes in the §6 table.
Architecture arms are `LoopRefiner` subclasses in `roadseg/variants.py` (D010), picked by config `variant`;
training arms are config flags in `roadseg/train.py`. `cli/submission/` is unchanged until a wave-2 winner.

## 4. Runs

30 training runs (~0.6 GPU-h each on L40S, measured: main s11 `run.json` gpu_hours 0.62), then dev evals at
K 0, 1, 2, 4, 6, 8 plus stress K4 (`scripts/qsub/run_eval.qsub`). At most 6 jobs at once (owner: several jobs for
several hours, not the whole cluster). Each arm trains from a pinned worktree at one clean commit.

## 5. Decision rules (owner to confirm before any screen eval)

Per arm, paired with base at the same seed:
- **Score difference** d_s = score(arm, s) − score(base, s), and the paired tile bootstrap of A4 (D013, 2000 draws).
- An **addition passes** if d_s > 0 on 3/3 seeds. It is **confirmed** if the A4 tile CI also excludes 0 on 3/3 (D014).
- A **simplification passes** (part can be removed) if mean d_s ≥ −0.25 score points and no seed below −0.5.
  The margin is half the main seed range (49.16–49.71); revisit it once base's own range is known.
- Secondary, reported for every arm: A4 − A1, BoundaryIoU and clDice at K4, stress A4, pinhole count (§5d tool).
- Wave 2 = base + every passing addition − every passing simplification, then 3 seeds and the same rules.

## 6. Left to the builder

Corruption shapes and sizes for y0noise (start: squares 32–128 px, 0–4 per tile; blobs from dilated random
skeleton segments), Sobel weight (start 1.0, CascadePSP used 5 on a different loss scale), gate bias init (−2,
so the gate starts mostly closed). Each such choice is written in the arm's config and in DECISIONS (D018+).
