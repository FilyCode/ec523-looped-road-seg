# Hand-in candidates: midway, shipped final, and three post-leaderboard alternatives

Compiled 2026-12-06, updated 2026-12-08 (candidate 1 corrected, seeds 12/13 added for candidates 1 and
3); updated 2026-12-10 (5th submission uploaded; candidate 2 revived as the 6th submission and chosen as
the final model). This is engineering/research documentation (raw data for the team's own
report-writing), not report text itself — per the course AI policy, the report and slides are
written by the team in their own words.

Context: the class leaderboard scored our midway submission at 45.32 and our current final
submission at 43.57 — final is *lower*, on every ordinary-condition metric component, despite
being far ahead on our own dev set (D066). Candidates 1 and 3 below were built afterward to find
an alternative with an honest, non-contaminated generalization estimate behind it, since the
shipped final has none (it trained on every labelled tile we have). Candidate 2 was first
discarded, then revived on 2026-12-10: it is the 6th submission and the team's final model.

All models share the same base architecture (window-attention `V2Refiner`, `d=192, depth=3,
heads=6, n_global=4, window=8`) and the same staff contract (`build_refiner`/`initialize`/`step`,
fixed 0.5 threshold, one core reused every step). What differs between rows is called out
explicitly.

## Submission history (fixed numbering)

Five real submission events, in order. These numbers are the authoritative names for these
packages from here on — use "1st/2nd/3rd/4th/5th/6th submission" rather than "candidate 1" etc. when
precision matters, since "candidate 1" alone has already been ambiguous once (see its row below).

| # | Name | Model | Status |
|---|---|---|---|
| **1st** | Midway | `v2s_strip_s13` | submitted 2026-11-02; leaderboard 45.32 |
| **2nd** | Earlier final (epoch 33) | `cv5_w10_final_tversky_e60s33_final` | submitted (first final hand-in, 29 Nov); leaderboard 43.57; superseded as the final model by the 6th |
| **3rd** | Candidate 1 (original) | `v2s_w5g_prog16_v3l_s11` | **already submitted** — DINOv3-L + prog16 only, missing Tversky and hole-loss; this was a mistake (see Candidate 1's own section below), but it is now a real submission event, not just a local packaging error |
| **4th** | Candidate 1 (corrected) | `v2s_w9_tversky_lr5e4_hole2_v3l_s11` | ready, `PACKAGE_OK` (job 9167179) — the model every doc actually intends by "candidate 1"; not yet (re)submitted |
| **5th** | Candidate 3 | `cv5_w13_tversky_hole2_prog16_r0_e21_reserved_s11` | **submitted** (by Rocio, before 2026-12-10); leaderboard score not expected: the staff scored only the latest submissions |
| **6th** | Candidate 2 (revived) | `cv5_w12_final_tversky_e60s21_hedge_s11` | **submitted 2026-12-10** (by Rocio); **the team's final model** (owner decision 2026-12-10, D068); leaderboard score not expected: the staff scored only the latest submissions |

## Summary table

| | Approach | Data trained on | Stop epoch | Score | Score type | Package |
|---|---|---|---|---|---|---|
| **Midway** (submitted) | `refiner_v1` + `v2.local=strip` (October, before dw7/mixffn/RGB-readout/prog16/Tversky), DINOv2-B/14 encoder | plain `train` split | 30 (not early-stopped) | **50.31** (dev, rerun of the shipped package) / **45.32** (leaderboard) | genuine held-out (dev) / real external test | `midway_2026-11-02.zip`, 9.8 MiB |
| **Earlier final** (2nd submission, epoch 33) | full adopted recipe: dw7, mixffn, RGB readout, prog16 (m=16, window=4), Tversky loss, hole-loss, DINOv3-L/16 encoder, all-data H0 head | **all labelled data** (train+dev+holdout, `cv5_v1` CV scheme, `cv_round: final`, D030) | 33 (owner override, D062) | **69.514** (dev) / **≈57–59** (5-fold CV, post-selection) / **43.57** (leaderboard) | in-sample (KL-124) / post-selection estimate / real external test | `final_check_9020277/package.zip`, 11.1 MiB |
| **Candidate 1** | identical recipe to Final (`v2s_w9_tversky_lr5e4_hole2_v3l`, seeds 11/12/13) | plain `train` split only (no CV, no all-data) | 33 | **54.30** mean (54.113/54.342/54.447) | genuine held-out, 3-seed (dev never trained on) | `analysis_2026-12-08_rrquiroz_candidate1_corrected/package.zip`, 11.1 MiB — `PACKAGE_OK` (job 9167179); supersedes the earlier package, which was mistakenly built from `v2s_w5g_prog16_v3l_s11` (a different, earlier recipe missing Tversky/hole-loss) |
| **Candidate 2** (6th submission, final model) | identical recipe to Final, only `stop_epoch` changed | all labelled data (same as Final) | 21 (hedge) | 66.941 | in-sample — same contamination as Final | `analysis_2026-12-06_rrquiroz_hedge_candidate/package.zip` — `PACKAGE_OK`, submitted 2026-12-10 |
| **Candidate 3** | identical recipe to Final (seeds 11/12/13) | CV folds 1–4 only (~80% of data); fold 0 (829 tiles) reserved, never trained on | 21 | **56.58** mean (56.517/56.357/56.874, fold 0) / 60.864 (dev, partly in-sample, s11 only) | **genuine held-out (fold 0), 3-seed** / in-sample-contaminated (dev) | `analysis_2026-12-06_rrquiroz_reserved_candidate/package.zip`, 11.1 MiB — `PACKAGE_OK` (seed 11) |

## Midway (1st submission, submitted 2026-11-02)

- **Model**: `v2s_strip_s13` — the October screen arm with `v2.local: strip` adopted (D018), no
  mixffn/prog16/Tversky/RGB-readout/DINOv3-L. Frozen DINOv2-B/14 encoder, `baseline_h0_v1` head
  (trained on the plain `train` split).
- **Trained on**: plain `train` split only — dev is genuinely unseen by this model.
- **Score**: historical screen-time dev number for this exact arm/seed was 50.118
  (`docs/REPORT_OVERVIEW.md`). Re-running the actual shipped package end to end against the full
  1112-tile dev set this session (D066) gave pooled quality 0.5031 (score-scale 50.31) — consistent,
  small difference is measurement noise, not a packaging issue.
- **Leaderboard**: 45.32 (class leaderboard, rank 3 of the visible rows).
- **Package**: `$TEAM/handin/midway_2026-11-02.zip`, 9.8 MiB, sha256 `37d8f6d3...`. Verified
  `PACKAGE_OK` at submission time (job 8392064) and re-verified this session (D066).

## Earlier final (2nd submission, epoch 33; superseded by the 6th)

- **Model**: `cv5_w10_final_tversky_e60s33_final` — the full adopted path: `v2.local: dw7`,
  `v2.ffn: mixffn`, `v2.rgb_readout: true`, `v2.smooth: true`, progress loss (`m=16, window=4`),
  Tversky loss (D061), hole-loss-with-lr, DINOv3-L/16 encoder (D046).
- **Trained on**: every labelled tile available (train+dev+holdout combined, D030), under the
  `cv5_v1` 5-fold CV scheme with `cv_round: "final"`. First-guess head: `baseline_h0_cv5_v1_all`,
  also trained on all data (KL-135).
- **Stop epoch**: 33 of a 60-epoch cosine schedule — an owner override (D062) of the strict
  paired-one-SE rule's output of 21, justified by matching prior dev measurements and a smaller
  gap-to-argmax.
- **Scores**:
  - Dev 69.514 (job 8996652) — **in-sample, not a valid generalization estimate** (KL-124): dev
    tiles were part of this model's own training set.
  - 5-fold CV of the frozen recipe (same recipe, trained before the all-data retrain, scored on
    each fold's own held-out tiles): per-fold scores 59.343 / 57.036 / 57.482 / 57.909 / 57.862
    (`docs/REPORT_FACTS.md` §0.2) — a post-selection estimate (the recipe itself, incl. Tversky and
    the stop epoch, was chosen using these same fold curves), not a fully independent number.
  - **Leaderboard: 43.57** (rank 6) — lower than midway's 45.32 on every ordinary-condition
    component (D066 correction).
- **Package**: `$TEAM/handin/final_check_9020277/package.zip`, 11.1 MiB, sha256 `95db15a9ca...`.
  `PACKAGE_OK` (job 9020277), encoder downloaded from a pinned Hugging Face revision rather than
  bundled (D064).

**Pinned training run** (checked 2026-12-08, after the candidate-1 mix-up, so this one is recorded
unambiguously rather than assumed correct):

| | Value |
|---|---|
| `run.json` | `$TEAM/runs/cv5_w10_final_tversky_e60s33_final/run.json` |
| `refiner_ema.safetensors` sha256 | `1594c7c00c8e4e25f2b68f721b0ef2dabc8a072f7b14ebd036e4651e944ea393` (computed directly from the file; matches the shipped package's `weights/package.json` `source.checkpoint_sha256` exactly) |
| `baseline_sha256` (H0, all-data head) | `008a02a404a4fa560bc7e23f16702d35167ce73b009ca54339dc69239e70069b` |
| `train_git_head` | `e3638fd854e61532b0c6cfa98db3f11e40bc9b30` |
| `gpu_hours` | 6.94 |
| config `name` | `cv5_w10_final_tversky_e60s33_final` (matches the run folder name and the package's `source.run` — no discrepancy, unlike candidate 1's original package) |

## Candidate 1 (3rd & 4th submissions) — recipe unchanged, trained on `train` split only

- **Model**: `v2s_w9_tversky_lr5e4_hole2_v3l`, seeds 11/12/13 — the exact same recipe as Final (same
  loss, same schedule shape, same architecture options, same DINOv3-L encoder), but trained the
  "old" way: on the plain `train` split, with `baseline_h0_v1` (train-only head), not the
  CV/all-data scheme. All three seeds already existed (built for D061–D063's own validation work).
- **Why built**: Final has no genuine held-out number (it trained on everything). This run gives an
  honest, if data-starved, estimate of this recipe's generalization.
- **Score**: 54.113 / 54.342 / 54.447 (seeds 11/12/13), **mean 54.30** on dev — **dev was never
  trained on by any of these three models**, so this is a clean, 3-seed-backed number, not
  contaminated by the winner's-curse the recipe-search itself carries (KL-159) but at least not
  further corrupted by training-set leakage.
- **Package**: the package first built for this session (`scripts/build_final_package.py`,
  `PACKAGE_OK` job 9119258) was mistakenly sourced from a different, earlier run
  (`v2s_w5g_prog16_v3l_s11` — DINOv3-L + prog16 only, missing Tversky and hole-loss — hence the
  53.647 figure that circulated before this correction). Rebuilt 2026-12-08 from the correct run
  (`v2s_w9_tversky_lr5e4_hole2_v3l_s11`); `source.run` and `checkpoint_sha256` cross-checked
  directly against the training run's own file. Verification job 9167179: `PACKAGE_OK`, 0 differing pixels at every K against both the staff evaluator and a live `run_predict` rerun — see
  `analysis_2026-12-08_rrquiroz_candidate1_corrected/`.
- **Not submitted to the leaderboard** — status unknown there.

## Candidate 2 (6th submission, final model) — Final's recipe, earlier stop epoch, same all-data training

- **Model**: `cv5_w12_final_tversky_e60s21_hedge_s11` — identical config to Final, only
  `stop_epoch` changed from 33 to 21.
- **Why discarded**: still trained on 100% of our labelled data, so it carries the exact same
  "nothing left to validate against" problem as Final. Worse, the earlier stop epoch isn't
  supported by our own CV curves — the worst-held-out-fold A4 metric keeps improving past epoch 33
  and only peaks around epoch 45, so stopping at 21 trades a measurable in-sample cost (66.941 vs
  Final's 69.514) for a hoped-for, unverified generalization benefit.
- **Package**: built and verified `PACKAGE_OK` (job 9121208) before the decision to drop it.
- **Revived 2026-12-10 (owner decision): submitted as the 6th submission and chosen as the final
  model.** Reasons: (1) it is the stop epoch of the pre-registered paired one-SE rule (21; D062
  overrode it to 33); (2) on the 5-fold CV of this recipe, held-out loss (K=4 step loss) is lowest
  near epoch 15 and rises steeply after about epoch 25, while held-out A4 at epoch 21 (mean 0.584,
  SE 0.008) is within one SE of epoch 33 (0.588, SE 0.005) — A4 still slightly favours 33, so this
  is a judgement call, not a measured win; (3) unlike the 5th submission it keeps all the training
  data and the all-data first-guess head. The discard reasons above still hold: it has no held-out
  number of its own (its estimate is the 5-fold CV at epoch 21), and only the leaderboard can show
  whether the earlier stop helps.
- **Package re-checked 2026-12-10**: `SHA256SUMS` inside the package verify; the packaged
  `weights/refiner.safetensors` equals the run's `refiner_ema.safetensors` tensor by tensor (81
  tensors, max difference 0.0); the run's config differs from Final's only in `name` and
  `stop_epoch` (33 -> 21; same seed 11, same 60-epoch schedule, same all-data head `008a02a4...`).

## Candidate 3 (5th submission) — recipe unchanged, trained on CV folds 1–4, fold 0 genuinely reserved

- **Model**: `cv5_w13_tversky_hole2_prog16_r0_e21_reserved`, seeds 11/12/13 — same recipe as Final,
  but trained only on `cv5_v1` folds 1–4 (≈3360 of 4191 tiles); fold 0 (829 tiles, one of the
  well-balanced folds, `urban_share 0.420`) is **never seen during training**, and its first-guess
  head during training/validation is `h0_cv5_v1_x0` (trained excluding fold 0 specifically — no
  H0-side leakage either).
- **Stop epoch**: 21, same reasoning as candidate 2 (a hedge, not something the CV curves
  specifically mandate for *this* fold) — but here the held-out number is real, not assumed.
- **Scores**:
  - **56.517 / 56.357 / 56.874 on fold 0 (seeds 11/12/13), mean 56.58 — genuinely held-out**,
    scored with the staff evaluator on the fold's own manifest (`splits/manifests/cv5_v1_fold0.json`).
    SD ~0.26, inside the project's own established noise band (0.06–0.27) — not a single-seed
    fluke. This is the most trustworthy generalization number produced this session: higher than
    candidate 1's corrected mean (54.30), consistent with training on more data (~80% vs. the plain
    `train` split) outweighing the shorter schedule.
  - 60.864 on the standard dev split (seed 11 only) — **not clean**: folds 1–4 include part of the
    tiles originally labelled `dev`, so this number is partly in-sample. Included only for the
    package verification step, not as a generalization claim.
- **Package**: built this session (production head `baseline_h0_v1`, since the fold-0-excluding
  head is a validation-only artifact, not meant for deployment), `PACKAGE_OK` (job 9127452).
- **Submitted** (5th submission, by Rocio, before 2026-12-10); leaderboard score not expected: the staff scored only the latest submissions.

## Open questions for the team

- Neither candidate's internal number is directly comparable to the leaderboard's 43.57/45.32 —
  different data entirely, and we have no way to check that comparability ourselves (no access to
  the grading data, by rule).
- The CV fold imbalance (`splits/cv5_v1.json`, one fold always ~50% urban vs. ~42% elsewhere) is
  structural — seed-invariant across 20 tested seeds, caused by an indivisible 331-tile component —
  not something a reshuffled split fixes.
- Candidate 3 is the only option with a real, uncontaminated generalization number behind it, but
  it's still a bet: that recipe and generalization risk mostly track "how much data, how long
  trained," rather than something specific to the all-data training regime itself.
