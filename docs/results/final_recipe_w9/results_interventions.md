# Frozen recipe (w9 Tversky, dev, seeds 11-13): staff interventions, stress by K, untied params

Artifacts: $TEAM/runs/ablations_w9/s1X_{reset-state,no-mask-feedback,stress_k0124}/report.json
(git e3638fd, clean; checkpoint sha equals the paired eval_dev report, asserted). Baseline:
$TEAM/runs/v2s_w9_tversky_lr5e4_hole2_v3l_s1X/eval_dev/report.json. A = 0.5 IoU + 0.3 clDice + 0.2 BIoU,
ordinary[K].overall and stress.overall; n = dev split, 3 seeds (one training run each).

## Interventions, A at K4 (intervention / normal, delta)
| seed | reset-state K4 | no-mask-feedback K4 | reset stress A4 d | nofb stress A4 d |
|---|---|---|---|---|
| 11 | 0.5476/0.5464 +0.0012 | 0.5252/0.5464 -0.0212 | +0.0013 | -0.0218 |
| 12 | 0.5463/0.5483 -0.0020 | 0.5294/0.5483 -0.0189 | -0.0019 | -0.0188 |
| 13 | 0.5472/0.5503 -0.0031 | 0.5277/0.5503 -0.0226 | -0.0040 | -0.0238 |
| mean (sd) | -0.0013 (0.0022) | -0.0209 (0.0019) | -0.0015 (0.0027) | -0.0215 (0.0025) |

Reset-state at K8: -0.0036 / -0.0063 / -0.0078; at K2: +0.0025 / -0.0015 / -0.0006.
No-mask-feedback at K2: -0.0144 / -0.0140 / -0.0146; K8: -0.0233 / -0.0192 / -0.0254. K1 identical (0.0000) for both.
Compare D053 (ablations_d053, 26 Nov): reset A4 d -0.0040/-0.0068/-0.0038; nofb -0.0216/-0.0211/-0.0229.

## Stress A by K (stress_k0124) vs clean
| seed | stress K0/1/2/4 | clean K0/1/2/4 |
|---|---|---|
| 11 | 0.4821/0.5258/0.5381/0.5432 | 0.4883/0.5288/0.5408/0.5464 |
| 12 | 0.4821/0.5278/0.5422/0.5454 | 0.4883/0.5306/0.5445/0.5483 |
| 13 | 0.4821/0.5269/0.5414/0.5477 | 0.4883/0.5304/0.5438/0.5503 |
Stress K4 equals each eval_dev stress A4 exactly (consistency check).
Stress K4 by corruption (s11/s12/s13): shadow 0.5395/0.5451/0.5460, occlusion 0.5364/0.5365/0.5434,
blur 0.5538/0.5542/0.5536; by domain urban 0.5877/0.5928/0.5962, rural 0.4626/0.4594/0.4599.

## Untied control parameter counts (production size d=192, 1024 feature channels)
RESULT params core tied=1503186 untied=6012744 total tied=1802812 untied=6312370
(worktrees/untied 4fcf3bc clean; cfg_w11 config vs v2s_w9 s11 run.json). Same compute per step;
untied also drops the 16-step progress loss (it cannot run 16 steps), so it is not matched on training.

## Stress regions (stress_regions.py, job 9009872, git e3638fd clean, stress manifest 3f8f62fe)
Artifacts: findings/2026-11-28/report/stress_regions_w9_s1X.json. Paired tile bootstrap, 2000 draws, 95% CI,
one training run per seed (intervals are tile-level only). point [lo, hi] per seed 11 | 12 | 13.
| contrast | s11 | s12 | s13 |
|---|---|---|---|
| occlusion box IoU gain K4-K0 (road-bearing, n=56) | +0.400 [0.337,0.467] | +0.386 [0.329,0.440] | +0.398 [0.338,0.460] |
| occlusion box IoU gain K4-K1 | +0.281 [0.212,0.351] | +0.266 [0.202,0.325] | +0.277 [0.211,0.340] |
| occlusion locality DiD K4-K0 (box gain minus outside gain) | +0.366 [0.292,0.440] | +0.354 [0.290,0.416] | +0.361 [0.296,0.430] |
| occlusion outside IoU gain K4-K0 | +0.034 [0.009,0.058] | +0.031 [0.008,0.055] | +0.037 [0.014,0.061] |
| occlusion road-free FP-rate change K4-K0 (n=281) | +0.0014 [0.0002,0.0033] | +0.0017 [0.0001,0.0038] | +0.0015 [0.0002,0.0034] |
| shadow box IoU gain K4-K0 (n=141) | +0.063 [0.038,0.094] | +0.070 [0.045,0.098] | +0.068 [0.043,0.098] |
| shadow box IoU gain K4-K1 | +0.009 [-0.004,0.023] | +0.017 [0.003,0.031] | +0.022 [0.009,0.038] |
| shadow locality DiD K4-K0 | +0.001 [-0.021,0.025] | +0.003 [-0.019,0.027] | -0.000 [-0.023,0.026] |
| shadow outside IoU gain K4-K0 | +0.062 [0.046,0.080] | +0.067 [0.050,0.085] | +0.068 [0.052,0.085] |
| shadow road-free FP-rate change K4-K0 (n=219) | +0.0020 [0.0001,0.0041] | +0.0023 [0.0006,0.0044] | +0.0018 [-0.0001,0.0041] |
Occlusion box road-bearing IoU K0/1/2/4: s11 0.131/0.250/0.347/0.531, s12 0.131/0.251/0.348/0.517,
s13 0.131/0.252/0.355/0.529; clean same boxes K4 0.770/0.780/0.779 (K0 0.713).
Reading: the loop fills occluded road locally (gain inside the box far above outside); shadow gains are
not local (same inside and outside the box). Small FP-rate rise on road-free tiles.

## Status 29 Nov
CPU job 9002632 hit its 3 h limit (exit 137) after STRATA_s11; rerun as 9011129 (strata s12), 9011130 (s13),
9011131 (galleries + timing), h_rt 8 h. Control evals: nofb 9011125-27 (ABLATION=no-mask-feedback, matches
training), untied s11 9011128 (VARIANT=untied_v2, KS 0:1:2:4), from worktrees/untied 4fcf3bc.

## Retrained controls (eval from worktrees/untied 4fcf3bc clean)
No-feedback (v2s_w11_nofb_..._s1X, trained and evaluated with every step fed y0; ABLATION=no-mask-feedback):
| seed | nofb K0/1/2/4/8 | w9 K0/1/2/4/8 | d K4 vs w9 | d K4 vs w9 with test-time nofb | d stress A4 |
|---|---|---|---|---|---|
| 11 | 0.4883/0.5320/0.5333/0.5345/0.5347 | 0.4883/0.5288/0.5408/0.5464/0.5479 | -0.0119 | +0.0093 | -0.0118 |
| 12 | 0.4883/0.5311/0.5332/0.5359/0.5367 | 0.4883/0.5306/0.5445/0.5483/0.5488 | -0.0124 | +0.0065 | -0.0131 |
| 13 | 0.4883/0.5324/0.5354/0.5372/0.5375 | 0.4883/0.5304/0.5438/0.5503/0.5515 | -0.0131 | +0.0095 | -0.0146 |
Untied s11 (untied_v2): score 53.918 vs w9 54.113; A K0/1/2/4 0.4883/0.5264/0.5399/0.5441 vs 0.4883/0.5288/0.5408/0.5464;
stress A4 0.5414 vs 0.5432. s12/s13 evals: jobs 9020063/9020064.
CPU reruns done: strata s12/s13 (02:52-02:54), galleries + timing.json (00:19), all EXIT=0.

## Untied control, all seeds (eval git 4fcf3bc clean, variant untied_v2, K 0/1/2/4)
| seed | score untied/w9 | A K1 | A K2 | A K4 | stress A4 |
|---|---|---|---|---|---|
| 11 | 53.918/54.113 | 0.5264/0.5288 | 0.5399/0.5408 | 0.5441/0.5464 | 0.5414/0.5432 |
| 12 | 54.143/54.342 | 0.5289/0.5306 | 0.5438/0.5445 | 0.5459/0.5483 | 0.5427/0.5454 |
| 13 | 53.990/54.447 | 0.5277/0.5304 | 0.5406/0.5438 | 0.5449/0.5503 | 0.5415/0.5477 |
Deltas untied - w9: score -0.195/-0.199/-0.457 (mean -0.284, sd 0.150); A4 -0.0024/-0.0024/-0.0054 (mean -0.0034,
sd 0.0017); stress A4 -0.0018/-0.0027/-0.0062 (mean -0.0036). Untied has 4x the core parameters (6.01M vs 1.50M)
and no 16-step progress loss, so the gap mixes weight sharing with the progress loss (not matched on training).
