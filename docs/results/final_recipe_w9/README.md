# Final-recipe analysis artifacts (frozen recipe w9, dev, seeds 11-13)

Copies of the small result files behind `docs/REPORT_FACTS.md` section 0.2 and 0.4, so the numbers can be
checked from the repository alone. The originals live under `$TEAM/runs/` (team data root, not public);
each copy below is byte-identical to the original named (sha256 listed). Copied 2026-11-29.

A = 0.5 IoU + 0.3 clDice + 0.2 boundary IoU (`ordinary[K].overall`); score = 100 (0.2 A1 + 0.2 A2 + 0.4 A4 + 0.2 stress A4).
Every number is a dev number (1112 Val tiles); dev was used to select the recipe (KL-147).

| file | original under `$TEAM/runs/` | what |
|---|---|---|
| `eval_reports/frozen_w9_s1X.json` | `v2s_w9_tversky_lr5e4_hole2_v3l_s1X/eval_dev/report.json` | frozen recipe, staff evaluator, K 0/1/2/4/6/8 + stress K4 |
| `eval_reports/retrained_nofb_s1X.json` | `v2s_w11_nofb_tversky_lr5e4_hole2_v3l_s1X/eval_dev/report.json` | retrained no-feedback control (every step fed y0 in training and eval; `score` is null because an ablation is set) |
| `eval_reports/untied_s1X.json` | `v2s_w11_untied_tversky_lr5e4_hole2_v3l_s1X/eval_dev/report.json` | untied-core control (variant `untied_v2`), K 0/1/2/4 |
| `eval_reports/onestep_control_s1X.json` | `eval_w9_tversky_lr5e4_hole2_k1_v3l_s1X/report.json` | matched one-step control (D060) |
| `eval_reports/intervention_{no-mask-feedback,reset-state,stress_k0124}_s1X.json` | `ablations_w9/s1X_<name>/report.json` | staff test-time interventions on the frozen model; stress A by K |
| `strata_w9_s1X.json` | `v2s_w9_tversky_lr5e4_hole2_v3l_s1X/eval_dev/strata.json` | A by domain x empty first guess, and split by GT road (`strata_by_gt_road`) |
| `stress_regions_w9_s1X.json` | `analysis_2026-11-28_phitro_w9/` | occlusion/shadow box vs outside, paired tile bootstrap (`scripts/stress_regions.py`, job 9009872) |
| `timing.json` | `analysis_2026-11-28_phitro_w9/` | time per tile by K, staff runner |
| `results_interventions.md` | `analysis_2026-11-28_phitro_w9/` | tables written from the files above (29 Nov) |
| `holefill_pinholes_w9_nofb_untied.json` | (job 9022346 output; job script `holefill.qsub.txt`) | `scripts/pinholes.py` at c471e9f: interior holes <= 16/64/256 px filled in the dev masks of frozen, retrained no-feedback and untied (seeds 11-13, K 0/1/2/4/8), rescored with the staff metrics; raw counts checked equal to report.json; hole-pixel histogram over (row mod 16, col mod 16) |
| `cv_epoch_w9_cv_prog16_lr5e4_hole2_tversky.json` | `screen/` | held-out A_K4 per epoch, 5 CV folds (D062 stop-epoch analysis, job 8993290) |

Absolute paths inside the JSON files (checkpoints, manifests) point at the team data root and are provenance only.

## sha256
```
ef53262e8438d755bf793b433c66e5c89d03dbe6443bfda3d1574162b375b8f6  ./cv_epoch_w9_cv_prog16_lr5e4_hole2_tversky.json
ecaa66710f79a8e766b5737114469e494cf220089038904d2abc691897a713a8  ./eval_reports/frozen_w9_s11.json
4fb0f0eb3e32ba8827bacac061e308d0932e8e419feacfa5f8f4a2ce42c2b7c9  ./eval_reports/frozen_w9_s12.json
ba45da3de94d34b1eece193b6704ca3d1f77c837c0019d3add6ffd806426ab11  ./eval_reports/frozen_w9_s13.json
c646beee6c08731ac1ae9d5992d3ed73a12f696231746ef0c7c984cc7f798673  ./eval_reports/intervention_no-mask-feedback_s11.json
19ebfe928ad60e2f949bdfba67bf7e3cd3f77314474e1a2e59b3ccf822d607a8  ./eval_reports/intervention_no-mask-feedback_s12.json
d44604d9e2f14de9e7b0deaf0e9d819d5b1c390675589bef9d77816fbb1de89e  ./eval_reports/intervention_no-mask-feedback_s13.json
b4f08cd6c0c508aec00e721c9440b02916a7fffb0fab90a4a1f0c3b6eef350c5  ./eval_reports/intervention_reset-state_s11.json
495d0db03da9fbeda94fb9741442df469ef448a155e67869f56736e457fe3faa  ./eval_reports/intervention_reset-state_s12.json
e0d4b49d5d9440a737d5acea0098aaab14dba087828fa27bbc11dda6721fb318  ./eval_reports/intervention_reset-state_s13.json
3ecdba6190db7e82bddf4a02466fcd33266d30907e887fcf502ec3bfc5a2e112  ./eval_reports/intervention_stress_k0124_s11.json
72f0b0f1a9e1ca7d5abb6cf03756a1717f675fa25c2e0d061b1ae2faeeda80b7  ./eval_reports/intervention_stress_k0124_s12.json
44e7bc599cf8ce197181ec2f17ccf2b7c3702a7262c5ff2c46ef6569b73a1e8b  ./eval_reports/intervention_stress_k0124_s13.json
732105794cbb6018e1f6eb5059fc040ca846d630ef11c9b1db0dba1d9eb27fde  ./eval_reports/onestep_control_s11.json
0c857371c9a40804992db258ab20e77dd7c8ceca8a4d1e918566016dd7251f93  ./eval_reports/onestep_control_s12.json
d0c1b19fea1aa6c299992067bac3855705785b0d4d3740b2c5f0018f995c0bd2  ./eval_reports/onestep_control_s13.json
914f57f7bb905381b97b184d5b6393e4b2bcb732996e95521d53e8332af4ba3b  ./eval_reports/retrained_nofb_s11.json
d2c71878564174be6339d6a36c43a66be37a9435a3a2427c60220dd6193e6446  ./eval_reports/retrained_nofb_s12.json
90110829197bc323a7dc91376406f4826f9b0f476ba5a45ef96b118cd9f3acfb  ./eval_reports/retrained_nofb_s13.json
211f3456697c5bf6bfc598ce4d8b8ad9f67ee98789428c27f29d11c7a74f7394  ./eval_reports/untied_s11.json
7eb174b8cc4e7d0c2c77442c7e54235276ede714efb62b395281c31ff1021122  ./eval_reports/untied_s12.json
9eb7f012cfea20342a00f3f98582d355721ba86e5511c3e060d4426712b5b112  ./eval_reports/untied_s13.json
a42ecf2d42d8e3bdb010aa7136deb2a772317068afc63448142b4473cc9b4b6e  ./holefill.qsub.txt
f06f1bebf40e8d265108d9d0d5bd1ccfde6d16a7f869837af508d790473815b9  ./holefill_pinholes_w9_nofb_untied.json
31b1e43365d6a98a888e8d873f10db124669733175b5d6ce004e25c691f62bf9  ./results_interventions.md
cf4f7a2a72d02e2064042b18dd52268cb33b3265935dce620c2d8e7a9e9b9b12  ./strata_w9_s11.json
63fd631cd2a133df3cfd1df8ddba6a5bcf71da054376ffd038529b728ffafb4c  ./strata_w9_s12.json
59dffe1053cd8a3639e7d108bce39f6b6ccda23361b92546153a8cf6916a02d9  ./strata_w9_s13.json
24b56bdc263e3d5f511b5abe530c5e06b1ebd151c298135a2b77524223ab18a9  ./stress_regions_w9_s11.json
11d57aca7dde85b2fd96724aab0e20378499da2a270639e5faa9a241084ca7db  ./stress_regions_w9_s12.json
199da73e230b932db49aacd3113332dd5f880a63950ad76be0a203a9d771428a  ./stress_regions_w9_s13.json
677ea2bcaafe9dd8f9e2fd016452f13f108ec0031d71f3b4ff61f1163551a7c3  ./timing.json
```
