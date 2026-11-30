# Staff answers and handout rules (as of 2026-11-29)

Where every answer we have from course staff lives, with what it changes for us. Newest first. The handout is
`handout/project_a.pdf` (source `handout/project_a.tex`; same text as the "Lec6_project_a.pdf" the team has).

## 2026-11-29: professor, pretrained weights in the final submission

Professor's reply on how to submit DINOv3 weights, text as pasted by the owner on 2026-11-29:

> The same requirement as the midterm. If you just used the weights as-it-is, you don't have to submit, just
> provide us the link to download. Write the link in the comments. Otherwise, you should include the checkpoint
> in your submission. Also if the checkpoint is too large that gradescope doesn't accept, you can send a separate
> email to me, sharing me where I can download. You should also state in the email which submission link I
> should pair in the gradescope submissions.

| Topic | Answer | Consequence |
|---|---|---|
| Unchanged pretrained encoder | Not submitted; give the download link in the Gradescope comments | Final package ships without the DINOv3-L encoder; `infer.py` downloads the pinned revision or takes `--encoder-weights` (D064, KL-157). Comment link: https://huggingface.co/timm/vit_large_patch16_dinov3.lvd1689m |
| Our own checkpoints | Included in the submission | `weights/h0.safetensors`, `weights/refiner.safetensors` in `package.zip` (11.1 MiB) |
| Checkpoint too large for Gradescope | Email the professor a download location and the submission link to pair | Not needed for the slim package; fallback `scripts/build_final_package.py --with-encoder` |

This supersedes the 2026-11-20 rows "encoder included" and "Bundle the weights" below.

## 2026-11-20: final hand-in, as known to the owner (Philipp)

The owner answered the open final-submission questions from staff statements and earlier
conversations. These are not new written staff replies.

| Topic | Answer | Consequence |
|---|---|---|
| How the final is run | Exactly as at the midway: our own inference script and our own weights, encoder included (**superseded 2026-11-29, D064: the encoder is downloaded, not bundled**) | `handin/final/` + `scripts/build_final_package.py` (bundles encoder weights; GPU check job 8804471 PACKAGE_OK, 0 differing pixels at K 0/1/2/4/8 on 10 dev tiles). Encoder weights may instead be shared in a public project directory |
| K=0 | Our own first guess y0 (H0 is ours) | No staff baseline file at test time |
| Scoring | Our model runs on the staff test set and must beat the staff baseline (about 28); our first submission scored about 45 | No separate comparison target beyond the leaderboard |
| Resources | Must fit on one GPU; no hard time limit for inference | Handout L208: 32 GiB training peak, "proposed". DINOv3-L training peak is 31.2 GiB (run.json), close to that line |
| Test tiles | Same format as the training tiles | No resize path needed |
| Leaderboard | Unlimited submissions; upload open until 15 Dec | Nominate the final checkpoint by then |
| Deadlines | Presentation on 10 Dec. Plan the report for 10 Dec too; if it is due on 15 Dec, that only adds time | Owner timeline: basic tests by end of Nov, model by 5 Dec |
| Data | Professor confirmed in conversation: all labelled tiles may be used, and full CV runs are fine | D030/D033 stand; the final estimate is the CV score |
| Contribution log | A contribution table in the final report | Report task, later |
| Controls on the final architecture | Probably not required; decide when writing the report | Existing v1 controls are disclosed; a re-run stays optional |

DINOv3 licence, checked on 20 Nov:
- **Redistribution is allowed** with two conditions:
  1. ship a copy of the DINOv3 License with the weights;
  2. prominently display "Built with DINOv3" (README / report).
  - Source: Meta's licence page https://ai.meta.com/resources/models-and-libraries/dinov3-license,
    read via search summary.
  - The same text is in timm's mirror,
    https://huggingface.co/timm/vit_small_plus_patch16_dinov3.lvd1689m/blob/main/LICENSE.md.
- **What to do if DINOv3 is chosen:** add that LICENSE.md to `handin/final/` and the notice to its
  README. Bundle the weights; the midway-style run-time download does not work for gated weights.

## 2026-11-02: professor, all labelled data

Owner asked the professor (2026-11-02): the data is only grouped into training and validation; we may use all of
it and split it however we want. This replaces the handout reading of L359 ("fit on training, choose on
development") recorded below. Owner choice (2026-11-02): the quick screen keeps using dev; the final 2-3
candidates are compared by 5-fold cross-validation over all 4191 labelled tiles, with folds built from abutment
neighbourhoods (no fold tests on a neighbour of its training tiles), semi-random and balanced by domain
(urban/rural) and optionally by appearance cluster; the final model trains on all labelled data with the full
input enrichment. No untouched test set remains for the final model; its estimate is the cross-validation score.
Plan: `docs/superpowers/plans/2026-11-02-wave4.md` T10.

Also 2026-11-01 Piazza "FAQs on coding submission" (already acted on for the midway): hardware one 48 GB GPU,
32 GB RAM, 16 cores; asserts on intermediate results; output folders named by refine round (`docs/MIDWAY_HANDIN.md`).

## 2026-11-01: TA reply to our email

Our email (sent by Philipp, 2026-11-01; draft history in `$TEAM/staff_question_2026-11-01.md`) asked four things.
TA reply, verbatim:

> 1. You should also submit your own encoder, or in the script you should show how to download (please check
> piazza announcements as other teams also asked about this). We are using a 48GB GPU so make sure your encoding
> can run on it. You can report the H0 parameters, but we will not judge your performance with that.
> 2. You can pass images to your refiners. Image is also another sort of feature. The idea makes sense and may
> improve substantially on your performance.
> 3. You may count your steps. As I introduced in the project pitch day, you may save whatever you want and pass
> to the next round.
> 4. You can do this clean-up. Usually we call it post-processing and yes they are quite important.

| Question | Answer | What it changes |
|---|---|---|
| Own encoder + own H0: how scored? | Hand in the encoder or a download script; must run on a 48 GB GPU; H0 parameters are reported, not judged | Our DINOv2 + H0 path is eligible. K=0 returns our y0. Encoder A/B (spec W3) and a better H0 (W2) can ship |
| Full-resolution RGB into the refiner? | Allowed ("image is also another sort of feature") | RGB edge branch is open; top new lever for Boundary IoU (`IMPROVEMENT_IDEAS.md` theme F) |
| Step count in the state z? | Allowed ("save whatever you want and pass to the next round") | A step counter in z is legal; the runner still never passes total K |
| Fixed clean-up of the mask? | Allowed, "post-processing ... quite important" | Spec N3 (specks, holes, gaps) can ship |

Not asked (dropped because the handout answers them, see below): test-time augmentation, threshold, ensembles,
Train + Val. Training on all labelled data / cross-validation: answered yes by the professor on 2026-11-02 (section above).
Not asked yet: encoder fine-tuning (LoRA), DINOv3 licence, multi-layer features.

## 2026-11-01: Piazza, "Midway Submissions" (Weicheng Dai) and follow-ups

- Midway Submission (code + checkpoint) and Midway Report are both on Gradescope; due Nov 2, no extension; group
  submission allowed (members can be added later). Staff run the code and publish a leaderboard.
- Code: an inference Python script/CLI that processes a whole folder or a single image and writes the results;
  thorough comments/docs so staff can run it; a conda yml or pip requirements file for a custom environment.
- Output: only the masks are required: **1 = road, 0 = non-road**, same height and width as the input; PNG or
  .npy both accepted. Probabilities, run.json and similar are optional and discarded.
- Encoder weights: upload them, or have the script download the checkpoint. GPU limit 48 GB. Suggested order:
  1. encode everything, 2. release the encoder, 3. run the segmentation. No hard time limit, but must be
  reasonable (1 hour per image is not).
- The staff `cli/` folder is a reference only; any documented inference script is fine. No metric code needed.
- Report: syllabus template; current method and intended future ideas (staff stressed the future ideas).

Our hand-in: `docs/MIDWAY_HANDIN.md`.

## 2026-11-01: handout re-read against our design

Rules that answer questions we had (line numbers in `handout/project_a.tex`):

| Topic | Handout | Consequence |
|---|---|---|
| Test-time flip/rotation averaging | `step` must "call the same core once" (L381); hooks count core calls (L410) | Spec N2 TTA dropped |
| Mask threshold | "The threshold is always 0.5" (L219); evaluation thresholds at p >= 0.5 (L387) | Spec N2 threshold sweep dropped |
| Ensembles | one checkpoint, one shared `model.core`; independent cores not allowed (L169, L379) | Seed ensemble dropped |
| Train + dev for the final | "Fit model weights on training data and choose settings/checkpoints on development data" (L359) | Spec W4 stays Train-only unless staff say otherwise |
| Caps | 5M core / 10M total trainable parameters, 32 GiB training peak, "proposed, pending a staff pilot" (L208) | k_final: core 1.50M, refiner 1.75M, H0 1.03M, peak 24.9 GiB; w3_big core 5.55M was over |
| Required comparisons | K curve, state reset, y0 feedback, retrained no-feedback, one-step and untied controls, one ablation, failures, 3 seeds or bootstrap (L401-405) | Run on v1 only so far; re-run on the final model (KL-100 port) |

Model contract check (2026-11-01, `roadseg/v2.py:V2Refiner.step`, `cli/submission/refiner.py`): image tokens
`fproj(f)`, answer tokens `ytok(unshuffle(tanh(y/4)))` before attention, memory z = grid tokens + 4 learned global
tokens carried between steps, additive fusion, one core call per step, residual logit update
y + 4 tanh(delta/4), no K or step index: all as the handout's Section 3 requires.

## Earlier

- 2026-10-16, professor in writing: pretrained encoders from anywhere are allowed; the staff baseline encoder
  is optional (D002).
- 2026-10-14, professor in person: "the decoder we give is a baseline and very simple and you can and should
  have your own".
