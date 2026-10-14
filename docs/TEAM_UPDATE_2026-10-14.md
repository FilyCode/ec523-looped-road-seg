# Team update — 14 Oct 2026

Hi both, this is a short catch-up on what happened in the last few days, what we decided,
and what comes next. It takes about five minutes to read. The details are in the linked
files if you want them.

## What happened

**1. Our shared Python environment broke, and we fixed it.**
Someone ran `conda install torchvision` in the shared env. Conda quietly swapped the GPU build
of PyTorch for a CPU-only build and upgraded numpy, so training would have run on the CPU.
The fix is on branch `fix/env-cuda-guard`:
- versions are pinned (`environment.yml`), and torchvision/timm come from pip so conda cannot
  replace torch again;
- `env/check_env.py` checks the env and fails loudly if torch is not the CUDA build;
- `env/build_env.qsub` now always builds a fresh env (the old one is moved aside, not deleted).

The env is rebuilt and works: `/projectnb/ec523kb/students/phitro/envs/ec523-roadseg`
(torch 2.6.0 with CUDA 12.4). **Please never `pip install` or `conda install` into it by
hand.** If you need a package, add it to `environment.yml` and rebuild.

Rocio, your branch `rocio` changes the CPU/memory request in `env/build_env.qsub`. It touches
different lines from the fix, so the two should merge cleanly.

**2. We looked at the data.**
Train has 2,522 tiles and Val has 1,669 (Urban 677, Rural 992). Roads are rare: about 9 % of
the pixels in urban tiles and only 2 % in rural ones. 36 % of rural tiles have no road at all.
Rural roads are thin, with a typical width of about 14 pixels. That is narrower than one
16-pixel patch of the encoder, which matters for how we design the refiner.

**3. We tested two frozen encoders, because the staff encoder is not out yet.**
On a quick test (400 Train tiles for training, 300 Val tiles for scoring, one run each):

| Encoder (frozen) + small head | Quality A | Road IoU | Boundary IoU |
|---|---|---|---|
| DINOv2-B/14 | 0.454 | 0.540 | 0.060 |
| ConvNeXt-T | 0.412 | 0.489 | 0.050 |

(Numbers from `scratch/probe/probe_results.json`, job 8059822. One run on a subset, so treat
them as a rough guide only.)

The boundary score is very low for both. The cause is that the first guess is made on a
coarse 64×64 grid and then blown up to 1024×1024, so edges come out blurry. This is exactly
where a refiner that works at full resolution can help.

## What we decided

- **Encoder:** frozen DINOv2 plus a small head. Together they make the first guess (`y0`).
  Philipp talked to the professor: the staff baseline will be simple, and teams can and
  should build their own. So K=0 will most likely be *our* first guess. One open point:
  we're not yet sure a publicly pretrained encoder like DINOv2 is allowed. We'll ask in the
  Q&A. The staff encoder comes out with the midway validation on Nov 2.
- **If we have to switch encoders:** the refiner code works with any encoder, but a trained
  refiner does not carry over. We would re-run the feature cache and retrain, which takes
  about a day on the GPU.
- **Compute:** there is probably no hard cap, but runs should stay reasonable (hours, not
  days) and fit on one 48 GB GPU. The model always gets full 1024×1024 tiles.
- **Validation split:** Val is split by tile into `dev` (2/3, for tuning) and `holdout`
  (1/3, opened only for the midway and final numbers). Train is only for training. The 300
  Val tiles from the encoder test always go into `dev`, because we already used them to make
  a decision.
- **Shared folder for big files:** `/projectnb/ec523kb/students/phitro/team_shared/`
  (features, weights, run outputs). Only the three of us can write to it; the rest of the
  class cannot see it.
- **How we work as a team:** Philipp builds one reference version end to end. You are very
  welcome to build your own variant of any part, reuse pieces of ours, test and review.
  Every version is scored with the same command on the same data, and then we pick the
  best one together (or combine the best parts).

## The plan up to midway (Nov 2)

The design is in `docs/superpowers/specs/2026-10-14-refiner-v1-design.md` and the
step-by-step plan is in `docs/superpowers/plans/2026-10-14-refiner-v1.md`. In short:

1. Commit the dev/holdout split and the staff-format manifests.
2. Run the frozen encoder once over all tiles and save the features in the team folder
   (about 26 GB), so training does not rerun the encoder every time.
3. Train the small first-guess head (H0). We also train two "half" versions of it, so the
   refiner always learns from first guesses on tiles that head never saw (otherwise the
   guesses it practises on would be unrealistically good). And we train one H0 with the
   same loss as the refiner, so we can tell whether the loop helps or just the better loss.
4. One command, `scripts/run_eval.py`, scores any checkpoint at K = 0, 1, 2, 4, 6, 8 plus
   the stress test, using the unmodified staff code. Use it for every version we compare.
5. The refiner itself: it reads the current guess at full detail, runs a small
   window-attention transformer on the 64×64 grid, and writes a full-resolution correction.
   The same block is reused at every step, as the course requires.
6. Checks before the real training: exact repeatability (K=2 must equal the first two steps
   of K=4, bit for bit), memory on one L40S, and overfitting 8 tiles.
7. Midway run: we write down our prediction first, then train, score on `dev`, look at the
   best and worst tiles, and open `holdout` once.

**How we'll know the loop actually helps.** "K=4 beats K=0" alone isn't enough, because a
second trained head could beat a weak first guess without any looping. So we also check:
- K=4 against K=1 of the *same* model, with a confidence interval;
- two switches built into the staff runner: wiping the refiner's memory between steps, and
  feeding back the first guess instead of the latest one. If looping matters, both should
  hurt;
- our refiner against the H0 trained with the same loss.

A note on boundary IoU: earlier we thought blurry upsampling caused the low score. A review
showed that's only a small part of it. Most of the expected gain is in road IoU and in
connecting roads (clDice), where the first guess misses a lot, especially rural roads.

## What we need from you

1. **Check you can open the team folder:** `ls /projectnb/ec523kb/students/phitro/team_shared`
   and tell Philipp if you get "Permission denied".
2. **Review the env-fix pull request:**
   https://github.com/FilyCode/ec523-looped-road-seg/pull/1
3. **Read the design** (the spec above, about 10 minutes) and say if anything looks wrong
   or if you want to own a part, for example the loss, the evaluation script or your own
   refiner variant.
4. **Midway report (Nov 2):** a short overview, 1–2 pages, of what we plan and what we've
   done. We write it ourselves. Let's split it up once the first numbers are in.
5. Any **questions for staff** you want added. Already on the list: is a pretrained
   encoder allowed, and what will the staff encoder's features look like?

A reminder of the course AI rule: AI helps with code and research, but **we write the report
and slides ourselves**, and each of us must be able to explain every line we submit.
