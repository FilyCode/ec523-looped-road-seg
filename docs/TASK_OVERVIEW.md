# Task overview (11 Nov 2026)

> HISTORICAL snapshot (11 Nov 2026): written before the recipe freeze. For the final model read PROJECT_STATE.md and docs/REPORT_FACTS.md section 0.

One page on everything we planned: what each task is, whether we know how to do it, who did it or owns it, and
where it stands. Split at the midway report (submitted 2 Nov 2026). Details live in the linked files;
this page only points to them.

**Status words:** **Done** · **Running** (jobs on the cluster now) · **Open** (has an owner, not done) ·
**Planned** (agreed, not started) · **Dropped** (decided against, with the reason).
**"How known?"**: **Yes** = the method and the code exist; **Partly** = the method is clear but code or a
decision is missing; **No** = still needs research or a decision.

Names: Philipp, Rocio, Tzu-tong (Tony). "Team" = all three.

---

## Part 1 — Before the midway (until 2 Nov)

### 1.1 Setup and data

| Task | Who | Status |
|---|---|---|
| Repo layout, environment, test suite (D001, D005) | Philipp | Done |
| Frozen DINOv2-B/14 encoder as feature source (D002) | Philipp | Done |
| Split: train 2522 / dev 1112 / holdout 557 tiles (D003) | Philipp | Done |
| Feature cache, data audit and memory table (gate G1, D007) | Philipp | Done (16 Oct) |
| End-to-end check from your own account (gate G2) | each member | Philipp done, Rocio done; Tony open |

### 1.2 Model

| Task | Who | Status |
|---|---|---|
| First-guess head H0 (the K=0 mask the loop starts from) | Philipp | Done |
| Refiner v1: one small core applied K times (D004) | Philipp | Done |
| Screens of refiner variants, waves 1–3 (D018, D021) | Philipp | Done (`docs/SCREEN_RESULTS.md`) |
| Midway model = "strip" refiner, seed 13 (D020) | Philipp | Done, submitted |

### 1.3 Controls and experiments (does the loop actually help?)

| Task | Who | Status |
|---|---|---|
| Control A: the same model trained with one step only (D006) | Philipp | Done |
| Control B: one step with a 4× larger update limit (cap 16) | Rocio | Done |
| Control C: 4 separate cores instead of one shared core | Philipp | Done |
| Control 2c: no mask feedback between steps | Philipp | Done |
| E0 / E0b and E3 (step cap × number of steps) | Rocio | Done; result text open |
| E1 (thin roads, token width) and E2 (regions, stress inputs) | Philipp | Done; result text open |
| Empty first guess on rural tiles (KL-018): a detection failure, not a label error | Rocio | Done |

---

## Part 2 — After the midway (2 Nov until now)

### 2.1 Done

| Task | Result in one line | Who |
|---|---|---|
| Wave 4: every allowed idea, cheapest first (D025, D026) | Grid flips, RGB readout and colour changes kept; others not better | Philipp |
| RGB image as an extra input to the readout (D031) | Kept: part of the current recipe | Philipp |
| Input changes during training (D027, D032) | Colour only, plus grid flips | Philipp |
| Post-processing of masks (D029; again on 11 Nov, KL-133) | No lever: ship raw masks | Philipp |
| Use of all labelled data; 5-fold cross-validation (D030, D033) | Built and run on 4191 tiles | Philipp |
| Region folds without leaks between neighbouring tiles (D028) | Built | Philipp |
| Encoder comparison: DINOv2 vs DINOv3 vs last 4 layers (D035) | No switch: DINOv2 stays | Rocio |
| Spatial bootstrap: error bars that respect neighbouring tiles (KL-004) | Built: plain intervals were about 2× too narrow | Rocio |
| Short loop screen (D037, on her branch): delta gate, random K up to 8, clDice from step 2 | clDice from step 2 is the only candidate; write-up open | Rocio |
| First-guess head with clDice mix (D036, D038, on her branch) | Better head, but the refiner on it scored −0.42 | Rocio |
| Eval check from your own account | Reproduces the reference score exactly (51.724) | Tony |
| Team handbook (`docs/HANDBOOK.html`) | Pushed | Philipp |
| Rule for loop experiments (D039) | Not worse on the total score AND better loop gain K1→K4 than the controls | Philipp (owner decision) |
| Window-4 attention re-test on the current recipe | +0.17 from one seed only: noise, not adopted | Philipp |
| Pinholes: small gaps inside predicted roads (KL-094) | The K1→K4 gain is real; most of the K4→K8 drop is holes | Philipp |
| Why dev loss rises while the score holds (KL-129) | Overconfidence in the Lovász loss, not worse masks | Philipp |
| Fold-0 per-tile check (KL-128) | Losses come from tiles with no road where the loop draws roads | Philipp |

### 2.2 Running now (Philipp, branch `feat/w5-philipp`)

| Task | How known? | Status |
|---|---|---|
| Schedule test: 30-epoch plan stopped at epoch 15 / 22 (decides the stop rule, KL-127) | Yes | Epoch 15 done, epoch 22 running |
| Keep tiles with no road empty (KL-133): 10 training arms + 3 controls, 3 seeds each | Yes (built, tested) | Running (36 runs) |
| More road-free examples in training ("road blanking"): more empty tiles, 2×2 mosaics | Yes (built, tested) | Running (6 runs) |
| Loss mix: less Lovász; Lovász only on the last step | Yes | Running (in the 36 runs) |
| Confidence probe: how many wrong pixels the loop could still flip in one step | Yes | Running |
| SAM optimiser (flatter minima) and step self-distillation | Yes (built, tested) | Smoke test running |

### 2.3 Open (owner named)

| Task | Who | How known? |
|---|---|---|
| Stress tests: score the current recipe under shadow, occlusion, blur, JPEG, noise… per K and domain | Tony | Yes (`scripts/run_eval.py`) |
| Research on loop improvements: ranked list with citations and cost | Tony | No (research task) |
| G2 check from own clone | Tony | Yes (`scripts/qsub/g2_smoke.qsub`) |
| Merge `main` into `feat/refiner-rrquiroz` (3 conflicts; renumber her KL-126 to KL-132) | Rocio | Yes |
| Fix `scripts/w3_arms.py` reading a file in Rocio's account (breaks tests for others) | Rocio | Yes |
| Write the D037 results into DECISIONS | Rocio | Yes (numbers computed) |
| Encoder and first-guess head (own track) | Rocio | Partly |
| Stop rule for the final run: which 1-SE rule / which epoch (KL-127) | Philipp, owner decision | Partly: waits on the schedule test |
| How the hand-in feeds RGB to the staff runner (KL-131) | Philipp | Partly: allowed by the TA, not built |
| Other architectures: pick candidates, one owner each | Team | No |

### 2.4 Planned for the final package (model 5 Dec, presentation and report 10 Dec)

| Task | Who | How known? |
|---|---|---|
| Final recipe from wave 5, trained on all labelled data | Philipp | Partly: recipe and stop rule open |
| One holdout comparison: final vs midway model (D034) | Philipp | Yes |
| Required diagnostics re-run on the final model | Philipp | Yes |
| Clean environment rebuild and re-freeze (D005, O4) | unowned (proposed Tony) | Yes |
| Fresh offline run of the exact staff command, all K | Team | Yes |
| Run manifest, parameter table, method diagram | Team | Yes (scripts exist) |
| Result sections E0b/E3 (Rocio) and E1/E2 (Philipp); experiment headers (KL-077) | Rocio, Philipp | Yes |
| Contribution log (required in the report) | Team | Yes |
| Report and slides in the course templates; AI-use disclosure | Team | Yes |
| Leaderboard submission; nominate one checkpoint | Team | Partly: policy from staff |

### 2.5 Dropped (and why)

| Idea | Why |
|---|---|
| Test-time flips, threshold tuning, seed ensembles | Not allowed: one core call per step, threshold 0.5, one checkpoint |
| Multi-GPU training | No advantage in the main track (handout) |
| Mask post-processing | Measured twice: no gain on dev |
| Pixel rotations/mirrors, extra copies per tile, step counter, window 4 | Not better than the current recipe |
| Training against the stress perturbations | Stress quality is only about 0.005 below clean, so ≤ 0.1 points to win |

---

## Where to read more

- To-do with boxes to tick: `docs/TEAM_TODO.md`
- Ideas and their status: `docs/IMPROVEMENT_IDEAS.md`
- Open limitations (KL-…): `docs/KNOWN_LIMITATIONS.md`
- Decisions (D…): `DECISIONS.md`
- Who owns which lane and timeline: `docs/TESTING_REDISTRIBUTION.md`
- Getting started: `docs/HANDBOOK.html`, `docs/GETTING_STARTED.md`
