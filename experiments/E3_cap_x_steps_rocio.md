# E3 (rrquiroz) — Cap x steps: does iteration still help when reach is not the limit?

Written: October 23, 2026. 

Covers `refiner_v1_cap16k4_s11` and the three cells already trained.

Related: `experiments/E0_refiner_v1_rocio.md` (Control B), `experiments/E0_refiner_v1_midway.md` (team).

**What was known when:** The numerical predictions and reasoning below were formulated prior to inspecting Control B's evaluation artifact (`refiner_v1_capb_s11`), which had completed on disk at 2026-10-23 10:16. Prior to committing this file, Control B's results were communicated to the author; the predictions below are preserved verbatim as originally drafted and were not adjusted in light of B's numbers (following the disclosure convention in KL-077). The evaluation artifact for `refiner_v1_cap16k4_s11` does not exist at commit time. Control B's evaluation has since been re-run clean (`git_dirty: false` at `1b2f2c1`, numbers bit-identical), making B's artifact citable, whereas the main run's dev numbers (0.4646, 0.5008, 0.4986, 0.4926, 0.4889) are still pending re-evaluation: I ran that evaluation myself from my own `rocio` branch (job 8199927, `git_dirty: true` at `81e1e46`, then that branch's tip), and `81e1e46` is now unreachable from any branch after `rocio` was rebuilt. This concerns the *evaluation* only — the main *checkpoint* is a separate artifact, trained by phitro from `feat/refiner-v1` at `51c1d34`, which is on `main` and whose own dirty tree is recorded as KL-076.

## Design

Two factors, four cells, one seed (11) each. All four are the same architecture; only the per-step cap and the training step schedule differ.

|  | K=1 training (`step_weights [1.0]`) | K=4 training (`[0.2, 0.2, 0.1, 0.5]`, `p_k6 0.1`) |
| --- | --- | --- |
| **cap 4** | control A — `refiner_v1_k1_s11` | main — `refiner_v1_s11` |
| **cap 16** | control B — `refiner_v1_capb_s11` | **this run** — `refiner_v1_cap16k4_s11` |

Total output reach (max logit movement over the evaluated steps): A = 4, main = 16, B = 16, this run = 64.

Evaluation: `scripts/qsub/run_eval_capb.qsub` (cap variants run through `cli/submission_rrquiroz`), dev manifest `splits/manifests/dev.json`, stress seed 1002, ablation `none`, K = 0, 1, 2, 4, 6, 8. Comparisons: `scripts/paired_bootstrap.py --compare`, 2000 resamples, seed 7.

## Question

Does multi-step recurrent refinement improve segmentation accuracy when per-step reach is already unconstrained (cap 16), or was the main run's gain primarily an artifact of circumventing an artificial logit reach bottleneck? The primary contrast deciding this is the interaction: $[A(4,\text{this}) - A(1,\text{B})] - [A(4,\text{main}) - A(1,\text{A})]$.

## Prediction

`A(0) = 0.4646` for every cell and is not a prediction: at K=0 the staff runner returns the untouched baseline sigma(y0), so the cap and the schedule cannot affect it.

**Primary contrast**

The 2×2 interaction is selected as the primary contrast because its predicted magnitude (-0.0115) clears the ~0.01 single-seed resolution limit documented in Philipp's E1 draft (alongside the spatial tile correlation in KL-004), whereas the simple iteration contrast (+0.0065) sits directly within seed-level noise.

| contrast | what it isolates | prediction (subjective 95% plausible range) |
| --- | --- | --- |
| **interaction: $[A(4,\text{this}) - A(1,\text{B})] - [A(4,\text{main}) - A(1,\text{A})]$** | **does iteration help more or less when reach is ample** | **-0.0115 [-0.0180, -0.0050]** |
| $A(4, \text{this}) - A(1, \text{B})$ | iteration, at cap 16 (reach 16 → 64) | +0.0065 [+0.0020, +0.0110] |
| $A(4, \text{main}) - A(1, \text{A})$ | iteration, at cap 4 (reach 4 → 16) | +0.0180 [+0.0130, +0.0230] |
| $A(1, \text{B}) - A(1, \text{A})$ | reach, at one step | +0.0139 [+0.0090, +0.0190] |
| $A(4, \text{this}) - A(4, \text{main})$ | reach, at four steps | +0.0024 [-0.0020, +0.0070] |
| $A(1, \text{this}) - A(1, \text{B})$ | multi-step *training* at fixed cap and fixed inference steps | -0.0035 [-0.0080, +0.0010] |

*Note on reconciliation:* Derived assuming $A(1, \text{A}) \approx 0.4806$, $A(4, \text{main}) = 0.4986$, $A(1, \text{B}) \approx 0.4945$, and $A(4, \text{this}) = 0.5010$.

**This run's own K-curve**

* **Predicted values**: $A(1) = 0.4910$, $A(2) = 0.5015$, $A(4) = 0.5010$, $A(6) = 0.4890$, $A(8) = 0.4780$.
* **Shape**: Peaks early at $K=2$, forms a narrow plateau through $K=4$ ($A(4) = 0.5010$), and exhibits a **substantially steeper post-peak decay** past $K=4$ than the main run (falling by ~0.0235 from $K=2$ to $K=8$, versus the main run's milder drop from 0.5008 to 0.4926). With a cap of 16, unconstrained logit adjustments in ambiguous boundary pixels compound four times faster under recurrent feedback loops, amplifying drift once iterations exceed the training horizon ($K > 4$).

**Stress K=4**

Expected score: **0.4810** (a drop of -0.0079 against the main run's 0.4889). Higher per-step cap leaves the recurrent loop more vulnerable to error amplification and noise accumulation under out-of-distribution stress.

**Reasoning**:

The main run improved from $A(0) = 0.4646$ to peak at $A(2) = 0.5008$ (+0.0362) with total reach 8, settling at $A(4, \text{main}) = 0.4986$ with reach 16. If Control B ($K=1$, cap 16) were to reach approximately $A(1, \text{B}) \approx 0.4945$, it would suggest that logit reach alone recovers the majority (~75–80%) of the main run's lift, while iterative re-evaluation provides the remainder.

Multi-step training distributes supervision across four steps (`[0.2, 0.2, 0.1, 0.5]`), which should encourage the model to reserve decisive adjustments for later steps rather than expending all logit reach on step 1. At inference, this dynamic would yield modest refinement from $K=1$ to $K=4$ ($A(4, \text{this}) - A(1, \text{B}) \approx +0.0065$). The negative interaction term (-0.0115) reflects diminishing marginal returns: iteration should provide strong gains when per-step reach is bottlenecked at 4 ($A(4, \text{main}) - A(1, \text{A}) \approx +0.0180$), but markedly smaller gains when a single step already possesses reach 16.

**Confidence**: **Medium**.

* *What would raise it*: Multi-seed replications ($s12, s13$) across cells A, B, and this run to compress seed spread well below the 0.003–0.010 noise floor.

---

## Decision rule

* **Significant** when the 2000-resample paired tile bootstrap CI95 excludes 0.
* **Primary quantity**: The interaction $[A(4,\text{this}) - A(1,\text{B})] - [A(4,\text{main}) - A(1,\text{A})]$. All other contrasts in the table are secondary and descriptive to prevent uncontrolled false discovery across multiple comparisons.
* **Resolution floor note**: With single-seed evaluation, seed variance is roughly 0.003–0.010 in IoU (Philipp's E1), while paired bootstrap resamples omit spatial correlation across adjacent tiles (KL-004). While the primary interaction (-0.0115) is large enough to be resolved, secondary contrasts like $A(4, \text{this}) - A(1, \text{B}) = +0.0065$ sit below this floor. A bootstrap CI95 straddling zero on the secondary contrast must be treated as statistically unresolvable under the single-seed design rather than evidence of an exact null effect.
* **Interpretation triad**:
* **Negative and significant ($CI95 < 0$)**: Confirms diminishing returns to iteration. Iteration provides significantly less lift once reach constraints are relaxed, verifying that a major component of the main run's multi-step gain was overcoming the artificial cap-4 reach bottleneck.
* **CI95 containing 0 (Inconclusive)**: The iteration benefit is additive/independent of the cap, or single-seed variance renders the interaction effect unresolvable at this sample size.
* **Positive and significant ($CI95 > 0$)**: Falsifies the diminishing returns model; indicates that iteration becomes *more* effective when per-step logit reach is unconstrained.


* **Secondary, descriptive only**: road IoU, clDice, boundary IoU, urban/rural split, stress K=4, and the strata from `scripts/strata.py`.

---

## What would falsify it

The prediction will be falsified if:

1. The primary interaction $[A(4,\text{this}) - A(1,\text{B})] - [A(4,\text{main}) - A(1,\text{A})]$ yields a bootstrap CI95 strictly greater than 0, indicating iteration helps more at cap 16 than at cap 4.
2. The K-curve demonstrates monotonic improvement through $K=8$ ($A(8) > A(4) > A(2)$) rather than an early peak and steep decay, disproving the vulnerability of cap-16 updates to recurrent error compounding.
3. The secondary iteration contrast $A(4, \text{this}) - A(1, \text{B})$ is negative and significant with CI95 strictly below 0, indicating multi-step iteration actively damages representations when per-step reach is ample.

**Sanity checks that must hold for the evaluation to be valid**:

* Every eval dir must report `baseline_sha256` matching the main run's baseline hash.
* Run parameters must confirm `ablation: none`.
* $A(0) = 0.4646 \pm 0.0000$ across all four evaluated directories.
* `report.json["submission_capb_source_sha256"]` must be present and verified for both cap-16 cells (`refiner_v1_capb_s11` and `refiner_v1_cap16k4_s11`).

---

## Known caveats (documented facts, not predictions)

* **The design is not reach-matched.** This cell has reach 64 against the main run's 16; the handout asks for the mismatch to be reported, not claimed away. The reach-matched pair is main (16) vs control B (16).
* **"Iteration" here includes the training curriculum.** The K=1 cells train with `step_weights [1.0]`; the K=4 cells train with the weighted four-step schedule and 10% six-step batches. A(4) − A(1) across cells therefore mixes inference steps with how the model was trained. `A(1, this) − A(1, B)` is the contrast that isolates the curriculum alone.
* **One seed per cell.** The main run has three (s11, s12, s13); A, B and this cell have one. Seed spread at this scale is roughly 0.003–0.01 in IoU, so a contrast below about 0.01 cannot be resolved by a tile bootstrap alone (`KNOWN_LIMITATIONS.md` KL-004: the bootstrap also does not model spatial correlation between tiles).
* **The main run's existing dev *evaluation* has compromised provenance** (the checkpoint itself does not): `$TEAM/runs/eval_refiner_v1_s11_dev/report.json` records `git_head 81e1e46` with `git_dirty: true`. I ran that job (8199927) from my own `rocio` branch, whose tip was then `81e1e46`; after `rocio` was rebuilt that commit is reachable from no branch, local or remote, so the recorded hash cannot be checked out by anyone. Any contrast against the main run needs it re-evaluated from a clean tree first. The checkpoint is separate and auditable: trained by phitro from `feat/refiner-v1` at `51c1d34` (on `main`; that tree's uncommitted edits are KL-076).
* **Cap-16 runs report the wrong submission hash in `run.json`** (KL-070): use `report.json["submission_capb_source_sha256"]`, not `run.json["submission_source_sha256"]`.
* Config equality is pinned by test, not by inspection: `tests/test_config.py` asserts this cell differs from the main run only in `name` and `cap`, and from control B only in the step schedule.

## Cost

Training: 0.62 GPU-h, done (job 8256508, 9450 steps / 30 epochs).

Evaluation: about 25 min on 1112 dev tiles, from the measured main-run eval.

---

## Result <!-- filled after evaluation; nothing above this line changes -->

<TODO, rrquiroz: outcome by the decision rule above, the number cited from
`$TEAM/runs/controls_dev/comparisons.json` or `bootstrap.json`, and what the reasoning missed if
the prediction was wrong. Also record the calibration check: predicted A(1, B) ~ 0.4945 against the
measured value.>