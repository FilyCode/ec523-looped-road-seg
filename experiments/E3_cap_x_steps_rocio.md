# E3 — Cap × steps: does iteration still help when reach is not the limit?

**Author:** rrquiroz  
**Written:** 2026-10-23  
**Status:** Hypothesis and prediction record with explicit timing disclosure

Covers `refiner_v1_cap16k4_s11` and the three comparison cells already trained.

Related files:

- `experiments/E0_refiner_v1_rocio.md`: Control B.
- `experiments/E0_refiner_v1_midway.md`: retrospective main-run record.

The existing prediction section below is preserved as originally drafted. Clarifications to the analysis and interpretation are recorded outside that section.

## What was known when

The numerical predictions and reasoning below were formulated before the author inspected Control B's evaluation artifact, which completed on disk on 2026-10-23 at 10:16.

Control B's results were communicated to the author before this file was committed. The predictions were preserved without adjustment, following the disclosure convention in KL-077.

This is not a claim that all comparison-cell outcomes were unknown at commit time. The new cap-16, multi-step cell had no evaluation artifact at that time.

Control B was subsequently reevaluated from a clean tree at `1b2f2c1`, with bit-identical numbers.

The main-run dev evaluation still requires a clean rerun. Its existing evaluation was run by rrquiroz from the `rocio` branch in job 8199927, with `git_dirty: true` at `81e1e46`. After that branch was rebuilt, the recorded commit became unreachable from any branch.

This issue concerns the evaluation, not the main checkpoint. The checkpoint was trained by phitro from `feat/refiner-v1` at `51c1d34`, which is on `main`. Its training-tree limitations are documented in KL-076.

## Design

This is a two-factor, four-cell comparison using seed 11 for every cell. The architecture is the same; the per-step cap and training schedule differ.

| Per-step cap | One-step training: `step_weights [1.0]` | Multi-step training: `[0.2, 0.2, 0.1, 0.5]`, `p_k6 0.1` |
|---|---|---|
| 4 | Control A: `refiner_v1_k1_s11` | Main: `refiner_v1_s11` |
| 16 | Control B: `refiner_v1_capb_s11` | New cell: `refiner_v1_cap16k4_s11` |

At the primary evaluated step counts, maximum total logit reach is:

- Control A at K=1: 4.
- Main at K=4: 16.
- Control B at K=1: 16.
- New cell at K=4: 64.

Evaluation uses:

- `scripts/qsub/run_eval_capb.qsub`.
- `cli/submission_rrquiroz` for the cap variants.
- Dev manifest: `splits/manifests/dev.json`.
- Stress seed: 1002.
- Ablation: `none`.
- K = 0, 1, 2, 4, 6, and 8.

Comparisons use `scripts/paired_bootstrap.py --compare`, with 2,000 resamples and seed 7.

## Research question

Does multi-step refinement provide less benefit when the per-step cap is larger?

The primary contrast is:

**Interaction = [A(4, new cell) − A(1, B)]
                − [A(4, main) − A(1, A)].**

A negative interaction means the one-step-to-multi-step contrast is smaller at cap 16 than at cap 4.

This comparison tests a cap-by-training-and-evaluation interaction. It does not isolate inference iteration alone, because the one-step and multi-step cells were trained differently.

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

## Clarifications to the preserved prediction

The section above records the original expectations. Its numerical ranges are subjective plausible ranges, not measured confidence intervals.

Several statements need qualification when interpreting the results:

- **Cap 16 is larger, not unconstrained.** Updates remain bounded. Four times the permitted update size does not establish four times the actual error-compounding rate.
- **The approximately 0.01 resolution figure is a planning heuristic.** It was expressed for IoU, not directly estimated for quality A or the four-cell interaction. A predicted effect above that figure is not guaranteed to be resolvable.
- **Cross-cell contrasts include training differences.** A(4, new cell) − A(1, B) is not a within-model K=1-to-K=4 gain.
- **The models sometimes train beyond K=4.** Six-step batches occur with probability 0.1, so K=6 is not wholly outside the training schedule.
- **Reach is not the sole explanation for a one-step model's lift.** Control B also differs from the main model in training curriculum. Its recovery of a large fraction of the baseline-to-main improvement would not, by itself, identify that fraction as caused by reach.
- **Additional seeds estimate training variability more reliably.** They do not guarantee that the underlying seed spread becomes smaller.

These qualifications do not change the original numerical predictions. They limit the strength of the conclusions that can be drawn from the experiment.

## Analysis and decision rule

The primary outcome is the cap-by-step interaction. All other contrasts are secondary and descriptive.

Use the same paired tile resamples across all four cells when calculating the interaction, so the interval preserves their shared evaluation-tile structure.

Report the point estimate and paired 95% bootstrap interval.

### Negative interaction, with the interval below zero

This supports the predicted diminishing-returns pattern on the evaluated checkpoints: the one-step-to-multi-step contrast is smaller at cap 16 than at cap 4.

It is consistent with a contribution from the cap-4 reach bottleneck. It does not independently prove that reach is the mechanism, because training curriculum and maximum total reach also differ.

### Interval containing zero

Report the interaction as inconclusive.

The result may reflect a small interaction, evaluation uncertainty, or variability associated with the trained checkpoints. It does not establish that cap and iteration have independent or additive effects.

### Positive interaction, with the interval above zero

This contradicts the predicted direction: the one-step-to-multi-step contrast is larger at cap 16 than at cap 4.

Report it as evidence against the proposed diminishing-returns pattern for these checkpoints.

### Limits of the bootstrap

The paired tile bootstrap estimates evaluation-set uncertainty conditional on the trained models. It does not estimate training-seed variability.

Neighboring tiles may also be spatially correlated (KL-004), which the ordinary tile bootstrap does not model.

A narrow interval should therefore not be treated as a substitute for replication across seeds. An interval spanning zero is inconclusive, not evidence of an exact null.

Secondary descriptive outcomes are:

- Road IoU.
- clDice.
- Boundary IoU.
- Urban/rural split.
- Stress quality at K=4.
- Strata from `scripts/strata.py`.
- The new cell's full K-curve.

## What would count against the predictions?

The predictions have separate components and should be assessed separately.

1. **Primary interaction:** an interval strictly above zero would contradict the predicted negative interaction.
2. **K-curve shape:** continued improvement through K=8, rather than an early peak followed by decay, would contradict the predicted trajectory.
3. **Positive cap-16 multi-step contrast:** a negative interval for A(4, new cell) − A(1, B) would contradict the predicted +0.0065 advantage.
4. **Stress behavior:** stress quality at or above the main model would contradict the predicted stress disadvantage.

Failure of one component does not automatically falsify every other component. In particular, a negative cap-16 multi-step contrast could coexist with the predicted negative interaction.

Report mixed outcomes directly rather than combining them into a single success or failure label.

## Sanity checks

Before interpreting any comparison, verify:

- Every evaluation directory reports a `baseline_sha256` matching the main run's baseline hash.
- Run parameters confirm `ablation: none`.
- All four cells return the same K=0 predictions and reported A(0) = 0.4646.
- Both cap-16 cells provide a verified `report.json["submission_capb_source_sha256"]`.
- The main-run evaluation has been regenerated from a clean, auditable tree.
- The same manifest, metric implementation, and prediction-to-mask rules are used across cells.

Use the rounded A(0) value as a reporting check, not as a substitute for matching the baseline artifact and predictions.

## Known caveats

### The design is not reach-matched

The new cell has total reach 64 at K=4, compared with 16 for the main model.

The reach-matched comparison is the main model at K=4 versus Control B at K=1, both with maximum total reach 16. Even that comparison retains a training-curriculum difference.

### “Iteration” includes training curriculum

The one-step cells use `step_weights [1.0]`.

The multi-step cells use the weighted four-step schedule and approximately 10% six-step batches.

Cross-cell A(4)-versus-A(1) comparisons therefore combine inference depth with training schedule. A(1, new cell) − A(1, B) holds inference depth and cap fixed and tests the schedule difference, conditional on the trained checkpoints.

### One seed per comparison cell

This four-cell comparison uses seed 11. The main model also has seeds 12 and 13, but A, B, and the new cell currently have only one seed each.

Small contrasts require caution. The approximate 0.003–0.01 IoU seed spread is not a measured uncertainty interval for every A contrast in this experiment.

### Main-run evaluation provenance

The existing main-run evaluation records `git_dirty: true` at `81e1e46`, which is no longer reachable from a branch.

A clean reevaluation is required before final comparisons. The checkpoint itself remains a separate, identifiable artifact trained at `51c1d34`, with the training-tree caveat documented in KL-076.

### Cap-variant source hashes

For the cap-16 cells, use:

`report.json["submission_capb_source_sha256"]`

rather than:

`run.json["submission_source_sha256"]`

as documented in KL-070.

### Configuration checks

`tests/test_config.py` asserts that the new cell differs from the main model only in `name` and `cap`, and from Control B only in the step schedule.

These checks support configuration consistency. They do not remove training randomness or the documented provenance limitations.

## Cost

Training is complete:

- Job 8256508.
- 9,450 steps over 30 epochs.
- Approximately 0.62 GPU-hours.

Evaluation is expected to take approximately 25 minutes for 1,112 dev tiles, based on the measured main-run evaluation time.

## Result

**To be completed from measured artifacts. The prediction section above remains unchanged.**

Use:

`$TEAM/runs/controls_dev/comparisons.json`

or the corresponding `bootstrap.json`, and cite the exact artifact used.

Record:

- A(1, A).
- A(1, B).
- A(4, main), from the clean reevaluation.
- A(4, new cell).
- Primary interaction and paired 95% bootstrap interval.
- Secondary contrasts and their intervals.
- The new cell's measured K-curve.
- Stress quality at K=4.
- Sanity-check outcomes and evaluation provenance.
- Which predictions were supported, contradicted, or inconclusive.
- What the original reasoning missed.

### Control B calibration check

Compare the original expectation:

**A(1, B) ≈ 0.4945**

with Control B's measured A(1).

Report the discrepancy directly. Do not revise the original expectation after seeing the result.

**Measured outcome:** TODO — comparison and bootstrap artifacts required.
