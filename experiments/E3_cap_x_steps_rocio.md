# E3 — Cap × steps: does iteration still help when reach is not the limit?

**Author:** rrquiroz  
**Written:** 2026-10-23  
**Status:** Evaluated (matched analysis recorded 2026-10-24; sensitivity checks 2026-10-25)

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

The main-run dev evaluation was also reevaluated from a clean tree (`refiner_v1_s11/eval_dev/report.json` at git head `a544025`, `git_dirty: false`). This clean run supersedes the orphaned evaluation run by rrquiroz from the `rocio` branch in job 8199927 (`git_dirty: true` at `81e1e46`), whose commit became unreachable after branch rebuilding. The comparison analyses recorded below draw their main term directly from this clean `a544025` directory.

This provenance issue concerned the evaluation, not the main checkpoint. The checkpoint was trained by phitro from `feat/refiner-v1` at `51c1d34`, which is on `main`. Its training-tree limitations are documented in KL-076.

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

- [x] Every evaluation directory reports a `baseline_sha256` matching the main run's baseline hash.
- [x] Run parameters confirm `ablation: none`.
- [x] All four cells return the same K=0 predictions and reported A(0) = 0.4646.
- [x] Both cap-16 cells provide a verified `report.json["submission_capb_source_sha256"]`.
- [x] The main-run evaluation has been regenerated from a clean, auditable tree (`refiner_v1_s11/eval_dev/report.json` at git head `a544025`, `git_dirty: false`).
- [x] The same manifest, metric implementation, and prediction-to-mask rules are used across cells.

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

This four-cell comparison uses seed 11 for all four cells. The main model also has seeds 12 and 13, but A, B, and the new cell currently have only one seed each.

Small contrasts require caution. The approximate 0.003–0.01 IoU seed spread is not a measured uncertainty interval for every A contrast in this experiment.

### Main-run evaluation provenance

The historical main-run evaluation artifact recorded `git_dirty: true` at `81e1e46`, which was unpushed and became unreachable after the branch was rebuilt. This has been resolved: the main run was cleanly reevaluated in `refiner_v1_s11/eval_dev/report.json` at git head `a544025` with `git_dirty: false`. That clean evaluation forms the basis of all comparisons below. The checkpoint itself remains a separate artifact trained at `51c1d34`, with the training-tree caveat documented in KL-076.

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

Evaluation completed on 1,112 dev tiles (~25 minutes).

---

## Result

### Summary of measured metrics

Evaluation executed via `scripts/qsub/run_eval_capb.qsub` on 1,112 dev tiles. Comparisons cited from `analysis_2026-10-24/e3_interaction.json` (paired tile bootstrap with 2,000 resamples, seed 7, using clean main evaluation `a544025`):

- **Control A** (`refiner_v1_k1_s11`): $A(1) = 0.4951$
- **Control B** (`refiner_v1_capb_s11`): $A(1) = 0.4994$
- **Main run** (`refiner_v1_s11`, clean `a544025`): $A(1) = 0.4988$, $A(4) = 0.4986$
- **New cell** (`refiner_v1_cap16k4_s11`): $A(1) = 0.4969$, $A(4) = 0.4949$

### Primary contrast: Matched-seed 2×2 interaction

* **Measured point estimate (full precision):** **−0.0079**  
* **Paired tile bootstrap CI95:** **[−0.0126, −0.0034]**  
* **Statistically significant:** **Yes** (excludes 0)  
* **Outcome relative to decision rule:** Falls strictly inside the predicted subjective range of `[-0.0180, -0.0050]`. By the decision rule triad, this lands on the first branch (**negative and significant**): it confirms the diminishing-returns pattern, showing that multi-step iteration provides less lift when per-step reach is ample (cap 16) than when per-step reach is constrained (cap 4).

### Single-term seed sensitivity checks (2026-10-25)

The factorial 2×2 design is strictly seed-matched across all four cells at seed 11. To probe the sensitivity of this interaction to main-run seed variation alone, single-term substitutions were run swapping only the main term (`refiner_v1`) to seeds 12 and 13 while holding the other three cells fixed at seed 11:

| Artifact | cap16k4 | Control B | Main term | Control A | Interaction | CI95 | Significant |
|---|---|---|---|---|---|---|---|
| `e3_interaction.json` | s11 | s11 | **s11 (matched)** | s11 | **−0.0079** | [−0.0126, −0.0034] | Yes |
| `e3_interaction_s12.json` | s11 | s11 | **s12** | s11 | **−0.0041** | [−0.0086, +0.0002] | No |
| `e3_interaction_s13.json` | s11 | s11 | **s13** | s11 | **−0.0018** | [−0.0061, +0.0027] | No |

**Interpretation:** These are not true seed replications of the four-cell factorial (which would require retraining A, B, and the new cell at seeds 12 and 13, requiring six new training runs). Rather, they demonstrate that the interaction magnitude (-0.0079) is comparable in scale to main-run seed variation (~0.003–0.006). Swapping only the main-run checkpoint shifts the point estimate toward zero and widens the CI across the zero boundary. While the matched-seed contrast is statistically robust, declaring the interaction a general architecture property requires full multi-seed factorial replication.

### Contrast scoring table

*Note: Individual cell differences below are computed from 4-decimal rounded A values; the paired bootstrap calculation for the matched interaction from full-precision tile counts yields −0.0079.*

| Contrast | Actual | Predicted | Plausible range | Status |
|---|---|---|---|---|
| **Interaction (primary)** | **−0.0080** | **−0.0115** | **[−0.0180, −0.0050]** | **In range (Supported)** |
| $A(1, \text{this}) - A(1, \text{B})$ | −0.0025 | −0.0035 | [−0.0080, +0.0010] | In range (Supported) |
| $A(4, \text{this}) - A(1, \text{B})$ | −0.0045 | +0.0065 | [+0.0020, +0.0110] | Outside (Wrong sign) |
| $A(4, \text{main}) - A(1, \text{A})$ | +0.0035 | +0.0180 | [+0.0130, +0.0230] | 5× too large |
| $A(1, \text{B}) - A(1, \text{A})$ | +0.0043 | +0.0139 | [+0.0090, +0.0190] | 3× too large |
| $A(4, \text{this}) - A(4, \text{main})$ | −0.0037 | +0.0024 | [−0.0020, +0.0070] | Outside |

**Pattern of misses:** Two contrasts landed inside their predicted ranges, including the primary interaction. The remaining contrasts show a clear and consistent bias: the original reasoning overestimated the magnitude of both reach and iteration effects by a factor of 3× to 5×.

### Measured K-curve and stress performance

- **Measured K-curve for `refiner_v1_cap16k4_s11`:**
  - $A(1) = 0.4969$
  - $A(2) = 0.4951$
  - $A(4) = 0.4949$
  - $A(6) = 0.4918$
  - $A(8) = 0.4883$
- **Shape trajectory:** The run peaks immediately at $K=1$ ($0.4969$) rather than the predicted $K=2$. From $K=2$ to $K=8$, it declines by $0.0068$ (or $0.0086$ from its own $K=1$ peak). Compared to the main run's $K=2 \to K=8$ drop of $0.0082$, the cap-16 multi-step model decays more gently from $K=2$, disproving the predicted steep collapse of $0.0235$. When trained with multi-step supervision, cap 16 maintains greater loop stability than hypothesized.
- **Stress at K=4:** Actual score is **0.4869** versus the predicted 0.4810 (a delta of −0.0020 against main's 0.4889, rather than the predicted −0.0079 drop). The direction of vulnerability was correct, but the predicted degradation was 4× too pessimistic.
- **Control B calibration:** Predicted $A(1, \text{B}) \approx 0.4945$; actual measured value is **0.4994** (a discrepancy of +0.0049).

### Diagnostic

1. **Underestimating single-step capability at cap 16:** Control B achieved $0.4994$ in a single step, matching the main run's multi-step performance ($0.4988$ at $K=1$, $0.4986$ at $K=4$). Large logit reach in a single forward pass leaves negligible residual error for iterative steps to correct.
2. **Multi-step training at cap 16 incurs test-time drift:** Rather than providing a +0.0065 gain, four steps on the new cell actually decreased quality relative to Control B's single step ($A(4,\text{this}) - A(1,\text{B}) = -0.0045$). Additional iterations dilute accuracy when the single step is already saturated.
3. **Overestimating recurrent divergence:** While unregularized single-step models collapse when iterated (Control B plummets to 0.2712 at $K=2$), multi-step training effectively regularized the dynamics, preventing rapid divergence even at cap 16.
---

## Three-seed matched replication (2026-11-09, jobs 8530097 / 8536731)

The result above rests on one training run per cell. KL-003 names this as E3's specific weakness, and the
only robustness check then possible was substituting the *main* term, which already shrank the interaction
2-4x. Controls A, B and cap16k4 were therefore trained at seeds 12 and 13 (6 runs, ~2 GPU-h, all from a
clean tree at `5d7d55d`), so the interaction can be computed **matched**: every cell at its own seed,
nothing substituted. Each is computed twice -- the plain tile bootstrap, and the KL-004 cluster bootstrap
over abutment components.

Artifacts: `$TEAM/runs/analysis_2026-11-09_rrquiroz_e3_seeds/e3_interaction_s1{1,2,3}_{tile,block}.json`.

| seed | interaction | tile CI95 | excl. 0 | block CI95 | excl. 0 | widening |
|---|---|---|---|---|---|---|
| s11 | **−0.0079** | [−0.0126, −0.0034] | yes | [−0.0150, −0.0030] | yes | 1.31x |
| s12 | **+0.0026** | [−0.0009, +0.0061] | no | [−0.0015, +0.0061] | no | 1.08x |
| s13 | **−0.0044** | [−0.0083, −0.0006] | yes | [−0.0079, −0.0011] | yes | 0.88x |

Negative on **2 of 3** seeds; the interval excludes zero on 2 of 3; mean **−0.0033**.

### Verdict

**The interaction does not meet the project's own 3/3 sign rule.** It reproduces at s11, is weaker at s13,
and **reverses sign at s12**. The honest reading is that the cap x steps interaction measured here is a
single-seed effect, not an established property of the architecture. The s11 figure of −0.0079 should not
be quoted on its own.

This is the strongest available form of the test: all four cells matched at their own seed, twelve clean
training runs behind it instead of four. The design, the pre-registration and the arithmetic are unchanged
and all hold; what fails is the generalisation across training runs, which is exactly what KL-003 warned
about for this experiment.

### What the cluster bootstrap did, and did not, do

I expected KL-004 to widen these intervals the way it widened A(4)−A(0) (2.05-2.17x) and push s11 across
zero. **It did not.** Widening is 1.31x / 1.08x / 0.88x -- at s13 the cluster interval is slightly
*narrower*. The reason is structural and worth keeping: all four terms are drawn on the same tiles, so the
spatially correlated component largely cancels in a difference-of-differences. Clustering bites hardest on
a single pooled quantity and least on a contrast like this one.

So the two threats to this result were independent, and only one of them landed. E3 is **more** robust to
spatial correlation than expected, and still fails -- on seeds, not on resampling. Reporting both matters:
"survives KL-004" is true and would be misleading on its own.
