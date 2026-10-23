# E2: Does looping repair local corruption, and does it add false road pixels?

**Status:** First hypothesis draft for team review  
**Date:** 2026-10-22

## Research question

Does additional looping preferentially recover roads within corrupted image regions, rather than simply improving predictions across the tile? If so, does this recovery also increase false-positive road predictions where no road exists?

This is an inference-only experiment using existing trained checkpoints.

## Rationale

Stress performance contributes 20% of the score, and the handout explicitly raises shadows and over-connection as possible behaviors. However, the current evaluation lacks stress predictions at K=0 and metrics restricted to the corrupted rectangle (KL-022).

Because the effect of corruption on y0 is small and localized, whole-tile scores may conceal meaningful repair. Testing the mechanism therefore requires separate measurements inside the affected region and elsewhere in the tile.

The stress families are:

- **Occlusion:** a rectangle covering 0.5–2% of the tile, filled with the median color.
- **Shadow:** a rectangle covering 4–12% of the tile, with RGB values scaled by 0.3–0.6.
- **Blur:** Gaussian blur with sigma of 1–2 pixels over the whole tile (no rectangle).

The frozen encoder receives corrupted RGB, so both y0 and the image features can lose local evidence. Any recovery must use the remaining evidence and surrounding context.

## Hypothesis

Additional loop steps preferentially repair road predictions in corrupted regions, with the largest gain under occlusion, a smaller gain under shadow, and little gain under blur.

We expect K=4 to outperform K=0 and K=1 more strongly inside the corrupted region than outside it. Blur should show limited repair because its spatial scale is small relative to the 16-pixel token width. This is a proposed explanation to test, not an assumption that blur cannot affect the encoder.

The same contextual completion mechanism may also introduce false road pixels. In occlusion boxes with no ground-truth road in or within 32 pixels of the box, K=4 should produce more false-positive pixels than K=1.

## Preliminary numerical expectations

These are subjective pre-evaluation expectations, not results, confidence intervals, or power estimates.

| Measurement | Expected change |
|---|---|
| Occlusion: in-box IoU, K=0 to K=4 | +0.03 to +0.12 |
| Shadow: in-box IoU, K=0 to K=4 | +0.01 to +0.05 |
| Blur: whole-tile IoU, K=0 to K=4 | 0.00 to +0.015 |
| Outside-box IoU, K=0 to K=4 | Approximately +0.01 to +0.03 |
| Control A: in-box K=0-to-K=1 gain relative to the main arm's K=0-to-K=4 gain | Approximately 40–80% |
| Road-free occlusion boxes: false-positive pixel-rate increase, K=1 to K=4 | Approximately 0.5–3 percentage points |

For occlusion, the working expectation is an in-box gain at least twice the out-of-box gain.

The subjective likelihood judgments are approximately:

- 75% that occlusion produces a larger repair gain than blur.
- 65% that the paired interval for the occlusion in-box K=0-to-K=4 gain excludes zero.
- 40% that the predicted false-positive increase is detectable.

These judgments express different levels of confidence in the predictions; they are not formal statistical probabilities.

## Experimental design

Generate dev-stress predictions at K = 0, 1, 2, and 4 for the existing trained checkpoints. The current pipeline produces only K=4 stress predictions.

Read corruption coordinates from the `rectangle_xywh` field written by `cli/make_stress.py`.

Define two regions:

1. **Affected region:** the corruption rectangle expanded by 32 pixels (2 tokens).
2. **Outside region:** the rest of the tile, excluding the affected region.

Also retain measurements for the original, unexpanded rectangle so the result does not depend solely on the margin.

Use identical stress examples across loop depths and models. Do not regenerate corruption independently for each comparison.

Compare the main model with the available controls:

- **Control A, trained for K=1 (compared at K=1):** tests whether a single-step control achieves the same local recovery as the main model at K=4.
- **Control 2c, without feedback:** tests whether answer feedback is needed for recovery. Note that 2c can move a pixel at most 4 logits away from y0.
- **Control B, when available:** addresses the alternative explanation based on reach.

For each control, calculate gains against its corresponding K=0 prediction on the same stressed inputs.

## Metrics

Report pooled IoU, clDice, precision, and recall by stress family, loop depth, and region. Split examples according to whether the original corruption box contains ground-truth road.

Skeletons are computed on the full tile and counted inside each region, the same way at every K (D012).

For road-free boxes, use:

- False-positive road-pixel count per box.
- False-positive pixel rate: predicted road pixels divided by the valid pixels in the box.

Do not use precision as the primary outcome in road-free boxes. With no ground-truth road, there can be no true positives: precision is zero when positive predictions exist and undefined when none exist.

An increase in false-positive pixels is a cost of repair, but it is not by itself proof of a false bridge. A specific over-connection claim would require a separate connectivity-based measurement.

## Analysis and interpretation

The primary repair contrast is occlusion in-box IoU at K=4 minus K=0. The primary locality contrast compares this gain with the corresponding outside-box gain, also relative to the same regions on the clean image. The K=4-versus-K=1 comparison tests whether later steps add recovery beyond the first step.

Use paired tile bootstrap intervals, pairing the same tile and corruption across K and models. Report road-containing and road-free box counts. Note that neighboring tiles may be spatially correlated (KL-004), so tile-level intervals may understate uncertainty.

Local repair is supported if:

- Occlusion in-box gain is positive, with an interval excluding zero.
- In-box improvement exceeds outside-box improvement.
- The main model's K=4 gain exceeds control A's K=1 gain.

Loss of repair in control 2c would support a role for feedback. If control A matches the main model's recovery, attribution to iteration is weakened, even if local recovery itself is real.

The false-positive-cost prediction is supported separately if road-free occlusion boxes show a positive K=1-to-K=4 increase in false-positive pixel rate.

Similar gains inside and outside the box would weaken the local-repair explanation and be more consistent with general refinement. Blur matching occlusion would contradict the predicted family ordering, but would not alone establish global sharpening. Broad intervals should be treated as inconclusive rather than as evidence of no effect.

## Practical limitations and registration

For a square occlusion covering 0.5–2% of a 1024 × 1024 tile, the expected side length is approximately 72–145 pixels. Non-square rectangles can have different side lengths at the same area.

Small boxes may rarely overlap roads, leaving few informative repair examples and wide intervals. Only 56 of 370 occlusion boxes contain road (shadow: 141 of 372).

Review and finalize this draft under the course AI policy, then commit it before any dev-stress inference used to test these claims, as required by D009.
