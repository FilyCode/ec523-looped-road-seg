# E4 — The F3 gate test: can the refiner move on an empty-first-guess tile if it is seeded?

**Author:** rrquiroz
**Written:** 2026-11-08, before the experiment is built or run
**Status:** pre-registration (D009: the prediction gates the evaluation)
**Closes:** the last open question in KL-018

## The question

KL-018 establishes that 198 of 829 road-bearing dev tiles get an empty first guess, that the refiner
adds almost no road on them at any K (strata A ≤ 0.006; skeleton recall 0.0027 / 0.0020 / 0.0009 across
the three main seeds), and that this is a real detection failure rather than a labelling artifact (24 of
25 hand-scored tiles are real misses). It also rules out sub-token width and tile-border truncation, and
shows the miss rate is monotone in how much road a tile holds.

What it does **not** establish is *why the refiner cannot move*. The row says so in as many words:
"'cannot move' is a premise, not a measurement." Two accounts remain:

1. **A learned tile-level gate.** The refiner has learned that an empty y0 means "no road here" and
   suppresses output across the whole tile, regardless of what the features say.
2. **Faint evidence.** The features on those tiles carry no usable road signal, so there is nothing for
   any refiner to amplify, gate or not.

The distinction matters for what the report can claim and for whether a better H0 would fix it. Under (1)
the refiner is the problem; under (2) the encoder/first guess is, and no refiner change helps.

## Design

Eval-only. No training. The trained refiner and the existing H0 first guess are used unchanged;
only the `y` fed to step 1 is substituted, via `scripts/step_diagnostics.py:step_masks(..., inject=)`,
which already exists and is tested.

A **seed** is a small disc of positive logit placed on a ground-truth road pixel, at the logit magnitude
the model's own non-empty first guesses typically carry (the tile's own mean |y0| scale, the convention
`step_diagnostics` already uses for its injection settings). Three arms, all at K = 4, on dev tiles that
have ground-truth road:

| arm | tiles | y fed to step 1 |
|---|---|---|
| **A** seeded-missed | empty first guess (the KL-018 198) | real (empty) y0, plus one seed disc |
| **B** found-baseline | non-empty first guess | real y0, untouched |
| **C** blanked-found | non-empty first guess | y0 replaced by background everywhere, plus the same seed disc |

**C is the control that makes the experiment decisive.** It takes a tile the refiner demonstrably handles
and makes its first guess look exactly as empty as a missed tile's. If emptiness itself is what stops the
refiner, C must fail too.

**Primary measure:** ground-truth road recovered **outside** the seed disc, as skeleton recall of GT road
restricted to pixels outside the disc, at K = 4. Measuring outside the disc is what stops the seed merely
persisting from counting as recovery. Secondary: pooled A, and predicted road pixels outside the disc
(so that "recovery" that is really indiscriminate painting is visible).

## Predictions

Stated before the script exists.

- **A (seeded-missed), outside-disc skeleton recall at K=4: 0.03.** Subjective range 0.00–0.12.
- **C (blanked-found): 0.10.** Subjective range 0.02–0.30.
- **B (found-baseline): 0.45–0.50**, essentially the known dev skeleton recall; this is a sanity arm,
  not a test. If B does not land near the known value the harness is wrong and no other arm means anything.
- **Primary contrast C − A: +0.07**, range −0.05 to +0.25.

**Predicted verdict: faint evidence, not a gate.** I expect C > A, both low.

## Reasoning

The evidence already collected points away from a gate. On the missed tiles 95.15% of ground-truth road
pixels sit at p < 0.01 in the first guess, mean p 0.0028 against 0.0001 off-road, and no threshold
recovers them — pooled road IoU is 0.0284 even at p ≥ 0.02, and not one of the 198 tiles exceeds p = 0.5
on any road pixel. That is a first guess with essentially no signal, which is what account (2) predicts.
A gate would more likely leave a sub-threshold but structured signal intact and merely refuse to cross
the line.

Against that: the miss rate is monotone in per-tile road area (69.6% below 2k px, 1.3% above 120k), which
is also what a tile-level decision keyed on "how much road does this tile seem to have" would produce. And
`urban/4165` (69k road px) was hand-scored a real miss, which the area ladder alone does not explain. So a
gate is not absurd — it is just the less likely of the two.

I expect C to beat A because the features on found tiles are, by construction, features the encoder reads
successfully. But I expect C to be low in absolute terms, because a single seed is a very thin thing to
refine from, and the staff ablation already shows the loop depends on its feedback.

## Decision rule

Fixed before the run.

- **A ≥ 0.20 and within a factor of 2 of C** → the refiner *can* move on these tiles once seeded. The
  failure is H0's alone. KL-018's mechanism question closes in favour of "the first guess is everything".
- **A low and C ≥ 3× A** → the missed tiles' features carry no road evidence the refiner can use. Not a
  tile-level gate; the encoder is the limit. KL-018 closes in favour of faint evidence.
- **A and C both low (< 0.05) while B is normal** → the refiner needs a populated y0 regardless of tile.
  This is still not a learned tile-level gate — it is a refiner that cannot originate road from nothing —
  and the row should say exactly that rather than "gate".
- **A ≥ C** → contradicts the prediction; report as such, and treat the gate account as live.

If B does not land near the known dev skeleton recall, the result is void and nothing is reported.

## Limitations, stated in advance

One trained checkpoint (the reported main seed), one K, one seed-disc size and magnitude. The seed is a
synthetic intervention the model never saw in training, so a null result for A is evidence about *this*
model's behaviour under an out-of-distribution input, not proof that no refiner could recover these tiles.
Tile-level counts are not bootstrapped; if a contrast turns out close to its decision boundary it needs
the cluster bootstrap (KL-004) before it is quoted.
