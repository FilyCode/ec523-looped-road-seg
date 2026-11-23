"""Final submission: screen recipe `w4_rgb_enrich_color` = refiner v1 (refiner.py) plus a 7x7 local mixer,
MixFFN, the zero-init smoother and the RGB readout (v2.py); the training-only grid flips and colour enrichment
are not part of the architecture. The staff runner owns K; build_refiner is the entry point.

RECIPE is the `model` and `v2` keys of the w4_rgb_enrich_color training config (scripts/screen.py); a test
checks it against them. A new winner that changes only the architecture keys is a change to RECIPE alone.
K_FINAL is the recipe before 2026-11-17 (screen k_final, reference w3_gridd4): RECIPE without the RGB readout.
MIDWAY is the midway hand-in (screen arm strip, seed 13, D020): build_refiner(c, MIDWAY) rebuilds it.

The RGB readout reads the RGB tile as features (TA 2026-11-01, docs/STAFF_ANSWERS.md): the staff runner
passes the baseline's features to the model, so the hand-in baseline loader returns
`rgb_baseline(our encoder + H0)` (scripts/run_predict.py), which appends the tile (v2.py RGBFeatures).
"""
from submission.v2 import RGBFeatures, V2Refiner

K_FINAL = {"model": {"d": 192, "depth": 3, "heads": 6, "n_global": 4, "window": 8},
           "v2": {"ffn": "mixffn", "local": "dw7", "smooth": True}}
RECIPE = {"model": K_FINAL["model"], "v2": {**K_FINAL["v2"], "rgb_readout": True}}
MIDWAY = {"model": {"d": 192, "depth": 3, "heads": 6, "n_global": 4, "window": 8}, "v2": {"local": "strip"}}


def build_refiner(feature_channels, recipe=RECIPE):
    return V2Refiner(feature_channels, **recipe["model"], **recipe["v2"])


def rgb_baseline(base, recipe=RECIPE):
    """The baseline adapter the recipe's model reads: RGBFeatures(base) (features + the RGB tile) if the
    recipe has the RGB readout, else base itself."""
    return RGBFeatures(base) if recipe["v2"].get("rgb_readout") else base
