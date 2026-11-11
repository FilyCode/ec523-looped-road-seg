"""Final submission: screen recipe `w4_rgb_enrich_color` = refiner v1 (refiner.py) plus a 7x7 local mixer,
MixFFN, the zero-init smoother and the RGB readout (v2.py); the training-only grid flips and colour
enrichment are not part of the architecture. The staff runner owns K; build_refiner is the entry point.

RECIPE is the `model` and `v2` keys of the w4_rgb_enrich_color training config (scripts/screen.py); a test
checks it against them. It was the k_final recipe (no rgb_readout) until 2026-11-11. rgb_readout needs
features that carry the RGB tile (RGBFeatures, v2.py): scripts/run_eval.py wraps the baseline loader for it,
but the staff runner (cli/predict.py) builds `build_refiner(base.feature_channels)` on the staff baseline's
own features.
MIDWAY is the midway hand-in (screen arm strip, seed 13, D020): build_refiner(c, MIDWAY) rebuilds it.
"""
from submission.v2 import V2Refiner

RECIPE = {"model": {"d": 192, "depth": 3, "heads": 6, "n_global": 4, "window": 8},
          "v2": {"ffn": "mixffn", "local": "dw7", "smooth": True, "rgb_readout": True}}
MIDWAY = {"model": {"d": 192, "depth": 3, "heads": 6, "n_global": 4, "window": 8}, "v2": {"local": "strip"}}


def build_refiner(feature_channels, recipe=RECIPE):
    return V2Refiner(feature_channels, **recipe["model"], **recipe["v2"])
