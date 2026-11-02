"""Final submission: screen recipe `k_final` (kitchen without the gate and the edge loss; wave-4 reference
w3_gridd4 = k_final plus training-only grid flips) = refiner v1 (refiner.py) plus a 7x7 local mixer, MixFFN
and the zero-init smoother (v2.py). The staff runner owns K; build_refiner is the entry point.

RECIPE is the `model` and `v2` keys of the k_final training config; a test checks it against them. A new
winner that changes only the architecture keys (e.g. window 4) is a change to RECIPE alone.
MIDWAY is the midway hand-in (screen arm strip, seed 13, D020): build_refiner(c, MIDWAY) rebuilds it.
"""
from submission.v2 import V2Refiner

RECIPE = {"model": {"d": 192, "depth": 3, "heads": 6, "n_global": 4, "window": 8},
          "v2": {"ffn": "mixffn", "local": "dw7", "smooth": True}}
MIDWAY = {"model": {"d": 192, "depth": 3, "heads": 6, "n_global": 4, "window": 8}, "v2": {"local": "strip"}}


def build_refiner(feature_channels, recipe=RECIPE):
    return V2Refiner(feature_channels, **recipe["model"], **recipe["v2"])
