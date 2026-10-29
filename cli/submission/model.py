"""Midway submission (owner decision 2026-10-28): screen arm `strip`, seed 13 = refiner v1 (refiner.py) plus a
strip-convolution local mixer before attention in every block (v2.py). The staff runner owns K;
build_refiner is the entry point.

RECIPE is the `model` and `v2` keys of that run's training config (run.json); a test checks it against them.
"""
from submission.v2 import LocalRefiner

RECIPE = {"model": {"d": 192, "depth": 3, "heads": 6, "n_global": 4, "window": 8}, "v2": {"local": "strip"}}


def build_refiner(feature_channels):
    return LocalRefiner(feature_channels, **RECIPE["model"], **RECIPE["v2"])
