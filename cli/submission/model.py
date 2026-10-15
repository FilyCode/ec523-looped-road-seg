"""Team refiner v1 (see refiner.py). The staff runner owns K; build_refiner is the entry point."""
from submission.refiner import LoopRefiner


def build_refiner(feature_channels):
    return LoopRefiner(feature_channels)
