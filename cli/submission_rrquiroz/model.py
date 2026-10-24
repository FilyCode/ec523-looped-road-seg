"""Control B entry point (persistent per-step cap 16; see refiner.py). The staff runner owns K;
build_refiner is the entry point. Default cap=4.0 is bit-exact with cli/submission/model.py;
scripts/train_refiner_capb.py passes cap=16.0 for configs/refiner_v1_capb.json."""
from submission_rrquiroz.refiner import LoopRefiner


def build_refiner(feature_channels, cap=4.0):
    return LoopRefiner(feature_channels, cap=cap)
