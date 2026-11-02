"""The hand-in shim (handin/midway/dinov2_encoder.py) matches the training encoder settings, and its weight
hash detects a changed tensor (the check infer.py relies on)."""
import sys
from pathlib import Path

import torch

from roadseg import active_encoder as ae

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "handin" / "midway"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "roadseg" / "encoders"))
sys.modules.setdefault("dinov2_core", __import__("dinov2"))  # the package bundles a copy under this name
import dinov2_encoder as shim  # noqa: E402


def test_constants_match_the_training_encoder():
    assert (shim.VIT_NAME, shim.IMG_SIZE, shim.CHANNELS) == (ae.VIT_NAME, ae.IMG_SIZE, ae.CHANNELS)


def test_hash_detects_one_changed_value():
    sd = {"a": torch.zeros(3, 2), "b": torch.arange(4)}
    h = shim.state_dict_hash(sd)
    assert h == shim.state_dict_hash({k: v.clone() for k, v in sd.items()})
    sd["a"][1, 1] = 1e-7
    assert shim.state_dict_hash(sd) != h
