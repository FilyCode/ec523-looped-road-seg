"""Encoder E and head H0 for the hand-in: re-exports the bundled copy of roadseg/encoders/dinov2.py
(`dinov2_core.py`, copied by scripts/build_midway_package.py) plus the constants of roadseg/active_encoder.py.

A test (tests/test_midway_handin.py) checks these constants against roadseg.active_encoder.
"""

import hashlib

import torch
from dinov2_core import H0Head, build_vit, encode, h0_logits  # noqa: F401  (bundled copy)

VIT_NAME = "vit_base_patch14_dinov2.lvd142m"
IMG_SIZE = 896
CHANNELS = 768


def state_dict_hash(sd):
    """sha256 over every tensor (sorted name, dtype, shape, raw bytes): equal hash = identical weights."""
    h = hashlib.sha256()
    for k in sorted(sd):
        t = sd[k].detach().cpu().contiguous()
        h.update(f"{k}|{t.dtype}|{tuple(t.shape)}|".encode())
        h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())  # raw bytes, any dtype
    return h.hexdigest()
