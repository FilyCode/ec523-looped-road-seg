"""The one place that names the frozen encoder E and its files.

Switching encoders = edit this file, then rerun Tasks 3, 5 and 9 (plan: "Switching encoders").
Weights live in $TEAM/weights/<NAME>/ and the cache path contains NAME and the weight hash,
so an earlier encoder's files are never overwritten.
"""
from safetensors.torch import load_file

from roadseg import cache, data, paths
from roadseg.encoders import dinov2

NAME = "dinov2_b14_896"
VIT_NAME = "vit_base_patch14_dinov2.lvd142m"
IMG_SIZE = 896
CHANNELS = 768
GRID = 64                  # feature tokens per side of a 1024 px tile (stride 16)
PREPROCESS = dinov2.PREPROCESS

WEIGHTS_DIR = paths.TEAM / "weights" / NAME
ENCODER_FILE = WEIGHTS_DIR / "encoder.safetensors"
BASELINE_FILE = WEIGHTS_DIR / "baseline_h0_v1.safetensors"     # E + full-Train H0 (Task 5)


def h0_file(tag):
    """tag: 'fold0', 'fold1' (out-of-fold heads) or 'mix' (H0', refiner loss)."""
    return WEIGHTS_DIR / f"h0_{tag}.safetensors"


def cache_key():
    return cache.CacheKey(NAME, data.sha256(ENCODER_FILE), PREPROCESS)


def load_encoder(device):
    vit = dinov2.build_vit(VIT_NAME, IMG_SIZE)
    vit.load_state_dict(load_file(str(ENCODER_FILE)), strict=True)
    return vit.to(device).eval().requires_grad_(False)


def encode(enc, rgb):
    return dinov2.encode(enc, rgb, IMG_SIZE)


def save_baseline(head):
    dinov2.save_baseline(BASELINE_FILE, load_encoder("cpu"), head.cpu(),
                         {"vit_name": VIT_NAME, "img_size": str(IMG_SIZE),
                          "encoder_sha256": data.sha256(ENCODER_FILE)})


def load_baseline(path, device):
    return dinov2.load_baseline_file(path, device)
