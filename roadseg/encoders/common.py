"""Shared, patch-aware encode path for any frozen ViT -- the W3 encoder A/B needs E-ctl (patch 14) and
E-ml/E-v3 (patch 16) side by side, and `dinov2.py:encode` derives the token grid from a patch size fixed
to 14 (KL-029/KL-011). `build()` and `encode_any()` were first written as `scripts/encoder_probe.py`'s
plumbing probe (same resize, normalisation, bf16 autocast, half().float() round-trip as `dinov2.encode`,
patch size read from the model instead); they live here now so the on-the-fly W3 trainer can reuse them
without importing a script. No model name or channel count appears in this file
(`tests/test_active_encoder.py` hardcode scan): every arm comes from its caller.
"""
import timm
import torch
from safetensors.torch import load_file

from roadseg.encoders import dinov2


def build(vit_name, img_size, weights, device):
    """The timm model with the given weights file; pretrained=False so nothing is fetched at run time."""
    vit = timm.create_model(vit_name, pretrained=False, img_size=img_size)
    vit.load_state_dict(load_file(str(weights)), strict=True)
    return vit.to(device).eval().requires_grad_(False)


def encode_any(vit, rgb, img_size, patch):
    """dinov2.encode with the patch size read from the model instead of hardcoded to 14."""
    mean = rgb.new_tensor(dinov2.MEAN).view(1, 3, 1, 1)
    std = rgb.new_tensor(dinov2.STD).view(1, 3, 1, 1)
    x = torch.nn.functional.interpolate(rgb, size=(img_size, img_size), mode="bilinear",
                                        align_corners=False, antialias=True)
    x = (x - mean) / std
    with torch.autocast(rgb.device.type, dtype=torch.bfloat16, enabled=rgb.device.type == "cuda"):
        t = vit.forward_features(x)
    t = t[:, vit.num_prefix_tokens:]
    g = img_size // patch
    return t.transpose(1, 2).reshape(rgb.shape[0], -1, g, g).half().float()


def encode_multilayer(vit, rgb, img_size, patch, n_layers=4):
    """The last `n_layers` transformer blocks, each normalised and reshaped to the token grid, concatenated
    on the channel axis (W3 arm E-ml, the DINOv2 paper's dense protocol: concatenation, not a learned
    projection down to one encoder's channel count -- a fresh H0 head is trained per arm, so there is no
    shared head that needs matching channels, and a projection would add a second learned component that
    confounds the A/B). Output channels: n_layers * vit.embed_dim."""
    mean = rgb.new_tensor(dinov2.MEAN).view(1, 3, 1, 1)
    std = rgb.new_tensor(dinov2.STD).view(1, 3, 1, 1)
    x = torch.nn.functional.interpolate(rgb, size=(img_size, img_size), mode="bilinear",
                                        align_corners=False, antialias=True)
    x = (x - mean) / std
    with torch.autocast(rgb.device.type, dtype=torch.bfloat16, enabled=rgb.device.type == "cuda"):
        layers = vit.forward_intermediates(x, indices=n_layers, norm=True, output_fmt="NCHW",
                                           intermediates_only=True)
    g = img_size // patch
    if layers[0].shape[-2:] != (g, g):
        raise ValueError(f"forward_intermediates grid {tuple(layers[0].shape[-2:])} != expected {(g, g)}")
    return torch.cat(layers, dim=1).half().float()
