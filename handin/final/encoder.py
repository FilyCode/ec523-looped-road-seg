"""Encoder E and head H0 for the final hand-in, for whichever frozen encoder the model was trained with.

The encoder is described by weights/package.json "encoder" (written by scripts/build_final_package.py from the
training run's config "encoder" and the matching roadseg encoder module): timm name, input size, token grid,
channels and which encode function the training module used:
  "dinov2": dinov2_core.encode (bundled copy of roadseg/encoders/dinov2.py; roadseg.active_encoder)
  "common": encoders_common.encode_any (bundled copy of roadseg/encoders/common.py; roadseg.encoders.side_v3l)
The weights always come from weights/encoder.safetensors: nothing is downloaded (timm pretrained=False), and
load_encoder refuses a missing file or one whose tensors differ from the hash recorded at build time.
"""

import hashlib

import encoders_common  # bundled copy
import timm
import torch
from dinov2_core import H0Head, encode, h0_logits  # noqa: F401  (bundled copy; H0Head, h0_logits re-exported)
from safetensors.torch import load_file


def state_dict_hash(sd):
    """sha256 over every tensor (sorted name, dtype, shape, raw bytes): equal hash = identical weights."""
    h = hashlib.sha256()
    for k in sorted(sd):
        t = sd[k].detach().cpu().contiguous()
        h.update(f"{k}|{t.dtype}|{tuple(t.shape)}|".encode())
        h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())  # raw bytes, any dtype
    return h.hexdigest()


def load_encoder(weights_dir, spec, device):
    """The frozen encoder from weights_dir/encoder.safetensors. SystemExit if the file is missing or its
    tensor hash differs from spec["tensors_sha256"] (the encoder the refiner was trained and evaluated
    with)."""
    path = weights_dir / "encoder.safetensors"
    if not path.is_file():
        raise SystemExit(f"encoder weights check: {path} is missing; this package ships its encoder and "
                         "never downloads one (rebuild it with scripts/build_final_package.py)")
    sd = load_file(str(path))
    got = state_dict_hash(sd)
    if got != spec["tensors_sha256"]:
        raise SystemExit(f"encoder weights check: tensor hash of {path.name} is {got}, the model was trained "
                         f"with {spec['tensors_sha256']}; refusing to run with other encoder weights")
    vit = timm.create_model(spec["vit_name"], pretrained=False, img_size=spec["img_size"])
    vit.load_state_dict(sd, strict=True)
    return vit.to(device).eval().requires_grad_(False)


def encode_features(vit, rgb, spec):
    """Features [B, channels, grid, grid] (fp16-exact values as float32), the training module's own path."""
    if spec["encode"] == "dinov2":
        return encode(vit, rgb, spec["img_size"])
    if spec["encode"] == "common":
        return encoders_common.encode_any(vit, rgb, spec["img_size"], spec["patch"])
    raise ValueError(f"package.json encoder.encode must be 'dinov2' or 'common', got {spec['encode']!r}")
