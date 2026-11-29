"""Encoder E and head H0 for the final hand-in, for whichever frozen encoder the model was trained with.

The encoder is described by weights/package.json "encoder" (written by scripts/build_final_package.py from the
training run's config "encoder" and the matching roadseg encoder module): timm name, input size, token grid,
channels and which encode function the training module used:
  "dinov2": dinov2_core.encode (bundled copy of roadseg/encoders/dinov2.py; roadseg.active_encoder)
  "common": encoders_common.encode_any (bundled copy of roadseg/encoders/common.py; roadseg.encoders.side_v3l)
The weights are the encoder's public, unchanged pretrained weights (timm pretrained=False; the state dict is
loaded from a safetensors file). load_encoder takes them from the first of: (a) an explicit file (infer.py
--encoder-weights: your own download of the Hugging Face model.safetensors, or an older package's
encoder.safetensors); (b) weights/encoder.safetensors, if the package bundles it; (c) a download with
huggingface_hub.hf_hub_download of the repo, file and pinned revision in package.json encoder["download"].
Whatever the source, it refuses weights whose tensors differ from the hash recorded at build time
(encoder["tensors_sha256"]); a failed download is a SystemExit that names the URL and --encoder-weights.
"""

import hashlib
from pathlib import Path

import encoders_common  # bundled copy
import timm
import torch
from dinov2_core import H0Head, encode, h0_logits  # noqa: F401  (bundled copy; H0Head, h0_logits re-exported)
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file


def state_dict_hash(sd):
    """sha256 over every tensor (sorted name, dtype, shape, raw bytes): equal hash = identical weights."""
    h = hashlib.sha256()
    for k in sorted(sd):
        t = sd[k].detach().cpu().contiguous()
        h.update(f"{k}|{t.dtype}|{tuple(t.shape)}|".encode())
        h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())  # raw bytes, any dtype
    return h.hexdigest()


def locate_encoder_weights(weights_dir, spec, encoder_weights=None):
    """(path of a safetensors file with the encoder weights, description of where it came from): the
    explicit file, else weights_dir/encoder.safetensors, else a download from spec["download"]."""
    if encoder_weights is not None:
        path = Path(encoder_weights)
        if not path.is_file():
            raise SystemExit(f"encoder weights check: --encoder-weights {path} is not a file")
        return path, f"--encoder-weights {path}"
    bundled = weights_dir / "encoder.safetensors"
    if bundled.is_file():
        return bundled, f"bundled {bundled}"
    dl = spec.get("download")
    if not dl:
        raise SystemExit(f"encoder weights check: {bundled} is missing and package.json has no encoder "
                         "download entry; pass --encoder-weights PATH")
    try:
        path = hf_hub_download(dl["repo"], dl["file"], revision=dl["revision"])
    except Exception as e:  # offline, no network, repo unreachable: the user must supply the file
        raise SystemExit(f"encoder weights check: could not download {dl['file']} "
                         f"(revision {dl['revision']}) of {dl['repo']} ({type(e).__name__}: {e}). "
                         f"Download it from {dl['url']} and run again with "
                         "--encoder-weights PATH_TO_model.safetensors") from e
    return Path(path), f"download {dl['repo']}@{dl['revision']}"


def load_encoder(weights_dir, spec, device, encoder_weights=None):
    """The frozen encoder, from locate_encoder_weights' source (printed). SystemExit if the file cannot be
    found or downloaded, or its tensor hash differs from spec["tensors_sha256"] (the encoder the refiner was
    trained and evaluated with); the hash check applies to every source."""
    path, source = locate_encoder_weights(weights_dir, spec, encoder_weights)
    print(f"encoder weights: {source}", flush=True)
    sd = load_file(str(path))
    got = state_dict_hash(sd)
    if got != spec["tensors_sha256"]:
        raise SystemExit(f"encoder weights check: tensor hash of {path.name} ({source}) is {got}, the model "
                         f"was trained with {spec['tensors_sha256']}; refusing to run with other encoder "
                         "weights")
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
