#!/usr/bin/env python3
"""Download a pretrained encoder once into a weights dir (T8 groundwork).

Mirrors scripts/save_encoder.py: build the timm model with pretrained=True, save its state dict with
the same metadata keys, skip if the file is already there. Parameterised instead of reading
roadseg.active_encoder, so the ACTIVE encoder constants stay untouched -- switching NAME/VIT_NAME in
active_encoder.py would change cache_key() for every job currently running.

Writes nothing outside the new weights dir. Prints the tensor-level sha256 so the download can be
pinned the way the hand-in pins DINOv2 (weights/encoder_tensors.sha256).
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

# Default to rrquiroz's own weights root, not $TEAM/weights: this is a personal T8 experiment and the
# shared dir holds the active encoder every running job depends on.
ROOT = Path(os.environ.get("WEIGHTS_ROOT", "/projectnb/ec523kb/students/rrquiroz/weights"))


def tensor_sha256(sd):
    """Hash of the tensors themselves, independent of file container or metadata."""
    h = hashlib.sha256()
    for k in sorted(sd):
        t = sd[k].contiguous().cpu()
        h.update(k.encode())
        h.update(str(tuple(t.shape)).encode())
        h.update(str(t.dtype).encode())
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--vit-name", default="vit_base_patch16_dinov3.lvd1689m")
    p.add_argument("--img-size", type=int, default=1024)
    p.add_argument("--name", default=None, help="weights dir name; default derived from vit-name/img-size")
    a = p.parse_args()

    import timm
    from safetensors.torch import save_file

    name = a.name or f"dinov3_b16_{a.img_size}"
    out_dir = ROOT / name
    out = out_dir / "encoder.safetensors"
    if out.exists():
        print("ENCODER_EXISTS", out)
        return

    print(f"building {a.vit_name} at img_size={a.img_size} (downloads on first use)", flush=True)
    vit = timm.create_model(a.vit_name, pretrained=True, img_size=a.img_size)
    sd = {k: v.contiguous() for k, v in vit.state_dict().items()}

    # geometry check: the refiner assumes a 64x64 grid over a 1024 px tile (stride 16)
    patch = getattr(vit.patch_embed, "patch_size", (None, None))[0]
    grid = a.img_size // patch if patch else None
    chans = getattr(vit, "embed_dim", None)
    print(f"patch={patch} grid={grid}x{grid} channels={chans}")

    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(sd, str(out), metadata={"vit_name": a.vit_name, "img_size": str(a.img_size)})
    digest = tensor_sha256(sd)
    (out_dir / "encoder_tensors.sha256").write_text(f"{digest}  {a.vit_name}\n")
    (out_dir / "source.json").write_text(json.dumps(
        {"vit_name": a.vit_name, "img_size": a.img_size, "timm": timm.__version__,
         "patch": patch, "grid": grid, "channels": chans, "tensor_sha256": digest}, indent=2) + "\n")
    print("ENCODER_SAVED", out)
    print("TENSOR_SHA256", digest)


if __name__ == "__main__":
    main()
