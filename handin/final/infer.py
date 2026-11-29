#!/usr/bin/env python3
"""EC523 Project A final submission: looped road-segmentation refiner, inference only.

Input:  one RGB image (PNG/JPEG/TIFF) or a folder of them (searched recursively).
Output: <output>/masks_K<K>/<id>.png, the FINAL masks after K refinement rounds (default K = 4: masks_K4/),
        uint8, 1 = road, 0 = non-road, same height and width as the input image.
        <id> is the image path relative to --input without its suffix (for a single file: its stem).
        Optional: --all-rounds also writes masks_K0/ (first guess y0) .. masks_K<K-1>/ from the same run.
        Optional: --save-probs also writes <output>/probabilities_K<k>/<id>.npy (float32 road probability).
        <output>/run.json records the settings, weight hashes, timing and peak GPU memory.

Usage (see README.md):
    python infer.py --input path/to/images --output path/to/out              # K = 4 refinement steps, GPU
    python infer.py --input one_tile.png --output out --steps 2 --device cpu
    python infer.py --input path/to/images --output out --encoder-weights model.safetensors  # no download

Pipeline (the model contract of the handout, Section 3); weights/package.json names the encoder and the
refiner recipe:
    1. Frozen pretrained encoder E (public weights, unchanged; from --encoder-weights, else
       weights/encoder.safetensors if bundled, else downloaded from Hugging Face at the pinned revision in
       weights/package.json; every tensor checked against the recorded hash) -> features f, one token per
       16x16 pixel block of the tile (a grid x grid map).
    2. Our small head H0 (trained on frozen features) -> first guess y0 (road logits, full resolution).
       If the recipe reads the RGB image (v2.rgb_readout), the features passed to the refiner are f plus the
       RGB tile rearranged onto the same grid (submission/v2.py with_rgb; the TA allowed the image as a
       feature).
    3. Refiner: z0 = initialize(f, y0); then exactly K times (z, y) = step(f, z, y), with ONE shared
       transformer core called once per step. The refiner never sees K or a step index.
    4. Road mask = sigmoid(y_K) >= 0.5. K = 0 gives sigmoid(y0).

Memory (staff advice): phase 1 encodes every image and writes the features to a temporary folder inside
--output; the encoder is then deleted and the GPU cache emptied; phase 2 runs H0 and the loop. The temporary
folder is removed at the end (keep it with --keep-features).

Inputs that are not tile x tile (1024 x 1024) are resized to the tile (bilinear, antialiased) for the model,
and the road probability is resized back to the original size before thresholding, so the mask always matches
the input. The model was trained on 1024x1024 tiles at about 0.3 m per pixel.
"""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # deterministic cuBLAS (set before torch import)
# The frozen encoder is downloaded (public Hugging Face weights, hash-checked) unless it is bundled in
# weights/ or passed with --encoder-weights; set HF_HUB_OFFLINE=1 yourself to forbid any network access.

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from safetensors.torch import load_file  # noqa: E402
from torch.nn import functional as F  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # the bundled `submission` package, encoder.py and its two encoder modules

import encoder as enc  # noqa: E402
from submission.model import build_refiner  # noqa: E402
from submission.v2 import with_rgb  # noqa: E402

WEIGHTS = HERE / "weights"
STRIDE = 16  # pixels per feature token in the model's tile (the refiner's stride)
SUFFIXES = (".png", ".jpg", ".jpeg", ".tif", ".tiff")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def find_images(src):
    """[(path, id)] sorted by id; a single file gets its stem as id."""
    src = Path(src)
    if src.is_file():
        return [(src, src.stem)]
    files = sorted(p for p in src.rglob("*") if p.is_file() and p.suffix.lower() in SUFFIXES)
    pairs = [(p, p.relative_to(src).with_suffix("").as_posix()) for p in files]
    ids = [i for _, i in pairs]
    if len(set(ids)) != len(ids):
        raise ValueError("two input files map to the same output id (same name, different suffix)")
    return pairs


def load_rgb(path):
    """RGB float32 tensor [1,3,H,W] in [0,1] and the original (H, W)."""
    with Image.open(path) as im:
        a = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(a.copy()).permute(2, 0, 1)[None], a.shape[:2]


def to_tile(rgb, tile):
    if tuple(rgb.shape[-2:]) == (tile, tile):
        return rgb
    return F.interpolate(rgb, size=(tile, tile), mode="bilinear", align_corners=False, antialias=True)


def load_head_and_refiner(spec, recipe, device):
    head = enc.H0Head(spec["channels"])
    head.load_state_dict(load_file(str(WEIGHTS / "h0.safetensors")), strict=True)
    refiner = build_refiner(spec["channels"], recipe)
    refiner.load_state_dict(load_file(str(WEIGHTS / "refiner.safetensors")), strict=True)
    return head.to(device).eval().requires_grad_(False), refiner.to(device).eval().requires_grad_(False)


def run_loop(head, refiner, f, rgb, steps):
    """Road probabilities [1,1,H,W] after 0, 1, ..., `steps` refinement rounds (list of steps + 1 tensors);
    entry 0 is sigmoid(y0). Entry k equals a separate run with K = k: the refiner never sees K.
    f: encoder features; rgb: the model tile (None unless the recipe reads RGB, then the refiner gets
    with_rgb(f, rgb), as the staff runner gets it from our baseline adapter RGBFeatures)."""
    calls = [0]
    hook = refiner.core.register_forward_hook(lambda *_: calls.__setitem__(0, calls[0] + 1))
    try:
        y = enc.h0_logits(head, f, (f.shape[-2] * STRIDE, f.shape[-1] * STRIDE))  # full tile resolution
        features = f if rgb is None else with_rgb(f, rgb)
        ys = [y]
        if steps:
            z = refiner.initialize(features.clone(), y.clone())
            if calls[0]:
                raise RuntimeError("initialize() called the recurrent core")
            for t in range(steps):
                z, y = refiner.step(features.clone(), z, y.clone())
                if calls[0] != t + 1:
                    raise RuntimeError(f"step {t + 1}: core called {calls[0]} times in total, "
                                       f"expected {t + 1}")
                ys.append(y)
    finally:
        hook.remove()
    if not all(torch.isfinite(t).all() for t in ys):
        raise RuntimeError("non-finite logits")
    return [t.sigmoid() for t in ys]


def mask_dir(output, k):
    """Folder of the masks after k refinement rounds (k = 0: the first guess y0 of H0)."""
    return output / f"masks_K{k}"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", type=Path, required=True, help="image file or folder (recursive)")
    p.add_argument(
        "--output", type=Path, required=True, help="output folder (created; must be empty if it exists)"
    )
    p.add_argument(
        "--steps",
        type=int,
        default=4,
        choices=range(9),
        metavar="K",
        help="refinement steps K, 0..8 (default 4; 0 = first guess y0 only)",
    )
    p.add_argument(
        "--device", choices=("cuda", "cpu"), default="cuda" if torch.cuda.is_available() else "cpu"
    )
    p.add_argument(
        "--all-rounds",
        action="store_true",
        help="also write the masks after every earlier round, masks_K0 .. masks_K{K-1} (one loop run)",
    )
    p.add_argument(
        "--encoder-weights",
        type=Path,
        help="safetensors file with the frozen encoder weights (the Hugging Face model.safetensors you "
        "downloaded); default: weights/encoder.safetensors if present, else a download",
    )
    p.add_argument("--save-probs", action="store_true", help="also save float32 probabilities as .npy")
    p.add_argument("--keep-features", action="store_true", help="keep the phase-1 feature files")
    a = p.parse_args(argv)

    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    device = torch.device(a.device)
    package = json.loads((WEIGHTS / "package.json").read_text())
    spec, recipe = package["encoder"], package["recipe"]
    tile = spec["grid"] * STRIDE
    reads_rgb = bool(recipe["v2"].get("rgb_readout"))
    images = find_images(a.input)
    if not images:
        raise SystemExit(f"no {'/'.join(SUFFIXES)} images under {a.input}")
    if a.output.exists() and any(a.output.iterdir()):
        raise SystemExit(f"--output {a.output} exists and is not empty")
    feat_dir = a.output / "_features"
    feat_dir.mkdir(parents=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()

    # Phase 1: encode every image, then release the encoder.
    vit = enc.load_encoder(WEIGHTS, spec, device, a.encoder_weights)
    sizes = {}
    with torch.inference_mode():
        for i, (path, iid) in enumerate(images):
            rgb, sizes[iid] = load_rgb(path)
            f = enc.encode_features(vit, to_tile(rgb, tile).to(device), spec)  # fp16-exact values, float32
            dest = feat_dir / f"{i:06d}.pt"
            torch.save(f.half().cpu(), dest)
            print(f"[encode {i + 1}/{len(images)}] {iid}", flush=True)
    del vit
    if device.type == "cuda":
        torch.cuda.empty_cache()
    t1 = time.perf_counter()

    # Phase 2 needs every phase-1 feature file; stop before refining anything if one is missing.
    feat_files = [feat_dir / f"{i:06d}.pt" for i in range(len(images))]
    missing = [p.name for p in feat_files if not p.is_file()]
    if missing:
        raise SystemExit(f"phase-1 features missing in {feat_dir}: {missing[:5]}")

    # Phase 2: H0 + exactly K refinement rounds per image. The final masks go to masks_K{K}/.
    rounds = list(range(a.steps + 1)) if a.all_rounds else [a.steps]
    head, refiner = load_head_and_refiner(spec, recipe, device)
    with torch.inference_mode():
        for i, (path, iid) in enumerate(images):
            f = torch.load(feat_files[i], weights_only=True).to(device).float()
            if tuple(f.shape[1:]) != (spec["channels"], spec["grid"], spec["grid"]):
                raise SystemExit(f"{feat_files[i]}: feature shape {tuple(f.shape)}, expected "
                                 f"[1, {spec['channels']}, {spec['grid']}, {spec['grid']}]")
            rgb = to_tile(load_rgb(path)[0], tile).to(device) if reads_rgb else None
            probs = run_loop(head, refiner, f, rgb, a.steps)
            h, w = sizes[iid]
            for k in rounds:
                prob = probs[k]
                if (h, w) != (tile, tile):
                    prob = F.interpolate(prob, size=(h, w), mode="bilinear", align_corners=False)
                prob = prob[0, 0].float().cpu().numpy()
                mask = mask_dir(a.output, k) / f"{iid}.png"
                mask.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray((prob >= 0.5).astype(np.uint8)).save(mask)  # 1 = road, 0 = non-road
                if a.save_probs:
                    dest = a.output / f"probabilities_K{k}" / f"{iid}.npy"
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    np.save(dest, prob.astype(np.float32), allow_pickle=False)
            print(f"[refine {i + 1}/{len(images)}] {iid} K={a.steps}", flush=True)
    t2 = time.perf_counter()
    if not a.keep_features:
        shutil.rmtree(feat_dir)

    run = {
        "steps": a.steps,
        "final_masks": mask_dir(a.output, a.steps).name,
        "mask_folders": {mask_dir(a.output, k).name: f"after {k} refinement rounds" for k in rounds},
        "device": a.device,
        "n_images": len(images),
        "mask_values": {"1": "road", "0": "non-road"},
        "threshold": 0.5,
        "encoder": {k: spec[k] for k in ("name", "vit_name", "img_size", "tensors_sha256")},
        "recipe": recipe,
        "rgb_features": reads_rgb,
        "h0_sha256": sha256(WEIGHTS / "h0.safetensors"),
        "refiner_sha256": sha256(WEIGHTS / "refiner.safetensors"),
        "refiner_parameters": sum(t.numel() for t in refiner.parameters()),
        "core_parameters": sum(t.numel() for t in refiner.core.parameters()),
        "h0_parameters": sum(t.numel() for t in head.parameters()),
        "seconds_encode": round(t1 - t0, 2),
        "seconds_refine": round(t2 - t1, 2),
        "peak_cuda_allocated_gib": (
            round(torch.cuda.max_memory_allocated() / 2**30, 2) if device.type == "cuda" else None
        ),
        "versions": {"torch": torch.__version__, "python": sys.version.split()[0]},
    }
    (a.output / "run.json").write_text(json.dumps(run, indent=2) + "\n")
    print(
        f"Saved {len(images)} final masks to {mask_dir(a.output, a.steps)} (after K={a.steps} rounds, "
        f"{run['seconds_encode']} s encode, {run['seconds_refine']} s refine)"
    )


if __name__ == "__main__":
    main()
