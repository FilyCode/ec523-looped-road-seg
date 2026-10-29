#!/usr/bin/env python3
"""Cache frozen-E features. --variant clean: all splits. --variant stress1001: Train stress copies.
Variants aug_hflip / aug_vflip / aug_rot90 / aug_rot180 / aug_rot270: Train tiles, RGB transformed
(signals.dihedral) before encoding.

Stress copies come from staff make_stress.generate (unchanged) with seed 1001 (never 523).
Skips files that already exist and read back with the right key (resumable).
"""
import argparse
import os
import shutil
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # same numerical mode as staff predict.py

import _bootstrap  # noqa: F401, E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from roadseg import active_encoder as ae  # noqa: E402
from roadseg import cache, data, paths, signals  # noqa: E402
from roadseg.train import AUG_VARIANTS  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant", choices=("clean", "stress1001", *AUG_VARIANTS), required=True)
    p.add_argument("--limit", type=int, default=0, help="first N tiles only (smoke)")
    args = p.parse_args()
    torch.use_deterministic_algorithms(True)  # same mode as staff predict.py (forward only)
    key = ae.cache_key()
    enc = ae.load_encoder("cuda")
    tiles = data.read_split(_bootstrap.REPO / "splits" / "roadseg_v1.csv")
    stress_dir = paths.TEAM / "stress" / f"train_seed{paths.TRAIN_STRESS_SEED}"
    if args.variant == "stress1001":
        paths.assert_not_staff_seed(paths.TRAIN_STRESS_SEED)
        tiles = [t for t in tiles if t.split == "train"]
        if not (stress_dir / "manifest.json").exists():
            from make_stress import generate  # staff, unchanged
            shutil.rmtree(stress_dir, ignore_errors=True)  # a crashed earlier run leaves a non-empty dir
            train_manifest = _bootstrap.REPO / "splits" / "manifests" / "train.json"
            generate(train_manifest, stress_dir, paths.TRAIN_STRESS_SEED)
    if args.variant in AUG_VARIANTS:
        tiles = [t for t in tiles if t.split == "train"]
    if args.limit:
        tiles = tiles[: args.limit]
    torch.cuda.reset_peak_memory_stats()
    t0, done = time.time(), 0
    for t in tiles:
        out = cache.path_for(paths.TEAM / "features", key, t, args.variant)
        stress = args.variant == "stress1001"
        img = stress_dir / "images" / f"{data.tile_id(t)}.png" if stress else t.image
        img_sha = data.sha256(img)
        if out.exists():
            try:
                cache.read(out, key, img_sha)
                continue
            except cache.CacheMismatch:
                out.unlink()
        with Image.open(img) as im:
            rgb = torch.from_numpy(np.asarray(im.convert("RGB"), np.float32) / 255.0).permute(2, 0, 1)[None]
        with torch.inference_mode():
            rgb = signals.dihedral(rgb, AUG_VARIANTS.get(args.variant, 0))  # labels: same id
            f = ae.encode(enc, rgb.cuda())[0].half()
        cache.write(out, f, key, img_sha)
        done += 1
    print(f"CACHE_DONE variant={args.variant} new={done} total={len(tiles)} "
          f"sec={time.time() - t0:.0f} peak_gib={torch.cuda.max_memory_allocated() / 2**30:.2f}")


if __name__ == "__main__":
    main()
