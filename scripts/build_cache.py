#!/usr/bin/env python3
"""Cache frozen-E features. --variant clean: all splits. --variant stress1001: Train stress copies.
Variants aug_hflip / aug_vflip / aug_rot90 / aug_rot180 / aug_rot270: Train tiles, RGB transformed
(signals.dihedral) before encoding. Variant aug_bluered (H2, docs/H0_ENCODER_TASKS.md): Train tiles,
blue-red channel shift (roadseg.enrich.blue_red_shift) before encoding, calibrated against the measured
Train-to-dev colour-cast gap (scripts/measure_bluered_shift.py), never dev/holdout.

Stress copies come from staff make_stress.generate (unchanged) with seed 1001 (never 523).
--splits (stress1001 only, default train): other splits, e.g. dev,holdout for CV training, get their own
stress set $TEAM/stress/train_seed1001_<splits> generated from their staff manifests (splits/manifests/).
Skips files that already exist and read back with the right key (resumable).
"""
import argparse
import json
import os
import shutil
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # same numerical mode as staff predict.py

import _bootstrap  # noqa: F401, E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from roadseg import cache, data, paths, signals  # noqa: E402
from roadseg.encoder_select import active_encoder as ae  # noqa: E402
from roadseg.enrich import COLOUR_VARIANTS, blue_red_shift  # noqa: E402
from roadseg.train import AUG_VARIANTS  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant", choices=("clean", "stress1001", *AUG_VARIANTS, *COLOUR_VARIANTS),
                   required=True)
    p.add_argument("--limit", type=int, default=0, help="first N tiles only (smoke)")
    p.add_argument("--splits", default="train", help="stress1001 only: comma-separated splits to stress")
    args = p.parse_args()
    splits = args.splits.split(",")
    known = {"train", "dev", "holdout"}
    if splits != ["train"] and (args.variant != "stress1001" or not set(splits) <= known):
        p.error(f"--splits {args.splits}: only with --variant stress1001, splits among train,dev,holdout")
    torch.use_deterministic_algorithms(True)  # same mode as staff predict.py (forward only)
    key = ae.cache_key()
    enc = ae.load_encoder("cuda")
    tiles = data.read_split(_bootstrap.REPO / "splits" / "roadseg_v1.csv")
    stress_dir = paths.TEAM / "stress" / f"train_seed{paths.TRAIN_STRESS_SEED}"
    if args.variant == "stress1001":
        paths.assert_not_staff_seed(paths.TRAIN_STRESS_SEED)
        tiles = [t for t in tiles if t.split in splits]
        manifest = _bootstrap.REPO / "splits" / "manifests" / "train.json"
        if splits != ["train"]:
            stress_dir = stress_dir.with_name(f"{stress_dir.name}_{'_'.join(splits)}")
            manifest = stress_dir.with_name(f"{stress_dir.name}.input.json")
        if not (stress_dir / "manifest.json").exists():
            from make_stress import generate  # staff, unchanged
            shutil.rmtree(stress_dir, ignore_errors=True)  # a crashed earlier run leaves a non-empty dir
            if splits != ["train"]:  # staff format: the committed per-split manifests, concatenated
                per_split = _bootstrap.REPO / "splits" / "manifests"
                rows = [r for s in splits for r in json.loads((per_split / f"{s}.json").read_text())]
                manifest.write_text(json.dumps(rows, indent=2) + "\n")
            generate(manifest, stress_dir, paths.TRAIN_STRESS_SEED)
    if args.variant in AUG_VARIANTS or args.variant in COLOUR_VARIANTS:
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
            if args.variant in COLOUR_VARIANTS:
                rgb = blue_red_shift(rgb, COLOUR_VARIANTS[args.variant])
            else:
                rgb = signals.dihedral(rgb, AUG_VARIANTS.get(args.variant, 0))  # labels: same id
            f = ae.encode(enc, rgb.cuda())[0].half()
        cache.write(out, f, key, img_sha)
        done += 1
    print(f"CACHE_DONE variant={args.variant} new={done} total={len(tiles)} "
          f"sec={time.time() - t0:.0f} peak_gib={torch.cuda.max_memory_allocated() / 2**30:.2f}")


if __name__ == "__main__":
    main()
