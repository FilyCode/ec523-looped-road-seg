#!/usr/bin/env python3
"""W3 encoder A/B: one arm, one seed, on the shard (spec `specs/2026-10-31-data-h0-encoder-design.md` W3).

Nothing is cached to disk (D023): the shard's Train and dev tiles are encoded once, in memory, at the start
of the run, by the arm's own frozen encoder (`roadseg.encoders.common.build` + `encode_any` /
`encode_multilayer`, picked by `scripts/w3_arms.py`). Encoding once per run rather than once per epoch is
equivalent here: the encoder is frozen and `roadseg.train_h0.fit` applies no input augmentation (its own
comment -- flipping the token grid does not flip what is inside each patch) -- and five epochs over ~600
tiles re-encoded every epoch would be five times the GPU-hours for the same numbers.

H0 training and scoring reuse `roadseg.train_h0.fit`/`score` unchanged: only the feature source differs from
`scripts/train_h0.py` (persistent feature cache) and this script (on-the-fly encode, this shard only).

Usage: train_h0_shard.py --arm {ctl,ml,v3} --seed 11 --shard splits/shard_w3_v1.json --out OUT.json
       [--epochs 5 --batch 8 --device cuda]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

try:
    from scripts import _bootstrap
except ImportError:
    import _bootstrap
from common import write_json  # staff

from roadseg import data, runlog, train_h0
from roadseg.encoders import common as enc_common
from scripts.w3_arms import ARMS


def load_shard(shard_path):
    return json.loads(Path(shard_path).read_text())


def shard_tiles(all_tiles, shard_rec):
    by_id = {data.tile_id(t): t for t in all_tiles}
    train_ids = [i for i, s in shard_rec["tiles"].items() if s == "train"]
    dev_ids = [i for i, s in shard_rec["tiles"].items() if s == "dev"]
    missing = [i for i in (*train_ids, *dev_ids) if i not in by_id]
    if missing:
        raise ValueError(f"{len(missing)} shard tile ids not found in the split (first: {missing[:3]})")
    return [by_id[i] for i in train_ids], [by_id[i] for i in dev_ids]


def encode_tiles(arm, tiles, device, batch=8):
    """Build the arm's frozen encoder and return (feats fp16 [N,C,G,G], labels uint8 [N,1024,1024], domains,
    geometry dict). One pass over `tiles`, batched, under no_grad: the on-the-fly encode this script exists
    to do, run once because nothing downstream (H0 training) augments the input."""
    vit = enc_common.build(arm.vit_name, arm.img_size, arm.weights, device)
    patch = vit.patch_embed.patch_size[0]
    grid = arm.img_size // patch
    channels = vit.embed_dim * (arm.n_layers if arm.mode == "multilayer" else 1)
    feats = torch.empty(len(tiles), channels, grid, grid, dtype=torch.float16)
    labels = torch.empty(len(tiles), 1024, 1024, dtype=torch.uint8)
    domains = []
    for s in range(0, len(tiles), batch):
        chunk = tiles[s:s + batch]
        loaded = [data.load_tile(t) for t in chunk]
        rgb = torch.from_numpy(np.stack([r for r, _ in loaded])).to(device)
        with torch.no_grad():
            if arm.mode == "multilayer":
                f = enc_common.encode_multilayer(vit, rgb, arm.img_size, patch, arm.n_layers)
            else:
                f = enc_common.encode_any(vit, rgb, arm.img_size, patch)
        feats[s:s + len(chunk)] = f.half().cpu()
        for (_, lab), t in zip(loaded, chunk, strict=True):
            labels[len(domains)] = torch.from_numpy(lab)
            domains.append(t.domain)
    del vit
    if device == "cuda":
        torch.cuda.empty_cache()
    return feats, labels, domains, {"vit_name": arm.vit_name, "img_size": arm.img_size, "patch": patch,
                                    "grid": grid, "channels": channels, "mode": arm.mode,
                                    "n_layers": arm.n_layers}


def overall_a(s):
    return round(s["overall"]["quality"], 4)


def run(arm_name, seed, shard_path, device, epochs, batch):
    t0 = time.time()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    arm = ARMS[arm_name]
    shard = load_shard(shard_path)
    all_tiles = data.read_split(_bootstrap.REPO / "splits" / "roadseg_v1.csv")
    train_tiles, dev_tiles = shard_tiles(all_tiles, shard)
    ftr, ltr, _, geom = encode_tiles(arm, train_tiles, device, batch)
    if geom["grid"] != 64:
        raise ValueError(f"arm {arm_name} grid {geom['grid']} != 64 "
                         "(the refiner/H0 contract assumes a 64x64 grid)")
    fdev, ldev, ddev, _ = encode_tiles(arm, dev_tiles, device, batch)
    head = train_h0.fit(ftr, ltr, seed=seed, epochs=epochs, bs=batch, device=device,
                        tag=f"{arm_name}_s{seed}")
    dev_score = train_h0.score(head, fdev, ldev, ddev)
    peak_mem = torch.cuda.max_memory_allocated() / 2**30 if device == "cuda" else None
    return {**runlog.git_state(), "arm": arm_name, "arm_note": arm.note, "seed": seed, "epochs": epochs,
            "batch": batch, "device": device, "shard_file": str(shard_path),
            "shard_sha256": data.sha256(shard_path), "n_train": len(train_tiles), "n_dev": len(dev_tiles),
            "geometry": geom, "dev_k0": dev_score, "dev_k0_overall_A": overall_a(dev_score),
            "peak_cuda_mem_gib": peak_mem, "seconds": round(time.time() - t0, 1)}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", required=True, choices=sorted(ARMS))
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--shard", type=Path, default=_bootstrap.REPO / "splits" / "shard_w3_v1.json")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args(argv)
    res = run(a.arm, a.seed, a.shard, a.device, a.epochs, a.batch)
    write_json(a.out, res)
    print(f"W3_H0_DONE arm={a.arm} seed={a.seed} dev_A={res['dev_k0_overall_A']} "
          f"peak_mem_gib={res['peak_cuda_mem_gib']} seconds={res['seconds']}")
    return res


if __name__ == "__main__":
    main()
