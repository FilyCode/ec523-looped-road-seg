#!/usr/bin/env python3
"""Tokeniser round-trip ceiling (spec §9): how much of a ground-truth map survives a rank-r token code?

The refiner writes each 16x16 block of logits through Linear(d=192 -> 256) + PixelShuffle, so per
block it can only produce vectors in an (affine) subspace of rank <= 192. Here the best such subspace
of rank r is the PCA of ground-truth blocks (mean + top-r components, fitted on Train). Dev blocks are
projected onto it, reassembled, and scored with the staff metrics. Full rank (256) must give 1.0.
Targets are t = 4 * (2g - 1): +-4 is the largest change one capped step (y + 4 tanh(delta/4)) can make,
so a reconstruction error under 4 never flips a pixel across the 0.5 threshold.
Output: $TEAM/runs/tokeniser_ceiling/result.json and one CEILING line per rank.
"""
import json
import random

import numpy as np
import torch
import torch.nn.functional as F

try:
    from scripts import _bootstrap
except ImportError:
    import _bootstrap
from metrics import Counts, image_counts, summarize  # staff

from roadseg import data, paths, runlog

S = 16  # token stride (LoopRefiner stride)
RANKS = (4, 8, 16, 32, 64, 128, 192, 256)
N_TRAIN, N_DEV = 300, 300
TRAIN_SEED, DEV_SEED = 20261016, 20261017


def target_logits(labels):
    return 4.0 * (2.0 * (labels == 3) - 1.0)  # ignore (0) becomes -4; the metrics skip it anyway


def to_blocks(x):
    """(H, W) -> (H/16 * W/16, 256), channel order of nn.PixelUnshuffle(16) as used by LoopRefiner."""
    return F.pixel_unshuffle(torch.from_numpy(x)[None, None], S).flatten(2).transpose(1, 2)[0].numpy()


def from_blocks(blocks, shape):
    h, w = shape[0] // S, shape[1] // S
    return F.pixel_shuffle(torch.from_numpy(blocks).T.reshape(1, S * S, h, w), S)[0, 0].numpy()


def fit_pca(blocks):
    """Mean, components (columns, by decreasing variance) and their variances."""
    mean = blocks.mean(0)
    var, vec = np.linalg.eigh(np.cov(blocks - mean, rowvar=False, bias=True))
    return mean, vec[:, ::-1], var[::-1]


def project(blocks, mean, comps, r):
    v = comps[:, :r]
    return mean + (blocks - mean) @ v @ v.T


def probability(logits):
    return torch.sigmoid(torch.from_numpy(logits)).numpy().astype(np.float32)


def main():
    tiles = data.read_split(_bootstrap.REPO / "splits" / "roadseg_v1.csv")
    train = random.Random(TRAIN_SEED).sample([t for t in tiles if t.split == "train"], N_TRAIN)
    dev = random.Random(DEV_SEED).sample([t for t in tiles if t.split == "dev"], N_DEV)
    blocks = np.concatenate([to_blocks(target_logits(data.load_tile(t)[1])) for t in train])
    mean, comps, var = fit_pca(blocks)
    domains = sorted({t.domain for t in dev})
    counts = {r: {d: Counts() for d in domains} for r in RANKS}
    for t in dev:
        lab = data.load_tile(t)[1]
        b = to_blocks(target_logits(lab))
        for r in RANKS:
            rec = from_blocks(project(b, mean, comps, r), lab.shape)
            counts[r][t.domain] += image_counts(probability(rec), lab)
    keys = ("quality", "road_iou", "cldice", "boundary_iou")
    result = {"ranks": {}, "n_dev_tiles": {d: sum(t.domain == d for t in dev) for d in domains},
              "n_train_tiles": len(train), "n_train_blocks": len(blocks),
              "seeds": {"train_sample": TRAIN_SEED, "dev_sample": DEV_SEED}, **runlog.git_state()}
    for r in RANKS:
        per = {d: summarize(counts[r][d]) for d in domains}
        per["overall"] = summarize(sum(counts[r].values(), start=Counts()))
        result["ranks"][str(r)] = {"explained_variance": float(var[:r].sum() / var.sum()),
                                   **{d: {k: s[k] for k in keys} for d, s in per.items()}}
        o = per["overall"]
        print(f"CEILING r={r} A={o['quality']:.4f} IoU={o['road_iou']:.4f} clDice={o['cldice']:.4f} "
              f"BIoU={o['boundary_iou']:.4f} rural_A={per['rural']['quality']:.4f} "
              f"urban_A={per['urban']['quality']:.4f}", flush=True)
    dest = paths.TEAM / "runs" / "tokeniser_ceiling"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print("CEILING_DONE", dest / "result.json")


if __name__ == "__main__":
    main()
