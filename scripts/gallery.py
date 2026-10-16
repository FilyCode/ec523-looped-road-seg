#!/usr/bin/env python3
"""Gallery of the dev tiles whose quality changes most between K=0 and K=4.

Columns: RGB | GT | K=0 | K=4 | difference (green: fixed by K=4, red: broken by K=4).
Needs pred_k0 and pred_k4 masks/ (staff predict's prob >= 0.5 masks) in --eval-dir. Pass 1 computes
per-tile quality deltas from counts only; pass 2 reloads just the selected tiles. Largest drops are
tiles with delta < 0 and largest gains tiles with delta > 0, so either list may be shorter than --n.
Usage: gallery.py --eval-dir DIR --manifest splits/manifests/dev.json [--n 12] [--tile 256]
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

try:
    from scripts import _bootstrap
except ImportError:
    import _bootstrap
from common import load_manifest  # staff
from metrics import image_counts, summarize  # staff

_ = _bootstrap
GREEN, RED, GREY = (40, 200, 60), (220, 40, 40), (90, 90, 90)


def select(deltas, n):
    """(up to n largest drops, up to n largest gains) of K=4 minus K=0 quality; only delta < 0 / > 0."""
    order = sorted(deltas, key=lambda i: (deltas[i], i))
    drops = [i for i in order if deltas[i] < 0][:n]
    gains = [i for i in reversed(order) if deltas[i] > 0][:n]
    return drops, gains


def diff_panel(p0, p4, truth, valid):
    ok0, ok4 = p0 == truth, p4 == truth
    d = np.empty(truth.shape + (3,), np.uint8)
    d[:] = GREY
    d[~ok0 & ok4] = GREEN
    d[ok0 & ~ok4] = RED
    d[~valid] = 0
    return d


def _gray(mask):
    return np.repeat((mask * 255).astype(np.uint8)[..., None], 3, axis=2)


def _fit(arr, size, resample):
    return np.asarray(Image.fromarray(arr).resize((size, size), resample))


def _load(eval_dir, k, image_id):
    """Staff mask of pred_k{k} as a 0/1 float array (what image_counts thresholds at 0.5)."""
    with Image.open(Path(eval_dir) / f"pred_k{k}" / "masks" / f"{image_id}.png") as im:
        return (np.asarray(im) > 0).astype(np.float32)


def _labels(row):
    with Image.open(row["label"]) as im:
        return np.asarray(im)


def _row(row, p0, p4, labels, size):
    valid, truth = labels != 0, labels == 3
    m0, m4 = (p0 >= 0.5) & valid, (p4 >= 0.5) & valid
    with Image.open(row["image"]) as im:
        rgb = np.asarray(im.convert("RGB"))
    gt = _gray(truth)
    gt[~valid] = (60, 60, 140)
    panels = [(rgb, Image.BILINEAR), (gt, Image.NEAREST), (_gray(m0), Image.NEAREST),
              (_gray(m4), Image.NEAREST), (diff_panel(m0, m4, truth, valid), Image.NEAREST)]
    return np.concatenate([_fit(a, size, r) for a, r in panels], axis=1)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--eval-dir", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--n", type=int, default=12)
    p.add_argument("--tile", type=int, default=256, help="side length of each panel in pixels")
    a = p.parse_args(argv)
    rows = {r["id"]: r for r in load_manifest(a.manifest)}
    deltas = {}  # pass 1: counts only, one tile in memory at a time
    for image_id, row in rows.items():
        labels = _labels(row)
        q = [summarize(image_counts(_load(a.eval_dir, k, image_id), labels))["quality"] for k in (0, 4)]
        deltas[image_id] = q[1] - q[0]
    drops, gains = select(deltas, a.n)
    out_dir = a.eval_dir / "gallery"
    out_dir.mkdir(exist_ok=True)
    written = []
    for name, ids in (("largest_drop", drops), ("largest_gain", gains)):
        if not ids:
            continue
        grid = np.concatenate(
            [_row(rows[i], _load(a.eval_dir, 0, i), _load(a.eval_dir, 4, i), _labels(rows[i]), a.tile)
             for i in ids], axis=0)  # pass 2: reload only the selected tiles
        path = out_dir / f"{name}.png"
        Image.fromarray(grid).save(path)
        (out_dir / f"{name}.txt").write_text("".join(f"{i}\t{deltas[i]:+.4f}\n" for i in ids))
        written.append(path)
    return written


if __name__ == "__main__":
    main()
