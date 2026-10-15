#!/usr/bin/env python3
"""Gallery of the dev tiles whose quality changes most between K=0 and K=4.

Columns: RGB | GT | K=0 | K=4 | difference (green: fixed by K=4, red: broken by K=4).
Needs pred_k0 and pred_k4 probabilities in --eval-dir (run_eval keep_probs includes 0 and 4).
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
    """(n largest drops, n largest gains) of K=4 minus K=0 quality; disjoint when there are few tiles."""
    order = sorted(deltas, key=lambda i: (deltas[i], i))
    n = max(1, min(n, len(order) // 2))
    drops = order[:n]
    gains = [i for i in reversed(order) if i not in drops][:n]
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
    return np.load(Path(eval_dir) / f"pred_k{k}" / "probabilities" / f"{image_id}.npy", allow_pickle=False)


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
    data, deltas = {}, {}
    for image_id, row in rows.items():
        p0, p4 = _load(a.eval_dir, 0, image_id), _load(a.eval_dir, 4, image_id)
        with Image.open(row["label"]) as im:
            labels = np.asarray(im)
        q = [summarize(image_counts(p, labels))["quality"] for p in (p0, p4)]
        data[image_id], deltas[image_id] = (p0, p4, labels), q[1] - q[0]
    drops, gains = select(deltas, a.n)
    out_dir = a.eval_dir / "gallery"
    out_dir.mkdir(exist_ok=True)
    written = []
    for name, ids in (("largest_drop", drops), ("largest_gain", gains)):
        if not ids:
            continue
        grid = np.concatenate([_row(rows[i], *data[i], a.tile) for i in ids], axis=0)
        path = out_dir / f"{name}.png"
        Image.fromarray(grid).save(path)
        (out_dir / f"{name}.txt").write_text("".join(f"{i}\t{deltas[i]:+.4f}\n" for i in ids))
        written.append(path)
    return written


if __name__ == "__main__":
    main()
