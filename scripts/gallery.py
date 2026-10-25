#!/usr/bin/env python3
"""Gallery of the dev tiles whose quality changes most between K=0 and K=4.

Columns: RGB | GT | K=0 | K=4 | difference (green: fixed by K=4, red: broken by K=4).
Needs pred_k0 and pred_k4 masks/ (staff predict's prob >= 0.5 masks) in --eval-dir. Pass 1 computes
per-tile quality deltas from counts only; pass 2 reloads just the selected tiles. Largest drops are
tiles with delta < 0 and largest gains tiles with delta > 0, so either list may be shorter than --n.
Usage: gallery.py --eval-dir DIR --manifest splits/manifests/dev.json [--n 12] [--tile 256]

Unselected mode (handout 10.5 asks for unselected successes and failures): --random N --seed S draws N dev
tiles from the sorted manifest ids with a seeded RNG, independent of the outcome and of which K dirs exist;
columns RGB | GT | K0 | K1 | K4 | K8 (the K whose pred_k{K}/masks exist), per-tile A at each K in the .txt.
--pinhole-crop adds, per sampled tile, the 128x128 window of the K4 mask with the most interior holes of
at most 16 px (4-connected background components not touching the border), K0 vs K4 at 4x nearest zoom.
Output: <eval-dir>/gallery_random/ (or --out-dir), seed in the file names, sidecar JSON (seed, ids, git head).
"""
import argparse
import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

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


def sample_ids(ids, n, seed):
    """Seeded sample of n ids from the sorted unique ids: reproducible, no look at any prediction."""
    pool = sorted(set(ids))
    return sorted(random.Random(seed).sample(pool, min(n, len(pool))))


def shown_ks(eval_dir, ks):
    """(ks whose pred_k{K}/masks exist, ks that do not)."""
    have = [k for k in ks if (Path(eval_dir) / f"pred_k{k}" / "masks").is_dir()]
    return have, [k for k in ks if k not in have]


def pinholes(mask, max_hole=16):
    """One marker pixel per interior hole: a 4-connected background component of at most max_hole px
    that does not touch the border of the mask."""
    lab, n = ndimage.label(~np.asarray(mask, bool))  # default structure is 4-connectivity
    marks = np.zeros(lab.shape, bool)
    if n == 0:
        return marks
    sizes = np.bincount(lab.ravel(), minlength=n + 1)
    border = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    ok = (sizes <= max_hole) & (np.arange(n + 1) > 0)
    ok[border] = False
    labs, idx = np.unique(lab.ravel(), return_index=True)  # 0 is absent when the mask has no foreground
    first = np.zeros(n + 1, np.int64)
    first[labs] = idx
    marks.ravel()[first[ok]] = True
    return marks


def densest_hole_window(mask, size=128, max_hole=16):
    """(y0, x0, count): top-left of the size x size window with the most pinholes (first in raster order)."""
    marks = pinholes(mask, max_hole)
    h, w = marks.shape
    sh, sw = min(size, h), min(size, w)
    ii = np.pad(marks.astype(np.int64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    counts = ii[sh:, sw:] - ii[:-sh, sw:] - ii[sh:, :-sw] + ii[:-sh, :-sw]
    y0, x0 = np.unravel_index(np.argmax(counts), counts.shape)
    return int(y0), int(x0), int(counts[y0, x0])


def _git_head():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[1],
                              capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _zoom(m, y0, x0, size, factor=4):
    crop = _gray(m[y0:y0 + size, x0:x0 + size])
    return np.kron(crop, np.ones((factor, factor, 1), np.uint8))


def _pad_to(rows, width):
    return [np.pad(r, ((0, 0), (0, width - r.shape[1]), (0, 0))) for r in rows]


def random_gallery(a, rows):
    ks, missing = shown_ks(a.eval_dir, a.ks)
    for k in missing:
        print(f"gallery: no pred_k{k}/masks in {a.eval_dir}; K={k} column omitted", file=sys.stderr)
    if not ks:
        raise SystemExit("gallery: none of the requested K have masks")
    if a.pinhole_crop and 4 not in ks:
        raise SystemExit("gallery: --pinhole-crop needs pred_k4/masks")
    ids = sample_ids(list(rows), a.random, a.seed)
    out_dir = a.out_dir or a.eval_dir / "gallery_random"
    out_dir.mkdir(parents=True, exist_ok=True)
    panels, lines, crops, crop_info = [], [], [], {}
    for i in ids:
        labels = _labels(rows[i])
        valid, truth = labels != 0, labels == 3
        preds = {k: _load(a.eval_dir, k, i) for k in ks}
        with Image.open(rows[i]["image"]) as im:
            rgb = np.asarray(im.convert("RGB"))
        gt = _gray(truth)
        gt[~valid] = (60, 60, 140)
        cols = [(rgb, Image.BILINEAR), (gt, Image.NEAREST)]
        cols += [(_gray((preds[k] >= 0.5) & valid), Image.NEAREST) for k in ks]
        panels.append(np.concatenate([_fit(c, a.tile, r) for c, r in cols], axis=1))
        qual = {k: summarize(image_counts(preds[k], labels))["quality"] for k in ks}
        lines.append(i + "".join(f"\tA_K{k}={qual[k]:.4f}" for k in ks) + "\n")
        if a.pinhole_crop:
            m0, m4 = preds[0] >= 0.5 if 0 in preds else preds[4] >= 0.5, preds[4] >= 0.5
            y0, x0, n = densest_hole_window(m4)
            size = min(128, m4.shape[0], m4.shape[1])
            crops.append(np.concatenate([_zoom(m0, y0, x0, size), _zoom(m4, y0, x0, size)], axis=1))
            crop_info[i] = {"y0": y0, "x0": x0, "holes_in_window": n}
    stem = f"seed{a.seed}"
    written = []
    path = out_dir / f"random_{stem}.png"
    Image.fromarray(np.concatenate(panels, axis=0)).save(path)
    (out_dir / f"random_{stem}.txt").write_text("".join(lines))
    written.append(path)
    if a.pinhole_crop:
        path = out_dir / f"pinhole_{stem}.png"
        Image.fromarray(np.concatenate(_pad_to(crops, max(c.shape[1] for c in crops)), axis=0)).save(path)
        written.append(path)
    (out_dir / f"random_{stem}.json").write_text(json.dumps(
        {"seed": a.seed, "n": a.random, "ids": ids, "ks": ks, "missing_ks": missing, "tile": a.tile,
         "pinhole": crop_info or None, "eval_dir": str(a.eval_dir), "manifest": str(a.manifest),
         "git_head": _git_head()}, indent=1) + "\n")
    return written


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--eval-dir", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--n", type=int, default=12)
    p.add_argument("--tile", type=int, default=256, help="side length of each panel in pixels")
    p.add_argument("--random", type=int, default=0, metavar="N", help="unselected mode: N seeded tiles")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--ks", type=int, nargs="+", default=[0, 1, 4, 8], help="K columns for --random")
    p.add_argument("--pinhole-crop", action="store_true", help="with --random: densest-pinhole crop")
    p.add_argument("--out-dir", type=Path, default=None, help="default <eval-dir>/gallery_random or gallery")
    a = p.parse_args(argv)
    rows = {r["id"]: r for r in load_manifest(a.manifest)}
    if a.random:
        return random_gallery(a, rows)
    deltas = {}  # pass 1: counts only, one tile in memory at a time
    for image_id, row in rows.items():
        labels = _labels(row)
        q = [summarize(image_counts(_load(a.eval_dir, k, image_id), labels))["quality"] for k in (0, 4)]
        deltas[image_id] = q[1] - q[0]
    drops, gains = select(deltas, a.n)
    out_dir = a.out_dir or a.eval_dir / "gallery"
    out_dir.mkdir(parents=True, exist_ok=True)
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
