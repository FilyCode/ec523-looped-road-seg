#!/usr/bin/env python3
"""Weak-point probes of a run_eval out dir (CPU only; dev labels; owner 2026-11-24 weak-point analysis).

  holefill RUN_DIR --out OUT.json
      Label-free hole filling of the K4 mask: every enclosed background component of the predicted road
      mask with area <= cap px is set to road, for cap in CAPS (0 = raw). Pooled staff metrics overall and
      per domain. Shows whether the K-loop's interior hole lattice (KL-094) costs score.
  edgeoffset RUN_DIR --out OUT.json [--n 150] [--seed 7]
      (1) Signed distance of every pixel in the K4 prediction's 3-px boundary band (the staff BIoU band,
      cli/metrics.py) to the GT road edge: + outside GT, - inside GT (0 = on GT's inner edge), clipped
      to +-20. (2) Width bias: at GT skeleton pixels the prediction covers, predicted local width
      2*EDT(pred) against GT local width 2*EDT(GT), median per GT-width bin. Tiles without GT road or
      without prediction are skipped.

Instruments as scripts/width_recall.py (D011): GT road = label 3, valid = label != 0, prediction =
K4 mask & valid.
Reads RUN_DIR/pred_k4/masks/<id>.png and the dev manifest (--manifest).
"""
import argparse
import random

import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion, binary_fill_holes, distance_transform_edt, label
from skimage.morphology import skeletonize

try:
    from scripts import _bootstrap
except ImportError:
    import _bootstrap
from common import load_manifest, write_json  # staff
from metrics import SQUARE, image_counts, summarize  # staff

from roadseg.runlog import git_state  # noqa: E402

_ = _bootstrap
CAPS = (0, 4, 16, 64, 256, 1024)
WIDTH_BINS = ((0, 8), (8, 16), (16, 32), (32, None))
CLIP = 20


def read_tile(run_dir, row):
    """(labels, gt road, K4 prediction & valid) of one manifest row."""
    lab = np.asarray(Image.open(row["label"]))
    valid = lab != 0
    pred = (np.asarray(Image.open(f"{run_dir}/pred_k4/masks/{row['id']}.png")) > 0) & valid
    return lab, lab == 3, pred


def fill_small_holes(pred, cap):
    """pred with every enclosed background component of area <= cap set to road (cap 0: unchanged)."""
    if cap == 0:
        return pred
    lb, _ = label(binary_fill_holes(pred) & ~pred)
    sizes = np.bincount(lb.ravel())
    small = sizes <= cap
    small[0] = False
    return pred | small[lb]


def holefill(run_dir, rows):
    acc = {}
    for row in rows:
        lab, _, pred = read_tile(run_dir, row)
        for cap in CAPS:
            counts = image_counts(fill_small_holes(pred, cap).astype(np.float32), lab)
            for dom in ("all", row["domain"]):
                key = (dom, cap)
                acc[key] = counts if key not in acc else acc[key] + counts
    return {f"{dom}|cap{cap}": summarize(c) for (dom, cap), c in sorted(acc.items())}


def band(mask):
    """The staff BIoU boundary band: mask minus its 3x SQUARE erosion."""
    return mask & ~binary_erosion(mask, structure=SQUARE, iterations=3, border_value=0)


def signed_edge_distance(gt):
    """Per pixel: distance to GT road (> 0) outside GT, -(distance to background - 1) (<= 0) inside GT."""
    return np.where(gt, -(distance_transform_edt(gt) - 1), distance_transform_edt(~gt))


def width_bin(w):
    for lo, hi in WIDTH_BINS:
        if w > lo and (hi is None or w <= hi):
            return f"{lo}-{hi if hi is not None else 'inf'}"
    return None


def edgeoffset(run_dir, rows):
    hist, pairs = {}, {}
    for row in rows:
        _, gt, pred = read_tile(run_dir, row)
        if not gt.any() or not pred.any():
            continue
        d = np.clip(np.round(signed_edge_distance(gt)[band(pred)]).astype(int), -CLIP, CLIP)
        values, counts = np.unique(d, return_counts=True)
        sk = skeletonize(gt) & pred
        wg, wp = 2 * distance_transform_edt(gt)[sk], 2 * distance_transform_edt(pred)[sk]
        for dom in ("all", row["domain"]):
            h = hist.setdefault(dom, {})
            for v, c in zip(values.tolist(), counts.tolist(), strict=True):
                h[v] = h.get(v, 0) + c
            pairs.setdefault(dom, []).append(np.stack([wg, wp], 1))
    width = {}
    for dom, chunks in pairs.items():
        a = np.concatenate(chunks)
        bins = np.array([width_bin(w) for w in a[:, 0]])
        width[dom] = {b: {"n": int((bins == b).sum()), "gt_median": float(np.median(a[bins == b, 0])),
                          "pred_median": float(np.median(a[bins == b, 1])),
                          "ratio_median": float(np.median(a[bins == b, 1] / a[bins == b, 0]))}
                      for b in sorted(set(bins.tolist())) if b is not None}
    summary = {}
    for dom, h in hist.items():
        total = sum(h.values())
        summary[dom] = {"band_px": total, "mean_signed_px": sum(k * v for k, v in h.items()) / total,
                        "share_within_2px": sum(v for k, v in h.items() if abs(k) <= 2) / total,
                        "share_inside_le_minus20": h.get(-CLIP, 0) / total,
                        "share_outside_ge_20": h.get(CLIP, 0) / total}
    hist_out = {d: {str(k): v for k, v in sorted(h.items())} for d, h in hist.items()}
    return {"band_signed_distance_hist": hist_out, "band_summary": summary, "width": width}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("probe", choices=("holefill", "edgeoffset"))
    p.add_argument("run_dir")
    p.add_argument("--out", required=True)
    p.add_argument("--manifest", default="splits/manifests/dev.json")
    p.add_argument("--n", type=int, default=0, help="random tile subset (0 = all; edgeoffset default 150)")
    p.add_argument("--seed", type=int, default=7)
    a = p.parse_args()
    rows = load_manifest(a.manifest)
    n = a.n or (150 if a.probe == "edgeoffset" else 0)
    if n:
        rows = random.Random(a.seed).sample(rows, n)
    result = (holefill if a.probe == "holefill" else edgeoffset)(a.run_dir, rows)
    write_json(a.out, {"probe": a.probe, "run_dir": a.run_dir, "n_tiles": len(rows), "seed": a.seed,
                       "git": git_state(), "result": result})
    print(f"WEAK_POINTS {a.probe} n={len(rows)} -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
