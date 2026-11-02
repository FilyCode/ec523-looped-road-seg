#!/usr/bin/env python3
"""Mask post-processing sweep on saved dev predictions, and a gallery of the worst K4 tiles.

sweep: for each run NAME=eval_dir (reference arm w3_gridd4, seeds 11/12/13) and each setting (T, r), the
  saved binary masks of pred_k1, pred_k2, pred_k4 and pred_stress_k4 are post-processed and scored with the
  staff image_counts / summarize / leaderboard_score (cli/metrics.py), pooled over the dev manifest exactly as
  scripts/screen_table.py fill16 does (stress masks are scored against the ordinary dev labels, as there).
  Setting (T, r): first morphological closing with a disk of radius r (r=0: none), then removal of every
  8-connected road component with fewer than T px (T=0: none). (0, 0) is the raw mask. The raw score and the
  pooled raw counts of every set must equal <eval_dir>/report.json (score to 1e-6, counts exactly); a
  mismatch aborts before anything is written. Output: JSON per seed per setting with the score, A at K1/K2/K4/
  stress K4 and IoU / clDice / BIoU at K4.
worst30: the N dev tiles with the lowest K4 quality A of one eval dir (A recomputed with the staff
  image_counts from pred_k4), as contact sheets: RGB | GT | y0 (pred_k0) | K4 mask | error overlay
  (red: false positive, blue: false negative, white: true positive, dark blue: ignore).
Usage: postproc_sweep.py sweep --eval-dir s11=DIR ... --manifest splits/manifests/dev.json
       --out F.json [--workers N]
       postproc_sweep.py worst30 --eval-dir DIR --manifest splits/manifests/dev.json --out-dir D [--n 30]
"""
import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

try:
    from scripts import _bootstrap, gallery
except ImportError:
    import _bootstrap
    import gallery
from common import load_manifest, read_json, write_json  # staff
from metrics import Counts, image_counts, leaderboard_score, summarize  # staff

from roadseg.runlog import git_state  # noqa: E402

_ = _bootstrap
FIELDS = list(Counts.__dataclass_fields__)
SETS = (("k1", "pred_k1", "ordinary", "1"), ("k2", "pred_k2", "ordinary", "2"),
        ("k4", "pred_k4", "ordinary", "4"), ("stress4", "pred_stress_k4", "stress", "4"))
TS = (0, 16, 64, 256, 1024)
RS = (0, 1, 2, 3)
TOL = 1e-6
EIGHT = np.ones((3, 3), bool)


def setting_name(t, r):
    return f"T{t}_r{r}"


def all_settings():
    return [(t, r) for t in TS for r in RS]


def disk(r):
    """Boolean (2r+1)^2 structuring element: pixels within Euclidean distance r of the centre."""
    y, x = np.ogrid[-r:r + 1, -r:r + 1]
    return (x * x + y * y) <= r * r


def remove_small_components(mask, t):
    """mask without its 8-connected road components of fewer than t px (t <= 1 returns mask unchanged)."""
    if t <= 1:
        return mask
    lab, n = ndimage.label(mask, structure=EIGHT)
    if n == 0:
        return mask
    sizes = np.bincount(lab.ravel(), minlength=n + 1)
    keep = sizes >= t
    keep[0] = False
    return keep[lab]


def close_disk(mask, r):
    """Morphological closing with a disk of radius r. The mask is zero-padded by r+1 first, so closing does
    not erode road at the image border (scipy's erosion treats outside as background)."""
    if r <= 0:
        return mask
    pad = r + 1
    padded = np.pad(mask, pad)
    closed = ndimage.binary_closing(padded, structure=disk(r))
    return closed[pad:-pad, pad:-pad]


def apply_setting(mask, t, r):
    return remove_small_components(close_disk(mask, r), t)


def _counts(mask, labels):
    c = image_counts(mask.astype(np.float32), labels)
    return [getattr(c, f) for f in FIELDS]


def tile_counts(mask_path, label_path, settings):
    """{setting_name: counts list} for one tile; a setting whose mask equals an earlier one reuses its counts
    (the staff call dominates the cost)."""
    with Image.open(mask_path) as im:
        mask = np.asarray(im) > 0
    with Image.open(label_path) as im:
        labels = np.asarray(im)
    out, seen = {}, {}
    for t, r in settings:
        m = apply_setting(mask, t, r)
        key = m.tobytes()
        if key not in seen:
            seen[key] = _counts(m, labels)
        out[setting_name(t, r)] = seen[key]
    return out


def _work(args):
    run, sname, mask_path, label, settings = args
    return run, sname, tile_counts(mask_path, label, settings)


def pooled(count_lists):
    """Staff summarize() of the summed per-tile counts."""
    total = np.sum(count_lists, axis=0)
    return summarize(Counts(**{f: int(v) for f, v in zip(FIELDS, total, strict=True)}))


def check_raw(run, eval_dir, sums, score_raw):
    """Raw pooled counts of each set == report.json counts (exact) and raw score == report score (1e-6)."""
    rep = read_json(Path(eval_dir) / "report.json")
    bad = []
    for sname, _d, which, k in SETS:
        block = rep["ordinary"][k]["overall"] if which == "ordinary" else rep["stress_by_k"][k]["overall"]
        got = sums[sname]["T0_r0"]
        if got["counts"] != block["counts"]:
            bad.append(f"{run} {sname}: pooled raw counts differ from report.json")
    if abs(score_raw - rep["score"]) > TOL:
        bad.append(f"{run}: raw score {score_raw} vs report.json score {rep['score']}")
    return bad


def run_sweep(evals, manifest, workers, limit=None):
    rows = sorted(load_manifest(manifest), key=lambda r: r["id"])
    if limit:
        rows = rows[:limit]
    settings = all_settings()
    jobs = [(run, sname, Path(d) / sub / "masks" / f"{r['id']}.png", r["label"], settings)
            for run, d in evals for sname, sub, _w, _k in SETS for r in rows]
    t0 = time.time()
    per = {}
    with Pool(workers) as pool:
        for run, sname, res in pool.imap_unordered(_work, jobs, chunksize=2):
            per.setdefault((run, sname), []).append(res)
    runs, bad = {}, []
    for run, d in evals:
        sums = {sname: {setting_name(t, r): pooled([x[setting_name(t, r)] for x in per[(run, sname)]])
                        for t, r in settings} for sname, *_ in SETS}
        res = {}
        for t, r in settings:
            n = setting_name(t, r)
            a = {s: sums[s][n]["quality"] for s, *_ in SETS}
            k4 = sums["k4"][n]
            res[n] = {"T": t, "r": r, "score": leaderboard_score(a["k1"], a["k2"], a["k4"], a["stress4"]),
                      "A": {"k1": a["k1"], "k2": a["k2"], "k4": a["k4"], "stress4": a["stress4"]},
                      "k4": {m: k4[m] for m in ("road_iou", "cldice", "boundary_iou")}}
        if not limit:
            bad += check_raw(run, d, sums, res["T0_r0"]["score"])
        runs[run] = {"eval_dir": str(d), "settings": res}
    return {**git_state(), "manifest": str(manifest), "n_tiles": len(rows), "limit": limit,
            "order": "closing (disk r) then removal of 8-connected components < T px",
            "seconds": round(time.time() - t0, 1), "runs": runs}, bad


def markdown(result):
    runs = list(result["runs"])
    head = "| setting | " + " | ".join(f"score {r}" for r in runs) + " | mean | d vs raw |"
    lines = [head, "|" + "---|" * (len(runs) + 3)]
    means = {n: np.mean([result["runs"][r]["settings"][n]["score"] for r in runs])
             for n in result["runs"][runs[0]]["settings"]}
    for n, m in means.items():
        sc = " | ".join(f"{result['runs'][r]['settings'][n]['score']:.4f}" for r in runs)
        lines.append(f"| {n} | {sc} | {m:.4f} | {m - means['T0_r0']:+.4f} |")
    return "\n".join(lines)


def _a4(args):
    path, label = args
    with Image.open(path) as im:
        mask = np.asarray(im) > 0
    with Image.open(label) as im:
        labels = np.asarray(im)
    return summarize(image_counts(mask.astype(np.float32), labels))["quality"]


def worst_ids(quality, n):
    """The n ids with the lowest quality (ties by id)."""
    return sorted(quality, key=lambda i: (quality[i], i))[:n]


def error_overlay(mask, labels):
    valid, truth = labels != 0, labels == 3
    m = mask & valid
    d = np.zeros(truth.shape + (3,), np.uint8)
    d[m & truth] = (235, 235, 235)
    d[m & ~truth] = (220, 40, 40)
    d[~m & truth] = (60, 120, 255)
    d[~valid] = (40, 40, 100)
    return d


def worst_rows(row, eval_dir, tile):
    labels = gallery._labels(row)
    valid, truth = labels != 0, labels == 3
    y0 = gallery._load(eval_dir, 0, row["id"]) >= 0.5
    k4 = gallery._load(eval_dir, 4, row["id"]) >= 0.5
    with Image.open(row["image"]) as im:
        rgb = np.asarray(im.convert("RGB"))
    gt = gallery._gray(truth)
    gt[~valid] = (60, 60, 140)
    panels = [(rgb, Image.BILINEAR), (gt, Image.NEAREST), (gallery._gray(y0 & valid), Image.NEAREST),
              (gallery._gray(k4 & valid), Image.NEAREST), (error_overlay(k4, labels), Image.NEAREST)]
    return np.concatenate([gallery._fit(a, tile, r) for a, r in panels], axis=1)


def run_worst(eval_dir, manifest, out_dir, n, workers, tile=256, per_sheet=10):
    rows = {r["id"]: r for r in load_manifest(manifest)}
    ids = sorted(rows)
    with Pool(workers) as pool:
        qs = pool.map(_a4, [(Path(eval_dir) / "pred_k4" / "masks" / f"{i}.png", rows[i]["label"])
                            for i in ids])
    quality = dict(zip(ids, qs, strict=True))
    worst = worst_ids(quality, n)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for s in range(0, len(worst), per_sheet):
        chunk = worst[s:s + per_sheet]
        path = out_dir / f"worst_k4_{s // per_sheet + 1}.png"
        sheet = np.concatenate([worst_rows(rows[i], eval_dir, tile) for i in chunk], axis=0)
        Image.fromarray(sheet).save(path)
        path.with_suffix(".txt").write_text("".join(f"{i}\tA_K4={quality[i]:.4f}\n" for i in chunk))
        written.append(path)
    write_json(out_dir / "worst_k4.json", {**git_state(), "eval_dir": str(eval_dir), "n": n,
                                           "columns": "RGB|GT|y0 (pred_k0)|K4|error (red FP, blue FN)",
                                           "tiles": [{"id": i, "A_k4": quality[i]} for i in worst]})
    return written


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sweep")
    s.add_argument("--eval-dir", action="append", required=True, help="NAME=DIR (repeatable)")
    s.add_argument("--manifest", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--workers", type=int, default=1)
    s.add_argument("--limit", type=int, default=None, help="first N id-sorted tiles (skips the check)")
    g = sub.add_parser("worst30")
    g.add_argument("--eval-dir", type=Path, required=True)
    g.add_argument("--manifest", type=Path, required=True)
    g.add_argument("--out-dir", type=Path, required=True)
    g.add_argument("--n", type=int, default=30)
    g.add_argument("--workers", type=int, default=1)
    a = p.parse_args(argv)
    if a.cmd == "worst30":
        for path in run_worst(a.eval_dir, a.manifest, a.out_dir, a.n, a.workers):
            print(path)
        return None
    evals = [tuple(x.split("=", 1)) for x in a.eval_dir]
    res, bad = run_sweep(evals, a.manifest, a.workers, a.limit)
    if bad:
        print("RAW CHECK FAILED, nothing written:\n" + "\n".join(bad), file=sys.stderr)
        sys.exit(1)
    write_json(a.out, res)
    print(markdown(res))
    return res


if __name__ == "__main__":
    main()
