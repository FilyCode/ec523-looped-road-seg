#!/usr/bin/env python3
"""Pinhole artefact: do small interior holes in refiner masks move clDice / skeleton precision / BIoU?

Per (run, K), pooled staff image_counts (cli/metrics.py) on the raw mask and on masks whose interior
background components of <= fill-max px are filled (one variant per threshold), overall and per domain.
Also: number of holes <= 16 px, hole-pixel histogram over (row mod 16, col mod 16), and the
predicted-skeleton / true-skeleton ratio. Mask = nonzero pixel of pred_k{K}/masks/<id>.png (id is
'<domain>/<n>'), passed to staff image_counts as 0/1 float32, exactly like paired_bootstrap.tile_counts.
A "hole" is a background component (4-connected) that does not touch the image border; the fill
touches nothing else. Raw pooled counts and A must equal <eval_dir>/report.json ordinary[K].overall
(counts exactly, A to 1e-6); the result is recorded under report_check and a mismatch exits non-zero
after the JSON is written. Full-set only: --limit skips the check.
Usage: pinholes.py --eval-dir NAME=DIR[@0,1] ... --manifest splits/manifests/dev.json
       --ks 0,1,2,4,8 --fill-max 16,256 --out pinholes.json [--workers 4] [--limit N]
"""
import argparse
import sys
import time
from dataclasses import asdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

try:
    from scripts import _bootstrap
except ImportError:
    import _bootstrap
from common import load_manifest, read_json, write_json  # staff
from metrics import Counts, image_counts, summarize  # staff

from roadseg.runlog import git_state  # noqa: E402

_ = _bootstrap
FIELDS = list(Counts.__dataclass_fields__)
HOLE_SMALL = 16     # "pinhole" size used for the hole counts and the offset histogram
DOMAINS = ("urban", "rural")
REPORT_TOL = 1e-6


def _interior_components(mask):
    """(labels, sizes) of background components (4-connected) not touching the image border."""
    lab, n = ndimage.label(~mask)
    if n == 0:
        return lab, np.zeros(1, dtype=np.int64)
    sizes = np.bincount(lab.ravel(), minlength=n + 1)
    border = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    sizes[border] = 0           # outer background is never a hole
    sizes[0] = 0
    return lab, sizes


def fill_holes(mask, fill_max):
    """mask with interior background components of <= fill_max px set to road (never removes road)."""
    lab, sizes = _interior_components(mask)
    small = (sizes > 0) & (sizes <= fill_max)
    return mask | small[lab]


def hole_stats(mask, max_px=HOLE_SMALL):
    """(number of holes <= max_px, 16x16 int64 histogram of their pixels over (row mod 16, col mod 16))."""
    lab, sizes = _interior_components(mask)
    small = (sizes > 0) & (sizes <= max_px)
    sel = small[lab]
    rows, cols = np.nonzero(sel)
    hist = np.zeros((16, 16), dtype=np.int64)
    np.add.at(hist, (rows % 16, cols % 16), 1)
    return int(small.sum()), hist


def _counts(mask, labels):
    c = asdict(image_counts(mask.astype(np.float32), labels))
    return [c[f] for f in FIELDS]


def tile_result(mask_path, label_path, fills):
    """Staff counts for the raw mask and each filled variant, plus hole stats, for one tile."""
    with Image.open(mask_path) as im:
        mask = np.asarray(im) > 0
    with Image.open(label_path) as im:
        labels = np.asarray(im)
    raw = _counts(mask, labels)
    counts = {"raw": raw}
    for t in fills:
        f = fill_holes(mask, t)
        same = (f == mask).all()  # identical mask, identical counts: skip the slow staff call
        counts[f"fill{t}"] = raw if same else _counts(f, labels)
    n, hist = hole_stats(mask)
    return {"counts": counts, "n_holes": n, "hist": hist}


def _metrics(total):
    c = Counts(**{f: int(v) for f, v in zip(FIELDS, total, strict=True)})
    s = summarize(c)
    s["pred_over_true_skeleton"] = (c.predicted_skeleton / c.true_skeleton) if c.true_skeleton else None
    return s


def aggregate(tiles, variants):
    """Pool per-tile results (each with domain, counts, n_holes, hist) into one block."""
    out = {"n_tiles": len(tiles), "holes_le16": int(sum(t["n_holes"] for t in tiles)),
           "hole_px_hist16": sum((t["hist"] for t in tiles), np.zeros((16, 16), np.int64)).tolist()}
    for v in ("raw", *variants):
        out[v] = _metrics(np.sum([t["counts"][v] for t in tiles], axis=0))
    return out


def _work(args):
    key, row, k, eval_dir, fills = args
    path = Path(eval_dir) / f"pred_k{k}" / "masks" / f"{row['id']}.png"
    return key, row["domain"], tile_result(path, row["label"], fills)


def parse_eval_dir(spec, default_ks):
    name, _, rest = spec.partition("=")
    if not rest:
        raise ValueError(f"--eval-dir expects NAME=DIR[@K,K], got {spec!r}")
    d, _, ks = rest.partition("@")
    return name, Path(d), ([int(x) for x in ks.split(",")] if ks else list(default_ks))


def report_check(eval_dir, k, raw):
    """Raw pooled counts (exact) and A (1e-6) against report.json ordinary[K].overall."""
    rep = Path(eval_dir) / "report.json"
    if not rep.exists():
        return {"status": "no_report"}
    want = read_json(rep)["ordinary"][str(k)]["overall"]
    got = raw
    same_counts = got["counts"] == want["counts"]
    diff = abs(got["quality"] - want["quality"])
    return {"status": "ok" if same_counts and diff <= REPORT_TOL else "MISMATCH",
            "A": got["quality"], "report_A": want["quality"], "abs_diff": diff, "counts_equal": same_counts}


def run(evals, manifest, ks, fills, workers, limit=None):
    rows = sorted(load_manifest(manifest), key=lambda r: r["id"])
    if limit:
        rows = rows[:limit]
    variants = [f"fill{t}" for t in fills]
    jobs = []
    for name, d, rks in evals:
        for k in rks:
            for row in rows:
                jobs.append(((name, k), row, k, d, fills))
    t0 = time.time()
    results = {}
    with Pool(workers) as pool:
        for key, domain, res in pool.imap_unordered(_work, jobs, chunksize=4):
            results.setdefault(key, []).append({"domain": domain, **res})
    runs, bad = {}, []
    for name, d, rks in evals:
        runs[name] = {"eval_dir": str(d), "K": {}}
        for k in rks:
            tiles = results[(name, k)]  # sums are order-free
            blk = {"overall": aggregate(tiles, variants)}
            for dom in DOMAINS:
                sel = [t for t in tiles if t["domain"] == dom]
                blk[dom] = aggregate(sel, variants) if sel else None
            blk["report_check"] = ({"status": "skipped_limit"} if limit else
                                   report_check(d, k, blk["overall"]["raw"]))
            if blk["report_check"]["status"] == "MISMATCH":
                bad.append(f"{name} K={k}")
            runs[name]["K"][str(k)] = blk
    return {**git_state(), "manifest": str(manifest), "n_tiles": len(rows), "ks": ks, "fill_max": list(fills),
            "hole_def": "background 4-connected component not touching the border; holes_le16 counts <=16 px",
            "inputs": {n: str(d) for n, d, _ in evals}, "limit": limit, "workers": workers,
            "seconds": round(time.time() - t0, 1), "runs": runs}, bad


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--eval-dir", action="append", required=True, help="NAME=DIR or NAME=DIR@K,K (repeatable)")
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--ks", default="0,1,2,4,8")
    p.add_argument("--fill-max", default="16,256")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int, default=None, help="first N id-sorted tiles (timing; skips check)")
    a = p.parse_args(argv)
    ks = [int(x) for x in a.ks.split(",")]
    fills = tuple(int(x) for x in a.fill_max.split(","))
    evals = [parse_eval_dir(s, ks) for s in a.eval_dir]
    res, bad = run(evals, a.manifest, ks, fills, a.workers, a.limit)
    write_json(a.out, res)
    for name, r in res["runs"].items():
        for k, blk in r["K"].items():
            o = blk["overall"]
            print(f"{name} K={k} holes<=16={o['holes_le16']} A raw={o['raw']['quality']:.4f} "
                  + " ".join(f"{v}={o[v]['quality']:.4f}" for v in (f"fill{t}" for t in fills))
                  + f" check={blk['report_check']['status']}")
    if bad:
        print("REPORT MISMATCH:", ", ".join(bad), file=sys.stderr)
        sys.exit(1)
    return res


if __name__ == "__main__":
    main()
