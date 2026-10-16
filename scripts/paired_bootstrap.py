#!/usr/bin/env python3
"""Paired tile bootstrap of A(4)-A(0) and A(4)-A(1) on one eval dir (needs pred_k0/1/4 masks/).

Reads staff predict's masks/<id>.png (prob >= 0.5, the only thing image_counts uses), so the
probabilities need not be kept. Per-tile staff image_counts are computed once; each resample draws
tiles with replacement and pools counts with staff summarize.
Usage: paired_bootstrap.py --eval-dir DIR --manifest splits/manifests/dev.json
"""
import argparse
from dataclasses import asdict, fields
from pathlib import Path

import numpy as np
from PIL import Image

try:
    from scripts import _bootstrap
except ImportError:
    import _bootstrap
from common import load_manifest, read_json, write_json  # staff
from metrics import Counts, image_counts, summarize  # staff

from roadseg.runlog import git_state  # noqa: E402

_ = _bootstrap
KS = (0, 1, 4)
LIMITATION = "plain tile bootstrap; spatial correlation not modelled"
FIELDS = [f.name for f in fields(Counts)]


def tile_counts(eval_dir, rows, k):
    """(n_tiles, n_fields) int64 array of staff per-tile counts for pred_k{k}."""
    out = []
    for row in rows:
        with Image.open(Path(eval_dir) / f"pred_k{k}" / "masks" / f"{row['id']}.png") as im:
            prob = (np.asarray(im) > 0).astype(np.float32)  # staff mask = (prob >= 0.5) * 255
        with Image.open(row["label"]) as im:
            labels = np.asarray(im)
        out.append([asdict(image_counts(prob, labels))[f] for f in FIELDS])
    return np.asarray(out, dtype=np.int64)


def quality(total):
    return summarize(Counts(**{f: int(v) for f, v in zip(FIELDS, total, strict=True)}))["quality"]


def _ci(diffs):
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return [float(lo), float(hi)]


def checkpoint_sha256(eval_dir):
    """Checkpoint hash from staff predict's pred_k4/run.json, else report.json."""
    eval_dir = Path(eval_dir)
    for f in (eval_dir / "pred_k4" / "run.json", eval_dir / "report.json"):
        if f.exists():
            return read_json(f)["checkpoint_sha256"]
    raise FileNotFoundError(f"no checkpoint_sha256 source (pred_k4/run.json or report.json) in {eval_dir}")


def check_against_report(eval_dir, point, tol=1e-9):
    """Assert pooled full-set A per K equals report.json ordinary quality; warn if no report.json."""
    report = Path(eval_dir) / "report.json"
    if not report.exists():
        print(f"WARNING: {report} absent; pooled A not cross-checked")
        return
    ordinary = read_json(report)["ordinary"]
    for k in KS:
        want = ordinary[str(k)]["overall"]["quality"]
        if abs(point[k] - want) > tol:
            raise AssertionError(
                f"K={k}: bootstrap pooled A={point[k]!r} != report.json ordinary quality={want!r}"
                f" (tol {tol}); manifest/eval-dir mismatch?")


def bootstrap(eval_dir, manifest, n_boot=2000, seed=7):
    rows = sorted(load_manifest(manifest), key=lambda r: r["id"])
    counts = {k: tile_counts(eval_dir, rows, k) for k in KS}
    n = len(rows)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    qs = {k: np.array([quality(counts[k][i].sum(axis=0)) for i in idx]) for k in KS}
    point = {k: quality(counts[k].sum(axis=0)) for k in KS}
    check_against_report(eval_dir, point)
    out = {**git_state(), "checkpoint_sha256": checkpoint_sha256(eval_dir), "n_tiles": n, "n_boot": n_boot,
           "seed": seed, "eval_dir": str(eval_dir), "manifest": str(manifest),
           "A": {str(k): point[k] for k in KS}, "limitation": LIMITATION}
    for name, hi_k, lo_k in (("A4_minus_A0", 4, 0), ("A4_minus_A1", 4, 1)):
        d = qs[hi_k] - qs[lo_k]
        out[name] = {"point": point[hi_k] - point[lo_k], "mean": float(d.mean()), "ci95": _ci(d)}
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--eval-dir", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=7)
    a = p.parse_args(argv)
    res = bootstrap(a.eval_dir, a.manifest, a.n_boot, a.seed)
    write_json(a.eval_dir / "bootstrap.json", res)
    for key in ("A4_minus_A0", "A4_minus_A1"):
        print(key, "mean %.4f  CI95 [%.4f, %.4f]" % (res[key]["mean"], *res[key]["ci95"]))
    print("note:", LIMITATION)
    return res


if __name__ == "__main__":
    main()
