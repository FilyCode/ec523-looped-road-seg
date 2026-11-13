#!/usr/bin/env python3
"""Per-tile quality A = 0.5 IoU + 0.3 clDice + 0.2 BoundaryIoU at two loop steps Ka and Kb (KL-128).

Reads <eval_dir>/pred_k{K}/masks/<id>.png and the manifest labels, exactly as paired_bootstrap.tile_counts
does (staff image_counts, staff summarize; nothing re-implemented). Per tile: id, domain, A_Ka, A_Kb,
delta = A_Kb - A_Ka, road pixels in the GT (label 3, valid), first guess empty (Ka mask has no road pixel).
Per domain: n, n worse / better / equal (delta <0 / >0 / ==0), median and quartiles of delta, pooled A at
Ka and Kb, and the 20 worst tiles (smallest delta). Pooled A (overall and per domain) must equal
<eval_dir>/report.json ordinary[K] (A to 1e-6); a mismatch raises after nothing is written. The check
needs the manifest to be the full manifest the eval dir was run on; --limit skips it.
Usage: per_tile_delta.py --eval-dir DIR --manifest splits/manifests/cv5_v1_fold0.json --ka 0 --kb 4
       --out per_tile_delta.json [--workers 4]
"""
import argparse
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

try:
    from scripts import _bootstrap
    from scripts.paired_bootstrap import FIELDS, quality, tile_counts
    from scripts.strata import ROAD
except ImportError:
    import _bootstrap
    from paired_bootstrap import FIELDS, quality, tile_counts
    from strata import ROAD
from common import load_manifest, read_json, write_json  # staff

from roadseg.runlog import git_state  # noqa: E402

_ = _bootstrap
DOMAINS = ("urban", "rural")
REPORT_TOL = 1e-6
N_WORST = 20


def _tile_job(args):
    """Staff counts of one tile at Ka and Kb, GT road pixel count, and the first-guess-empty flag."""
    eval_dir, row, ka, kb = args
    from PIL import Image
    ca = tile_counts(eval_dir, [row], ka)[0]
    cb = tile_counts(eval_dir, [row], kb)[0]
    with Image.open(row["label"]) as im:
        lab = np.asarray(im)
    with Image.open(Path(eval_dir) / f"pred_k{ka}" / "masks" / f"{row['id']}.png") as im:
        empty = not (np.asarray(im) > 0).any()
    return {"id": row["id"], "domain": row["domain"], "ca": ca, "cb": cb,
            "gt_road_px": int(((lab == ROAD)).sum()), "first_guess_empty": bool(empty)}


def delta_stats(deltas):
    """n, worse/better/equal counts and median + quartiles of an array of per-tile deltas (empty: None)."""
    d = np.asarray(deltas, dtype=float)
    if d.size == 0:
        return {"n": 0, "n_worse": 0, "n_better": 0, "n_equal": 0, "median": None, "q25": None, "q75": None}
    q25, med, q75 = np.percentile(d, [25, 50, 75])
    return {"n": int(d.size), "n_worse": int((d < 0).sum()), "n_better": int((d > 0).sum()),
            "n_equal": int((d == 0).sum()), "median": float(med), "q25": float(q25), "q75": float(q75)}


def summarize_domain(tiles):
    """Per-domain block from tile dicts holding ca, cb (count vectors), A_Ka, A_Kb, delta."""
    out = delta_stats([t["delta"] for t in tiles])
    out["pooled_A_Ka"] = quality(np.sum([t["ca"] for t in tiles], axis=0)) if tiles else None
    out["pooled_A_Kb"] = quality(np.sum([t["cb"] for t in tiles], axis=0)) if tiles else None
    worst = sorted(tiles, key=lambda t: (t["delta"], t["id"]))[:N_WORST]
    out["worst20"] = [{k: t[k] for k in ("id", "A_Ka", "A_Kb", "delta", "gt_road_px", "first_guess_empty")}
                      for t in worst]
    return out


def check_pooled(eval_dir, blocks, ka, kb):
    """Pooled A at Ka and Kb, overall and per domain, against report.json ordinary[K]; raise on mismatch."""
    rep = read_json(Path(eval_dir) / "report.json")["ordinary"]
    checks = {}
    for dom, blk in blocks.items():
        if blk["n"] == 0:
            continue
        for k, key in ((ka, "pooled_A_Ka"), (kb, "pooled_A_Kb")):
            want_blk = rep[str(k)]["overall"] if dom == "overall" else rep[str(k)]["by_domain"].get(dom)
            if want_blk is None:
                raise KeyError(f"report.json ordinary[{k}] has no {dom} block to check")
            want = want_blk["quality"]
            diff = abs(blk[key] - want)
            checks[f"{dom}_K{k}"] = {"A": blk[key], "report_A": want, "abs_diff": diff}
            if diff > REPORT_TOL:
                raise AssertionError(f"{dom} K={k}: pooled A {blk[key]!r} != report.json ordinary quality "
                                     f"{want!r} (|diff| {diff:.2e} > {REPORT_TOL}); manifest is not the "
                                     f"full manifest of {eval_dir}, or the masks are stale")
    return checks


def run(eval_dir, manifest, ka, kb, workers, limit=None):
    rows = sorted(load_manifest(manifest), key=lambda r: r["id"])
    if limit:
        rows = rows[:limit]
    t0 = time.time()
    with Pool(workers) as pool:
        raw = pool.map(_tile_job, [(str(eval_dir), r, ka, kb) for r in rows], chunksize=4)
    from metrics import Counts, summarize  # staff

    def a_of(c):
        return summarize(Counts(**{f: int(v) for f, v in zip(FIELDS, c, strict=True)}))["quality"]

    tiles = [{**t, "A_Ka": a_of(t["ca"]), "A_Kb": a_of(t["cb"])} for t in raw]
    for t in tiles:
        t["delta"] = t["A_Kb"] - t["A_Ka"]
    blocks = {"overall": summarize_domain(tiles)}
    for dom in DOMAINS:
        blocks[dom] = summarize_domain([t for t in tiles if t["domain"] == dom])
    check = {"status": "skipped_limit"} if limit else check_pooled(eval_dir, blocks, ka, kb)
    return {**git_state(), "eval_dir": str(eval_dir), "manifest": str(manifest), "ka": ka, "kb": kb,
            "n_tiles": len(tiles), "limit": limit, "seconds": round(time.time() - t0, 1),
            "report_check": check, "blocks": blocks,
            "tiles": [{k: t[k] for k in ("id", "domain", "A_Ka", "A_Kb", "delta", "gt_road_px",
                                         "first_guess_empty")} for t in tiles]}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--eval-dir", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--ka", type=int, default=0)
    p.add_argument("--kb", type=int, default=4)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--limit", type=int, default=None, help="first N id-sorted tiles (timing; skips check)")
    a = p.parse_args(argv)
    res = run(a.eval_dir, a.manifest, a.ka, a.kb, a.workers, a.limit)
    write_json(a.out, res)
    for dom, b in res["blocks"].items():
        if b["n"]:
            print(f"{dom:7s} n={b['n']:4d} worse={b['n_worse']} better={b['n_better']} equal={b['n_equal']} "
                  f"median delta={b['median']:+.4f} pooled A{a.ka}={b['pooled_A_Ka']:.4f} "
                  f"A{a.kb}={b['pooled_A_Kb']:.4f}")
    return res


if __name__ == "__main__":
    main()
