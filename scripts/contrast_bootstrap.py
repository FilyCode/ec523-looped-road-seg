#!/usr/bin/env python3
"""Signed sum of a staff metric over (eval dir, K) terms, paired tile bootstrap on one shared draw (CPU-only).

statistic = sum_i sign_i * metric(pooled staff counts of DIR_i at K_i over the drawn tiles). Every term uses
the same draw_indices(n, n_boot, seed) over id-sorted manifest rows, so any linear contrast of A(dir, K)
(an interaction needs four terms; `paired_bootstrap.py --compare` gives only pairwise intervals) is
bootstrapped exactly. Reads staff masks pred_k{K}/masks/<id>.png as paired_bootstrap does. --metric is
quality (staff A, default), road_iou, cldice or boundary_iou (staff `summarize`). A draw on which any term is
undefined (no valid pixels) counts in n_undefined and makes ci95 None. Refused: a term without
pred_k{K}/masks, the same (DIR, K) twice, fewer than two terms, differing report.json ablations
(unless --allow-mixed-ablation). With --metric quality each term's pooled A is
checked against its report.json ordinary quality (K present in the report only; refuses on mismatch).
E3 interaction [A(4,cap16k4) - A(1,B)] - [A(4,main) - A(1,A)]:
Usage: contrast_bootstrap.py
 --term +$TEAM/runs/refiner_v1_cap16k4_s11/eval_dev:4 --term -$TEAM/runs/refiner_v1_capb_s11/eval_dev:1
 --term -$TEAM/runs/refiner_v1_s11/eval_dev:4 --term +$TEAM/runs/refiner_v1_k1_s11/eval_dev:1
 --manifest splits/manifests/dev.json --out OUT.json
 [--name NAME] [--metric quality] [--n-boot 2000] [--seed 7] [--allow-mixed-ablation]
"""
import argparse
import sys
from pathlib import Path

import numpy as np

try:
    from scripts import _bootstrap
except ImportError:
    import _bootstrap
from common import load_manifest, read_json, write_json  # staff
from metrics import Counts, summarize  # staff

from roadseg.runlog import git_state  # noqa: E402
from scripts import paired_bootstrap as pb  # noqa: E402
from scripts.paired_bootstrap import (  # noqa: E402
    LIMITATION,
    ablation_of,
    bootstrap_stat,
    checkpoint_sha256,
    draw_indices,
    tile_counts,
)

_ = _bootstrap
METRICS = ("quality", "road_iou", "cldice", "boundary_iou")


def metric_value(total, metric):
    """Staff `summarize` metric of pooled counts (1-D, pb.FIELDS order); None if no valid pixels."""
    counts = Counts(**{f: int(v) for f, v in zip(pb.FIELDS, total, strict=True)})
    return summarize(counts)[metric] if counts.valid else None


def parse_term(text):
    """'+DIR:K' / '-DIR:K' -> (sign, Path, k). The sign is required; K is after the last colon."""
    if not text or text[0] not in "+-":
        raise argparse.ArgumentTypeError(f"--term wants +DIR:K or -DIR:K (sign required), got {text!r}")
    d, sep, k = text[1:].rpartition(":")
    if not sep or not d or not k.isdigit():
        raise argparse.ArgumentTypeError(f"--term wants +DIR:K or -DIR:K with integer K, got {text!r}")
    return (1 if text[0] == "+" else -1), Path(d), int(k)


def contrast(terms, manifest, metric="quality", n_boot=2000, seed=7, name=None, allow_mixed_ablation=False,
             pairs_file=None):
    """terms: list of (sign, eval_dir, k). Returns the output dict (see module docstring)."""
    if metric not in METRICS:
        raise ValueError(f"metric {metric!r} not in {METRICS}")
    terms = [(s, Path(d).resolve(), int(k)) for s, d, k in terms]
    if len(terms) < 2:
        raise ValueError(f"a contrast needs at least two terms, got {len(terms)}")
    rows = sorted(load_manifest(manifest), key=lambda r: r["id"])
    seen = set()
    for _s, d, k in terms:
        if (d, k) in seen:
            raise ValueError(f"duplicate term {d}:{k}")
        seen.add((d, k))
        if not (d / f"pred_k{k}" / "masks").is_dir():
            raise FileNotFoundError(f"{d}: missing pred_k{k}/masks for K={k}")
    if metric == "quality":  # check_against_report compares staff quality only
        for _s, d, k in terms:
            report = d / "report.json"
            if report.exists() and str(k) not in read_json(report).get("ordinary", {}):
                continue  # K absent from the report (e.g. a K=1-only report): nothing to check against
            pb.check_against_report(d, {k: metric_value(tile_counts(d, rows, k).sum(axis=0), metric)})
    ablations = [ablation_of(d) for _s, d, _k in terms]
    if not allow_mixed_ablation and len(set(ablations)) > 1:
        raise ValueError("terms mix ablations "
                         f"{[(str(d), k, a) for (_s, d, k), a in zip(terms, ablations, strict=True)]}; "
                         "pass --allow-mixed-ablation to compare them deliberately")
    n, f = len(rows), len(pb.FIELDS)
    counts = np.hstack([tile_counts(d, rows, k) for _s, d, k in terms])
    signs = [s for s, _d, _k in terms]

    def stat(a):
        vals = [metric_value(a[i * f:(i + 1) * f], metric) for i in range(len(terms))]
        if any(v is None for v in vals):
            return None
        return float(sum(s * v for s, v in zip(signs, vals, strict=True)))

    blocks = None
    if pairs_file:   # KL-004/KL-080: resample whole abutment components, not tiles
        blocks = pb.blocks_of([r_["id"] for r_ in rows], pb.load_pairs(pairs_file))
        idx = pb.block_draw_indices(blocks, n_boot, seed)
    else:
        idx = draw_indices(n, n_boot, seed)
    r = bootstrap_stat(counts, stat, n_boot, seed, idx=idx)
    ci = None if r["lo"] is None else [r["lo"], r["hi"]]
    significant = None if ci is None else bool(ci[0] > 0 or ci[1] < 0)
    return {**git_state(), "name": name, "metric": metric,
            "terms": [{"sign": s, "dir": str(d), "k": k, "checkpoint_sha256": checkpoint_sha256(d),
                       "ablation": ab,
                       "point": metric_value(counts[:, i * f:(i + 1) * f].sum(axis=0), metric)}
                      for i, ((s, d, k), ab) in enumerate(zip(terms, ablations, strict=True))],
            "point": r["point"], "mean": r["mean"], "ci95": ci, "significant": significant,
            "n_undefined": r["n_undefined"], "n_tiles": n, "n_boot": n_boot, "seed": seed,
            "resample_unit": "abutment_component" if blocks else "tile",
            "pairs_file": str(pairs_file) if pairs_file else None,
            "n_blocks": len(blocks) if blocks else None,
            "manifest": str(manifest),
            "limitation": pb.BLOCK_LIMITATION if blocks else LIMITATION}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--term", type=parse_term, action="append", required=True,
                   help="+DIR:K or -DIR:K; repeatable")
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--name")
    p.add_argument("--metric", choices=METRICS, default="quality")
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--allow-mixed-ablation", action="store_true")
    p.add_argument("--blocks", type=Path, default=None,
                   help="abutment pairs JSON: resample whole components, not tiles (KL-004/KL-080)")
    argv = list(sys.argv[1:] if argv is None else argv)
    # argparse reads a value starting with '-' (a -DIR:K term) as a flag; bind it as --term=VALUE
    bound, it = [], iter(argv)
    for t in it:
        bound.append(f"--term={next(it, '')}" if t == "--term" else t)
    argv = bound
    a = p.parse_args(argv)
    res = contrast(a.term, a.manifest, a.metric, a.n_boot, a.seed, a.name, a.allow_mixed_ablation,
                   a.blocks)
    write_json(a.out, res)
    ci = res["ci95"]
    pt = "None" if res["point"] is None else "%.4f" % res["point"]
    undef = f"CI95 undefined ({res['n_undefined']} undefined draws)"
    ci_txt = "CI95 [%.4f, %.4f]" % tuple(ci) if ci else undef
    unit = res["resample_unit"] + (f" ({res['n_blocks']} blocks)" if res["n_blocks"] else "")
    print(f"{a.name or 'contrast'} [{a.metric}] point {pt}", ci_txt, f" resample unit: {unit}")
    print("note:", res["limitation"])
    return res


if __name__ == "__main__":
    main()
