#!/usr/bin/env python3
"""k-fold cross-validation folds over every labelled tile (train, dev and holdout): whole connected components
of the abutment graph (splits/abutment_v1.json) per fold, so abutting tiles never sit in different folds,
balanced in tile count and per-domain count (roadseg.abutment.CV_OBJECTIVE). Reads only the split CSV and the
pairs JSON. Writes splits/cv5_v1.json and prints the balance table."""
import argparse
import json
from collections import Counter
from pathlib import Path

import _bootstrap  # noqa: F401

from roadseg import abutment, data, runlog

SPLITS = ("train", "dev", "holdout")


def _rel(path):
    p = Path(path).resolve()
    return str(p.relative_to(_bootstrap.REPO)) if p.is_relative_to(_bootstrap.REPO) else str(p)


def balance(fold, tiles, k):
    """Per fold: n tiles, n per domain, urban share, n from each original split."""
    rows = []
    for f in range(k):
        mine = [t for t in tiles if fold[data.tile_id(t)] == f]
        dom, spl = Counter(t.domain for t in mine), Counter(t.split for t in mine)
        rows.append({"fold": f, "n": len(mine), "urban": dom["urban"], "rural": dom["rural"],
                     "urban_share": round(dom["urban"] / len(mine), 4), **{s: spl[s] for s in SPLITS}})
    return rows


def split_straddling_components(comps, split_of):
    """Components whose tiles come from more than one original split (a neighbourhood the split cuts)."""
    out = [dict(sorted(Counter(split_of[i] for i in c).items())) for c in comps
           if len({split_of[i] for i in c}) > 1]
    return {"n": len(out), "tiles": sum(sum(c.values()) for c in out), "components": out}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", default=str(_bootstrap.REPO / "splits" / "roadseg_v1.csv"))
    p.add_argument("--pairs", default=str(_bootstrap.REPO / "splits" / "abutment_v1.json"))
    p.add_argument("--out", default=str(_bootstrap.REPO / "splits" / "cv5_v1.json"))
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    tiles = data.read_split(a.split)
    domain_of = {data.tile_id(t): t.domain for t in tiles}
    split_of = {data.tile_id(t): t.split for t in tiles}
    if len(domain_of) != len(tiles):
        raise SystemExit(f"CV_FOLDS_FAIL tile ids not unique: {len(tiles)} rows, {len(domain_of)} ids")
    pairs = [(q["a"], q["b"]) for q in json.loads(Path(a.pairs).read_text())["pairs"]]
    fold = abutment.cv_folds(domain_of, pairs, a.k, a.seed)
    comps = abutment.components(sorted(domain_of), pairs)
    totals = Counter(domain_of.values())
    count = [Counter(domain_of[i] for i in domain_of if fold[i] == f) for f in range(a.k)]
    rows = balance(fold, tiles, a.k)
    rec = {"generator": "scripts/cv_folds.py", **runlog.git_state(),
           "split_file": _rel(a.split), "split_sha256": data.sha256(a.split),
           "pairs_file": _rel(a.pairs), "pairs_sha256": data.sha256(a.pairs),
           "scheme": f"cv{a.k}_v1", "k": a.k, "seed": a.seed, "objective": abutment.CV_OBJECTIVE,
           "objective_value": round(abutment.cv_cost(count, totals, a.k), 3),
           "n_tiles": len(domain_of), "n_pairs": len(pairs), "n_components": len(comps),
           "largest_component": len(comps[0]),
           "straddling_pairs": len(abutment.straddling(fold, pairs)),
           "split_straddling_components": split_straddling_components(comps, split_of),
           "balance": rows, "folds": dict(sorted(fold.items()))}
    Path(a.out).write_text(json.dumps(rec, indent=1) + "\n")
    cols = ["fold", "n", "urban", "rural", "urban_share", *SPLITS]
    print("\t".join(cols))
    for r in rows:
        print("\t".join(str(r[c]) for c in cols))
    mean_n, share = len(domain_of) / a.k, totals["urban"] / len(domain_of)
    worst_n = max((r["n"] - mean_n for r in rows), key=abs)
    worst_share = max((r["urban_share"] - share for r in rows), key=abs)
    status = "CV_FOLDS_DONE" if rec["straddling_pairs"] == 0 else "CV_FOLDS_FAIL"
    print(status, "out", a.out, "tiles", rec["n_tiles"], "components", rec["n_components"],
          "straddling_pairs", rec["straddling_pairs"], "objective", rec["objective_value"],
          f"worst_n_dev {worst_n:+.1f} of mean {mean_n:.1f}",
          f"worst_urban_share_dev {worst_share:+.4f} of {share:.4f}",
          "split_straddling_components", rec["split_straddling_components"]["n"],
          "tiles", rec["split_straddling_components"]["tiles"])
    if status == "CV_FOLDS_FAIL":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
