#!/usr/bin/env python3
"""Abutting tile pairs among all tiles of the split (roadseg.abutment edge matching, with its null control),
then region folds of Train: whole connected components of the Train abutment graph per fold.
Writes splits/abutment_v1.json (pairs, counts per split pair, null counts) and splits/folds_region_v1.json."""
import argparse
import json
import os
from collections import Counter
from multiprocessing import Pool

import _bootstrap  # noqa: F401
import numpy as np
import torch
from PIL import Image

from roadseg import abutment, data, runlog


def tile_edges(path):
    with Image.open(path) as im:
        return abutment.edges(np.asarray(im.convert("RGB")))


def fold_record(tiles, pairs):
    """The folds_region_v1 record: folds of every Train tile, balance, and the straddle count (must be 0)."""
    train = {data.tile_id(t): t.domain for t in tiles if t.split == "train"}
    tt = [(a, b) for a, b in pairs if a in train and b in train]
    fold = abutment.region_folds(train, tt)
    comps = abutment.components(sorted(train), tt)
    return {"scheme": "region_v1", "folds": fold,
            "n_train": len(train), "n_train_pairs": len(tt), "n_components": len(comps),
            "largest_component": len(comps[0]) if comps else 0,
            "fold_sizes": {k: dict(sorted(Counter(d for i, d in train.items() if fold[i] == k).items()))
                           for k in (0, 1)},
            "straddling_train_pairs": len(abutment.straddling(fold, tt))}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", default=str(_bootstrap.REPO / "splits" / "roadseg_v1.csv"))
    p.add_argument("--pairs-out", default=str(_bootstrap.REPO / "splits" / "abutment_v1.json"))
    p.add_argument("--folds-out", default=str(_bootstrap.REPO / "splits" / "folds_region_v1.json"))
    p.add_argument("--limit", type=int, default=0, help="smoke: first N tiles per split and domain")
    a = p.parse_args()
    tiles = data.read_split(a.split)
    if a.limit:
        rank = Counter()
        keep = []
        for t in tiles:
            rank[(t.split, t.domain)] += 1
            if rank[(t.split, t.domain)] <= a.limit:
                keep.append(t)
        tiles = keep
    nslots = int(os.environ.get("NSLOTS", "1"))
    torch.set_num_threads(nslots)
    with Pool(nslots) as pool:
        edge_list = pool.map(tile_edges, [t.image for t in tiles], chunksize=16)
    ids, splits = [data.tile_id(t) for t in tiles], [t.split for t in tiles]
    domain = [t.domain for t in tiles]
    found, null = abutment.match(edge_list), abutment.match(edge_list, null=True)
    pairs = [{"a": ids[i], "b": ids[j], "dir": d, "mad": round(m, 3)} for i, j, d, m in found]
    rec = {"generator": "scripts/abutment.py", **runlog.git_state(), "split_file": a.split,
           "split_sha256": data.sha256(a.split), "params": {"thr": abutment.THR, "ratio": abutment.RATIO},
           "limit": a.limit, "n_tiles": dict(sorted(Counter(splits).items())),
           "counts": abutment.pair_counts(found, splits),
           "null_counts": {d: sum(x[2] == d for x in null) for d in abutment.DIRECTIONS},
           "cross_domain_pairs": sum(domain[i] != domain[j] for i, j, _, _ in found),
           "pairs": pairs}
    with open(a.pairs_out, "w") as f:
        json.dump(rec, f, indent=1)
    folds = fold_record(tiles, [(q["a"], q["b"]) for q in pairs])
    with open(a.folds_out, "w") as f:
        json.dump({"generator": "scripts/abutment.py", **runlog.git_state(), "pairs_file": a.pairs_out,
                   "pairs_sha256": data.sha256(a.pairs_out), **folds}, f, indent=1)
    status = "ABUTMENT_DONE" if folds["straddling_train_pairs"] == 0 else "ABUTMENT_FAIL"
    print(status, "pairs", len(pairs), "counts", rec["counts"], "null", rec["null_counts"],
          "cross_domain", rec["cross_domain_pairs"], "components", folds["n_components"],
          "largest", folds["largest_component"], "fold_sizes", folds["fold_sizes"],
          "straddling", folds["straddling_train_pairs"])
    if status == "ABUTMENT_FAIL":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
