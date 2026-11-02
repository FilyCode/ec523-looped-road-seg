#!/usr/bin/env python3
"""N1: size of the neighbour leak of the current (id64) fold heads.

Each Train tile gets its K0 first guess from the head NOT trained on its id64 fold (train.oof_y0). Tiles are
grouped by their abutting Train tiles (splits/abutment_v1.json, scripts/abutment.py): "cross" = at least one
abutting tile sits in the other fold, so the head that scores the tile was trained on its neighbour;
"same_only" = abutting tiles, all in the tile's own fold; "none" = no abutting Train tile; "not_cross" =
same_only + none. Staff A (metrics.summarize "quality", pixel counts pooled over the group) per group and
domain.
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
import torch
from metrics import Counts, image_counts, summarize  # staff, unchanged
from PIL import Image
from train_refiner import load_fold_heads

from roadseg import active_encoder as ae
from roadseg import cache, data, paths, runlog, train

GROUPS = ("cross", "same_only", "none")


def groups(fold, pairs):
    """{tile id: group} for the tiles in `fold` ({id: 0/1}); pairs [(id, id)] leaving `fold` are ignored."""
    nbrs = defaultdict(set)
    for a, b in pairs:
        if a in fold and b in fold:
            nbrs[a].add(b)
            nbrs[b].add(a)
    return {i: "none" if not nbrs[i] else "cross" if any(fold[j] != fold[i] for j in nbrs[i]) else "same_only"
            for i in fold}


def summary(counts, n):
    """{"n": tiles, **staff metrics}; a group without tiles has only "n": 0 (no score, not a zero score)."""
    return {"n": n, **summarize(counts)} if n else {"n": 0}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pairs", default=str(_bootstrap.REPO / "splits" / "abutment_v1.json"))
    p.add_argument("--out", required=True)
    a = p.parse_args()
    tiles = [t for t in data.read_split(_bootstrap.REPO / "splits" / "roadseg_v1.csv") if t.split == "train"]
    fold = {data.tile_id(t): data.fold_of(t) for t in tiles}
    pairs = [(q["a"], q["b"]) for q in json.loads(Path(a.pairs).read_text())["pairs"]]
    group = groups(fold, pairs)
    heads = load_fold_heads({})  # the current id64 head set; raises if a file records another scheme
    key = ae.cache_key()
    counts, n = defaultdict(Counts), Counter()
    for t in tiles:
        f = cache.read(cache.path_for(paths.TEAM / "features", key, t), key, t.image_sha256)
        with Image.open(t.mask) as im:
            labels = np.asarray(im).astype(np.uint8)
        y0 = train.oof_y0(heads, f[None].float().cuda(), torch.tensor([fold[data.tile_id(t)]]), labels.shape)
        c = image_counts(torch.sigmoid(y0)[0, 0].cpu().numpy().astype(np.float32), labels)
        g = group[data.tile_id(t)]
        for gg in (g, "not_cross") if g != "cross" else (g,):
            for d in (t.domain, "overall"):
                counts[(gg, d)] = counts[(gg, d)] + c
                n[(gg, d)] += 1
    res = {gg: {d: summary(counts[(gg, d)], n[(gg, d)]) for d in ("rural", "urban", "overall")}
           for gg in (*GROUPS, "not_cross")}
    out = {"script": "scripts/n1_leak.py", **runlog.git_state(), "fold_scheme": "id64",
           "pairs_file": a.pairs, "pairs_sha256": data.sha256(a.pairs),
           "head_files": [str(ae.h0_file(f"{data.FOLD_HEADS['id64']}{k}")) for k in (0, 1)],
           "metric": "staff A = metrics.summarize quality, counts pooled over the group; K0 = oof_y0",
           "groups": res}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print("N1_DONE", a.out, {gg: {d: (v["n"], round(v.get("quality", float("nan")), 4)) for d, v in r.items()}
                             for gg, r in res.items()})


if __name__ == "__main__":
    main()
