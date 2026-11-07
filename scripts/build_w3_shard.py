#!/usr/bin/env python3
"""Build the W3 encoder A/B shard (spec `specs/2026-10-31-data-h0-encoder-design.md` W3): about 600 Train
and 300 dev tiles, drawn whole-region (union-find components of `splits/abutment_v1.json`) so the dev part
has no Train neighbour. Whole components only, never split: a component straddling the shard boundary would
reproduce the KL-004/KL-005 leak this shard is meant to avoid. Writes `splits/shard_w3_v1.json`."""
import argparse
import json
import random
from collections import Counter

try:
    from scripts import _bootstrap
except ImportError:
    import _bootstrap

from roadseg import abutment, data, runlog


def pick_components(domain_of, comps, target, seed):
    """Greedily add whole components (seeded order, no component split) until the picked tiles reach
    `target`, each step choosing the remaining component that leaves urban/rural closest to balanced."""
    pool = [list(c) for c in comps]
    random.Random(seed).shuffle(pool)
    picked, count = [], Counter()
    while pool and sum(count.values()) < target:
        def imbalance(c):
            add = Counter(domain_of[i] for i in c)
            trial = count + add
            doms = set(trial) | {"urban", "rural"}
            return max(trial.get(d, 0) for d in doms) - min(trial.get(d, 0) for d in doms)
        pool.sort(key=imbalance)  # stable: ties keep the seeded shuffle order
        comp = pool.pop(0)
        picked.append(comp)
        count.update(Counter(domain_of[i] for i in comp))
    return picked, dict(count)


def cross_pairs(pairs, a_ids, b_ids):
    """Pairs with one id in `a_ids` and the other in `b_ids` (order-agnostic)."""
    return [(p["a"], p["b"]) for p in pairs
            if (p["a"] in a_ids) != (p["b"] in a_ids) and (p["a"] in b_ids or p["b"] in b_ids)]


def build(tiles, pairs, target_train, target_dev, seed):
    train = {data.tile_id(t): t.domain for t in tiles if t.split == "train"}
    dev = {data.tile_id(t): t.domain for t in tiles if t.split == "dev"}
    train_pairs = [(p["a"], p["b"]) for p in pairs if p["a"] in train and p["b"] in train]
    dev_pairs = [(p["a"], p["b"]) for p in pairs if p["a"] in dev and p["b"] in dev]
    train_comps = abutment.components(sorted(train), train_pairs)
    dev_comps = abutment.components(sorted(dev), dev_pairs)
    picked_train, train_counts = pick_components(train, train_comps, target_train, seed)
    picked_dev, dev_counts = pick_components(dev, dev_comps, target_dev, seed + 1)
    shard_train = {i for comp in picked_train for i in comp}
    shard_dev = {i for comp in picked_dev for i in comp}
    # Defensive: drop any shard-dev tile that abuts a shard-train tile, even though no train-dev pairs
    # are known to exist today (abutment_v1.json's pair categories list none) -- the shard must not rely
    # on that staying true. Train tiles are never dropped: dev is the side required to have no Train
    # neighbour.
    straddlers = cross_pairs(pairs, shard_train, shard_dev)
    dropped = sorted({b if a in shard_train else a for a, b in straddlers})
    shard_dev -= set(dropped)
    return {
        "shard_train": sorted(shard_train), "shard_dev": sorted(shard_dev),
        "train_domain_counts": dict(sorted(train_counts.items())),
        "dev_domain_counts": dict(sorted(Counter(dev[i] for i in shard_dev).items())),
        "n_train_components": len(picked_train), "n_dev_components": len(picked_dev),
        "dev_tiles_dropped_for_train_adjacency": dropped,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", default=str(_bootstrap.REPO / "splits" / "roadseg_v1.csv"))
    p.add_argument("--pairs", default=str(_bootstrap.REPO / "splits" / "abutment_v1.json"))
    p.add_argument("--out", default=str(_bootstrap.REPO / "splits" / "shard_w3_v1.json"))
    p.add_argument("--target-train", type=int, default=600)
    p.add_argument("--target-dev", type=int, default=300)
    p.add_argument("--seed", type=int, default=523_007)
    a = p.parse_args()
    tiles = data.read_split(a.split)
    pairs_rec = json.loads(open(a.pairs).read())
    rec = build(tiles, pairs_rec["pairs"], a.target_train, a.target_dev, a.seed)
    out = {"generator": "scripts/build_w3_shard.py", **runlog.git_state(),
           "split_file": a.split, "split_sha256": data.sha256(a.split),
           "pairs_file": a.pairs, "pairs_sha256": data.sha256(a.pairs),
           "params": {"target_train": a.target_train, "target_dev": a.target_dev, "seed": a.seed},
           "n_train": len(rec["shard_train"]), "n_dev": len(rec["shard_dev"]),
           "train_domain_counts": rec["train_domain_counts"], "dev_domain_counts": rec["dev_domain_counts"],
           "n_train_components": rec["n_train_components"], "n_dev_components": rec["n_dev_components"],
           "dev_tiles_dropped_for_train_adjacency": rec["dev_tiles_dropped_for_train_adjacency"],
           "tiles": {i: "train" for i in rec["shard_train"]} | {i: "dev" for i in rec["shard_dev"]}}
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"SHARD_DONE n_train={out['n_train']} n_dev={out['n_dev']} "
          f"train_domains={out['train_domain_counts']} dev_domains={out['dev_domain_counts']} "
          f"dropped_for_adjacency={len(out['dev_tiles_dropped_for_train_adjacency'])}")


if __name__ == "__main__":
    main()
