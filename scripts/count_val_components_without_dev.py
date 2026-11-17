#!/usr/bin/env python3
"""H1 step B, "count first" (docs/H0_ENCODER_TASKS.md §2): how many Val (dev+holdout) abutment components
contain no dev tile -- their holdout tiles are the ones safe to add to H0 training alongside Train, without
putting any dev tile or its abutting neighbours into training (KL-118: 76 components, 1349 tiles, mix dev
and holdout and must never be split across the train/score line -- a pure-holdout component is, by
definition, not one of those).

Train tiles never abut dev/holdout tiles in this dataset (splits/abutment_v1.json counts has no
train-dev/train-holdout entry; different geographic regions), so components are computed on the dev+holdout
subgraph alone -- equivalent to full-graph components restricted to that subgraph.

Usage: count_val_components_without_dev.py [--roadseg-csv PATH] [--abutment PATH] [--out OUT.json]
"""
import argparse
import csv
import json
from pathlib import Path

try:
    from scripts import _bootstrap
except ImportError:
    import _bootstrap
from common import write_json  # staff

from roadseg import abutment  # noqa: E402

_ = _bootstrap


def origins(csv_path):
    with open(csv_path, newline="") as f:
        return {f"{row['domain']}/{Path(row['name']).stem}": row["split"] for row in csv.DictReader(f)}


def run(roadseg_csv, abutment_path, out_path=None):
    origin = origins(roadseg_csv)
    rec = json.loads(Path(abutment_path).read_text())
    val_ids = sorted(i for i, s in origin.items() if s in ("dev", "holdout"))
    val_set = set(val_ids)
    pairs = [(p["a"], p["b"]) for p in rec["pairs"] if p["a"] in val_set and p["b"] in val_set]
    comps = abutment.components(val_ids, pairs)

    def has(c, split):
        return any(origin[i] == split for i in c)

    dev_only = [c for c in comps if has(c, "dev") and not has(c, "holdout")]
    holdout_only = [c for c in comps if has(c, "holdout") and not has(c, "dev")]
    mixed = [c for c in comps if has(c, "dev") and has(c, "holdout")]

    result = {
        "n_components": len(comps),
        "n_dev_only_components": len(dev_only), "n_dev_only_tiles": sum(len(c) for c in dev_only),
        "n_mixed_dev_holdout_components": len(mixed),
        "n_mixed_dev_holdout_tiles": sum(len(c) for c in mixed),
        "n_holdout_only_components": len(holdout_only),
        "n_holdout_only_tiles": sum(len(c) for c in holdout_only),
        "holdout_only_tile_ids": [i for c in holdout_only for i in c],
    }
    if out_path:
        write_json(out_path, result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--roadseg-csv", default=str(_bootstrap.REPO / "splits" / "roadseg_v1.csv"))
    p.add_argument("--abutment", default=str(_bootstrap.REPO / "splits" / "abutment_v1.json"))
    p.add_argument("--out", default=None)
    a = p.parse_args()
    result = run(a.roadseg_csv, a.abutment, a.out)
    print("COUNT_VAL_COMPONENTS_DONE", {k: v for k, v in result.items() if k != "holdout_only_tile_ids"})


if __name__ == "__main__":
    main()
