#!/usr/bin/env python3
"""Write splits/roadseg_v1.csv and the staff manifests. --verify re-hashes an existing split."""
import argparse

import _bootstrap  # noqa: F401
from common import write_json  # staff helper

from roadseg import data, paths

SPLIT = _bootstrap.REPO / "splits" / "roadseg_v1.csv"
MANIFESTS = _bootstrap.REPO / "splits" / "manifests"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if args.verify:
        data.verify_split(data.read_split(SPLIT))
        print("SPLIT_OK")
        return
    probe = data.probe_val_names(paths.DATA_ROOT)
    assert len(probe) == 300
    tiles = data.assign_split(data.scan(paths.DATA_ROOT), paths.SPLIT_SEED, forced_dev=frozenset(probe))
    SPLIT.parent.mkdir(parents=True, exist_ok=True)
    data.write_split(tiles, SPLIT)
    for split in ("train", "dev", "holdout"):
        write_json(MANIFESTS / f"{split}.json", data.staff_manifest(tiles, split))
    counts = {s: sum(t.split == s for t in tiles) for s in ("train", "dev", "holdout")}
    print("SPLIT_WRITTEN", counts)


if __name__ == "__main__":
    main()
