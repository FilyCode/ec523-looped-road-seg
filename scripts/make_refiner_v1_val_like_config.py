#!/usr/bin/env python3
"""H1 step B's refiner config: configs/refiner_v1.json, unchanged, except its training first guess comes
from the val_like OOF fold heads (scripts/train_h0_val_like_fold.py, tag prefix val_like_fold) instead of
today's production fold0/fold1 (same mechanism as D038's configs/w3_gridd4_mixh0.json). Written as a
standalone config file -- never an edit to configs/refiner_v1.json, which other jobs' configs come from.

Usage: make_refiner_v1_val_like_config.py [--out configs/refiner_v1_val_like.json]
"""
import argparse
import json
from pathlib import Path

try:
    from scripts import _bootstrap
except ImportError:
    import _bootstrap

FOLD_HEADS_PREFIX = "val_like_fold"  # scripts/train_h0_val_like_fold.py:TAG_PREFIX


def build():
    cfg = json.loads((_bootstrap.REPO / "configs" / "refiner_v1.json").read_text())
    cfg["fold_heads"] = FOLD_HEADS_PREFIX
    cfg["name"] = "refiner_v1_val_like"
    return cfg


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=_bootstrap.REPO / "configs" / "refiner_v1_val_like.json")
    a = p.parse_args(argv)
    cfg = build()
    a.out.write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n")
    print(f"CONFIG_WRITTEN {a.out} fold_heads={cfg['fold_heads']} name={cfg['name']}")


if __name__ == "__main__":
    main()
