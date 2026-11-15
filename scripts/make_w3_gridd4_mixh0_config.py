#!/usr/bin/env python3
"""W2 follow-up (D038): the w3_gridd4 recipe, unchanged, except its training first guess comes from the
clDice-mix fold heads (scripts/train_h0_mixfold.py) instead of today's bce fold0/fold1. Written as a
standalone config file -- never an edit to configs/refiner_v1.json or scripts/screen.py's arm registry,
both of which other jobs' configs are built from.

Usage: make_w3_gridd4_mixh0_config.py [--out configs/w3_gridd4_mixh0.json]
"""
import argparse
import json
from pathlib import Path

try:
    from scripts import _bootstrap
except ImportError:
    import _bootstrap
from scripts.screen import make_config

ARM = "w3_gridd4"
FOLD_HEADS_PREFIX = "mix_fold"  # scripts/train_h0_mixfold.py:TAG_PREFIX


def build():
    cfg = make_config(ARM)  # validated: check_signals, V2Options.from_dict, known-key check
    cfg["fold_heads"] = FOLD_HEADS_PREFIX
    cfg["name"] = f"v2s_{ARM}_mixh0"
    return cfg


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=_bootstrap.REPO / "configs" / "w3_gridd4_mixh0.json")
    a = p.parse_args(argv)
    cfg = build()
    a.out.write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n")
    print(f"CONFIG_WRITTEN {a.out} fold_heads={cfg['fold_heads']} name={cfg['name']}")


if __name__ == "__main__":
    main()
