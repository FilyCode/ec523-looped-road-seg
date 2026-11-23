#!/usr/bin/env python3
"""D044: the team's best recipe (w4_rgb_enrich_color), unchanged, except its training first guess comes
from the val_like OOF fold heads (scripts/train_h0_val_like_fold.py, tag prefix val_like_fold, D042)
instead of today's production fold0/fold1. Tests whether D042's H0-level gain stacks with the team's
architecture/enrichment gain. Written as a standalone config file -- never an edit to
configs/refiner_v1.json or scripts/screen.py's arm registry.

Usage: make_w4_rgb_enrich_color_val_like_config.py [--out configs/w4_rgb_enrich_color_val_like.json]
"""
import argparse
import json
from pathlib import Path

try:
    from scripts import _bootstrap
except ImportError:
    import _bootstrap
from scripts.screen import make_config

ARM = "w4_rgb_enrich_color"
FOLD_HEADS_PREFIX = "val_like_fold"  # scripts/train_h0_val_like_fold.py:TAG_PREFIX


def build():
    cfg = make_config(ARM)  # validated: check_signals, V2Options.from_dict, known-key check
    cfg["fold_heads"] = FOLD_HEADS_PREFIX
    cfg["name"] = f"v2s_{ARM}_val_like"
    return cfg


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--out", type=Path, default=_bootstrap.REPO / "configs" / "w4_rgb_enrich_color_val_like.json"
    )
    a = p.parse_args(argv)
    cfg = build()
    a.out.write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n")
    print(f"CONFIG_WRITTEN {a.out} fold_heads={cfg['fold_heads']} name={cfg['name']}")


if __name__ == "__main__":
    main()
