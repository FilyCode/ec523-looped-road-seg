#!/usr/bin/env python3
"""D049/D050 (research-wave audit, PR #33): the final-schedule recipe (`w4_rgb_enrich_color_e60s33`,
D040) unchanged except `fold_heads` pointed at the `val_like_fold` heads (D042) instead of production
fold0/fold1 -- same mechanism as `make_w4_rgb_enrich_color_val_like_config.py` (D044), now combined with
the actual final schedule D044 itself left untested. One config, reused for both encoder conditions:
`fold_heads` is the same string prefix regardless of which encoder is active (`ae.h0_file` resolves
against whichever module `ROADSEG_ENCODER_MODULE` selects at runtime) -- D049 (DINOv2) and D050
(DINOv3-L) read this same file, differing only in the qsub job's env var and `--baseline` path.

Usage: make_w4_rgb_enrich_color_e60s33_val_like_config.py
       [--out configs/w4_rgb_enrich_color_e60s33_val_like.json]
"""
import argparse
import json
from pathlib import Path

try:
    from scripts import _bootstrap
except ImportError:
    import _bootstrap
from scripts.screen import make_config

ARM = "w4_rgb_enrich_color_e60s33"
FOLD_HEADS_PREFIX = "val_like_fold"  # scripts/train_h0_val_like_fold.py:TAG_PREFIX


def build():
    cfg = make_config(ARM)  # validated: check_signals, V2Options.from_dict, known-key check
    cfg["fold_heads"] = FOLD_HEADS_PREFIX
    cfg["name"] = f"v2s_{ARM}_val_like"
    return cfg


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path,
                   default=_bootstrap.REPO / "configs" / f"{ARM}_val_like.json")
    a = p.parse_args(argv)
    cfg = build()
    a.out.write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n")
    print(f"CONFIG_WRITTEN {a.out} fold_heads={cfg['fold_heads']} name={cfg['name']} "
          f"epochs={cfg['epochs']} stop_epoch={cfg['stop_epoch']}")


if __name__ == "__main__":
    main()
