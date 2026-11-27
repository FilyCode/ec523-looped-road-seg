#!/usr/bin/env python3
"""D058 (Philipp's 25 Nov freeze-plan request, item 3): D053's recipe (`w6_lr5e4_hole2`) trained on the
H4 InstanceNorm first-guess head (D056) instead of the production Train-only head -- `fold_heads:
std_fold` points training y0 at `scripts/train_h0_std.py`'s `std_fold0`/`std_fold1` (never the production
`fold0`/`fold1`). Same mechanism as D049-D051's val_like configs (`fold_heads` is an encoder-independent
string resolved against whichever module ROADSEG_ENCODER_MODULE selects); eval's `--baseline` must be
pointed separately at `baseline_h0_std.safetensors` (not part of the config -- a CLI/qsub concern).

Usage: make_v3l_lr5e4_hole2_std_config.py [--out configs/w6_lr5e4_hole2_std.json]
"""
import argparse
import json
from pathlib import Path

try:
    from scripts import _bootstrap
except ImportError:
    import _bootstrap
from scripts.screen import make_config

ARM = "w6_lr5e4_hole2"
FOLD_HEADS_PREFIX = "std_fold"  # scripts/train_h0_std.py:TAG_PREFIX


def build():
    cfg = make_config(ARM)  # validated: check_signals, V2Options.from_dict, known-key check
    cfg["fold_heads"] = FOLD_HEADS_PREFIX
    cfg["name"] = f"v2s_{ARM}_std"
    return cfg


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=_bootstrap.REPO / "configs" / f"{ARM}_std.json")
    a = p.parse_args(argv)
    cfg = build()
    a.out.write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n")
    print(f"CONFIG_WRITTEN {a.out} fold_heads={cfg['fold_heads']} name={cfg['name']} "
          f"epochs={cfg['epochs']} stop_epoch={cfg['stop_epoch']} lr={cfg['lr']} progress={cfg['progress']}")


if __name__ == "__main__":
    main()
