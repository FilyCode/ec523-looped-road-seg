#!/usr/bin/env python3
"""D051 (Philipp's 21 Nov hand-off, request 1): the "likely final model" -- `w5g_prog16` (the final
schedule + long-progress-loss, D047) unchanged except `fold_heads` pointed at the `val_like_fold` heads
(D042) instead of production fold0/fold1. Same mechanism as D049/D050's
`make_w4_rgb_enrich_color_e60s33_val_like_config.py`, now on the prog16 base instead of the plain one --
`make_config("w5g_prog16")` is already `w4_rgb_enrich_color_e60s33` + the progress override (confirmed:
differs from `configs/w6b_vl_prog16_hole2.json` only by that file's additional `interior_w`/`log_gnorm`
keys, which this entry does not want). One config, reused for both encoder conditions: `fold_heads` is
an encoder-independent string, resolved against whichever module `ROADSEG_ENCODER_MODULE` selects.

Usage: make_w5g_prog16_val_like_config.py [--out configs/w5g_prog16_val_like.json]
"""
import argparse
import json
from pathlib import Path

try:
    from scripts import _bootstrap
except ImportError:
    import _bootstrap
from scripts.screen import make_config

ARM = "w5g_prog16"
FOLD_HEADS_PREFIX = "val_like_fold"  # scripts/train_h0_val_like_fold.py:TAG_PREFIX


def build():
    cfg = make_config(ARM)  # validated: check_signals, V2Options.from_dict, known-key check
    cfg["fold_heads"] = FOLD_HEADS_PREFIX
    cfg["name"] = f"v2s_{ARM}_val_like"
    return cfg


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=_bootstrap.REPO / "configs" / f"{ARM}_val_like.json")
    a = p.parse_args(argv)
    cfg = build()
    a.out.write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n")
    print(f"CONFIG_WRITTEN {a.out} fold_heads={cfg['fold_heads']} name={cfg['name']} "
          f"epochs={cfg['epochs']} stop_epoch={cfg['stop_epoch']} progress={cfg['progress']}")


if __name__ == "__main__":
    main()
