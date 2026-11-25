#!/usr/bin/env python3
"""D053 (Philipp's 21 Nov hand-off, request 2): `w6_lr5e4_hole2` (`scripts/screen.py`, PR #35) -- the
two best DINOv2 w6 add-ons combined (LR 5e-4 alone: +0.15; interior-hole loss alone: +0.46), meant for
the DINOv3-L base. Train-only H0 (no `fold_heads` override), same as D046/D047's plain v3l runs -- not
the val_like cell. Same reasoning as D046/D047's own config makers: the encoder swap is a pure
ROADSEG_ENCODER_MODULE env-var redirect, not a config key, so the arm itself is unchanged.

Usage: make_v3l_lr5e4_hole2_config.py [--out configs/w6_lr5e4_hole2.json]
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


def build():
    return make_config(ARM)  # validated: check_signals, V2Options.from_dict, known-key check


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=_bootstrap.REPO / "configs" / f"{ARM}.json")
    a = p.parse_args(argv)
    cfg = build()
    a.out.write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n")
    print(f"CONFIG_WRITTEN {a.out} name={cfg.get('name', ARM)} epochs={cfg['epochs']} "
          f"stop_epoch={cfg['stop_epoch']} lr={cfg['lr']} interior_w={cfg.get('interior_w')} "
          f"progress={cfg['progress']}")


if __name__ == "__main__":
    main()
