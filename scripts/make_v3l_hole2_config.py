#!/usr/bin/env python3
"""D054 (Philipp's 24 Nov owner decision): `w6_hole2` -- the interior-hole loss alone (no LR change), on
the DINOv3-L base. Decomposes D053's combined `w6_lr5e4_hole2` result (54.170, +0.231 vs D047 on 3/3
seeds) into its two levers: this entry isolates the hole loss; D053 already has hole+lr5e4 together.
The final CV recipe is chosen from three DINOv3-L cells, all against D047 (53.939): prog16 alone (D047
itself), +hole (this entry), +hole+lr5e4 (D053). Train-only H0 (no `fold_heads` override), same as
D046/D047/D053's plain v3l runs.

Usage: make_v3l_hole2_config.py [--out configs/w6_hole2.json]
"""
import argparse
import json
from pathlib import Path

try:
    from scripts import _bootstrap
except ImportError:
    import _bootstrap
from scripts.screen import make_config

ARM = "w6_hole2"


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
