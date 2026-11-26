#!/usr/bin/env python3
"""D059 (Philipp's 25 Nov hand-off, "still open from this morning"): `w6_lr5e4` -- LR 5e-4 alone, no
hole loss, on the DINOv3-L base. Report-only; does not block the CV. Decomposes D053's combined
`w6_lr5e4_hole2` result (54.170, +0.231 vs D047 on 3/3 seeds) from the other side -- D054 already showed
the hole loss alone is a wash (53.842); this entry checks whether LR 5e-4 alone already captures most of
D053's gain, or whether hole+LR have a genuine positive interaction only when combined. Train-only H0
(no `fold_heads` override), same as D046/D047/D053/D054's plain v3l runs.

Usage: make_v3l_lr5e4_config.py [--out configs/w6_lr5e4.json]
"""
import argparse
import json
from pathlib import Path

try:
    from scripts import _bootstrap
except ImportError:
    import _bootstrap
from scripts.screen import make_config

ARM = "w6_lr5e4"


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
