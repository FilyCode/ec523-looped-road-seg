#!/usr/bin/env python3
"""D047: commits the long-progress-loss candidate config (`w5g_prog16`, Philipp's k-curve work,
PR #29) as a standalone file, for this track's DINOv3-L/16 test -- same reasoning as D046's
`make_v3l_final_config.py`: the encoder swap is a pure ROADSEG_ENCODER_MODULE env-var redirect, not a
config key, so the arm itself is unchanged.

Usage: make_v3l_prog16_config.py [--out configs/w5g_prog16.json]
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


def build():
    return make_config(ARM)  # validated: check_signals, V2Options.from_dict, known-key check


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=_bootstrap.REPO / "configs" / f"{ARM}.json")
    a = p.parse_args(argv)
    cfg = build()
    a.out.write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n")
    print(f"CONFIG_WRITTEN {a.out} name={cfg.get('name', ARM)} epochs={cfg['epochs']} "
          f"stop_epoch={cfg['stop_epoch']} progress={cfg['progress']}")


if __name__ == "__main__":
    main()
