#!/usr/bin/env python3
"""D046: commits the team's final-schedule recipe config (`w4_rgb_enrich_color_e60s33`, D040) as a
standalone file. The arm itself is unchanged -- the encoder swap for this track's DINOv3-L/16 test is
a pure ROADSEG_ENCODER_MODULE env-var redirect (roadseg/encoder_select.py, T8), not a config key, so
there is nothing to override here. Committed only because this exact config previously existed only as
an ephemeral `scripts/screen.py` arm materialization, never saved as a standalone file, and other jobs
(this track's qsub invocations) need a `--config` path to read.

Usage: make_v3l_final_config.py [--out configs/w4_rgb_enrich_color_e60s33.json]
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


def build():
    return make_config(ARM)  # validated: check_signals, V2Options.from_dict, known-key check


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=_bootstrap.REPO / "configs" / f"{ARM}.json")
    a = p.parse_args(argv)
    cfg = build()
    a.out.write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n")
    print(f"CONFIG_WRITTEN {a.out} name={cfg.get('name', ARM)} epochs={cfg['epochs']} "
          f"stop_epoch={cfg['stop_epoch']}")


if __name__ == "__main__":
    main()
