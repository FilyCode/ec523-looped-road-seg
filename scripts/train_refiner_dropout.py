#!/usr/bin/env python3
"""scripts/train_refiner.py with training-only residual dropout in the shared core (roadseg/core_dropout.py).

Same arguments and outputs as train_refiner.py, which runs unchanged: this script only replaces
`roadseg.unrolled.builder` for the process with one that attaches the dropout hooks to the model it builds.
The config's "core_dropout": {"p": ...} reaches run.json with the rest of the config. The checkpoint has the
plain model's keys, so it is evaluated like any v2 run:
    scripts/run_eval.py --variant v2 --train-run <run>/run.json --checkpoint <run>/refiner_ema.safetensors

--resume is refused when p > 0: resume.pt does not hold the CUDA generator the masks draw from (KL-014), so
a resumed run would not continue the run it claims to continue (KL-149).
"""
import argparse
import json
import sys
from pathlib import Path

import _bootstrap  # noqa: F401
import train_refiner

from roadseg import core_dropout, unrolled


def check_args(argv):
    """argv -> p. SystemExit when --resume is combined with p > 0."""
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--config", required=True)
    p.add_argument("--resume", action="store_true")
    a, _ = p.parse_known_args(argv)
    drop = core_dropout.parse(json.loads(Path(a.config).read_text()))
    if a.resume and drop > 0:
        raise SystemExit(f"refusing --resume with core_dropout p={drop}: resume.pt lacks the CUDA generator "
                         "state the dropout masks draw from (KL-014, KL-149); start a new run instead")
    return drop


def main():
    check_args(sys.argv[1:])
    plain = unrolled.builder
    unrolled.builder = lambda config, channels: core_dropout.wrap(plain(config, channels), config)
    try:
        train_refiner.main()
    finally:
        unrolled.builder = plain


if __name__ == "__main__":
    main()
