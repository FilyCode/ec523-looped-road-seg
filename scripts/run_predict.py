#!/usr/bin/env python3
"""Staff runner with OUR baseline adapter. Same arguments as cli/predict.py.

No staff file is edited: we replace baseline.load_official_baseline at runtime, then call
the staff predict.main() unchanged. run.json records sha256 of --baseline (our E+H0 file).
The default loader is the hand-in one, handin_loader: our E+H0 adapter, wrapped by
cli/submission/model.py rgb_baseline so the RECIPE model gets the RGB tile it reads (KL-131).
main(build=...) also replaces predict.build_refiner for that one call (control C's untied model,
roadseg/unrolled.py) and restores it afterwards.
"""
import sys

try:
    from scripts import _bootstrap  # noqa: F401  (imported as a module in tests)
except ImportError:
    import _bootstrap  # noqa: F401

import baseline  # staff module
import predict  # staff module
from submission.model import rgb_baseline  # ours

from roadseg.active_encoder import load_baseline


def patch_baseline(loader):
    baseline.load_official_baseline = loader


def handin_loader(path, device):
    return rgb_baseline(load_baseline(path, device))


def main(argv=None, loader=handin_loader, build=None):
    patch_baseline(loader)
    original = predict.build_refiner
    if build is not None:
        predict.build_refiner = build
    try:
        predict.main(argv)
    finally:
        predict.build_refiner = original


if __name__ == "__main__":
    main(sys.argv[1:])
