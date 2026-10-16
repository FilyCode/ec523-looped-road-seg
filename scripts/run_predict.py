#!/usr/bin/env python3
"""Staff runner with OUR baseline adapter. Same arguments as cli/predict.py.

No staff file is edited: we replace baseline.load_official_baseline at runtime, then call
the staff predict.main() unchanged. run.json records sha256 of --baseline (our E+H0 file).
"""
import sys

try:
    from scripts import _bootstrap  # noqa: F401  (imported as a module in tests)
except ImportError:
    import _bootstrap  # noqa: F401

import baseline  # staff module
import predict  # staff module

from roadseg.active_encoder import load_baseline


def patch_baseline(loader):
    baseline.load_official_baseline = loader


def main(argv=None, loader=load_baseline):
    patch_baseline(loader)
    predict.main(argv)


if __name__ == "__main__":
    main(sys.argv[1:])
