#!/usr/bin/env python3
"""Control B: staff runner with OUR baseline adapter AND submission_rrquiroz instead of
cli/submission/. Same arguments as cli/predict.py.

No staff file is edited and cli/submission/ (frozen, D004) is never touched on disk: before
`import predict` runs, this registers submission_rrquiroz under the name "submission" in
sys.modules, so predict.py's own `from submission.model import build_refiner` (executed at
import time) resolves to submission_rrquiroz's code via Python's normal import cache instead of
reading cli/submission/ from the filesystem. This is process-local and leaves no filesystem state
to restore (no directory rename, no risk if the job dies mid-run).

Caveat (KL-073): predict.py's own source_hash() reads the literal cli/submission/ directory, not
sys.modules -- so run.json's submission_source_sha256 for a Control B prediction is the hash of
the MAIN run's code, not submission_rrquiroz's. scripts/run_eval_capb.py records the real
submission_rrquiroz hash separately in report.json.
"""
import sys
from pathlib import Path

try:
    from scripts import _bootstrap  # noqa: F401  (imported as a module in tests)
except ImportError:
    import _bootstrap  # noqa: F401

import submission_rrquiroz
import submission_rrquiroz.model
import submission_rrquiroz.refiner

sys.modules["submission"] = submission_rrquiroz
sys.modules["submission.model"] = submission_rrquiroz.model
sys.modules["submission.refiner"] = submission_rrquiroz.refiner

# These two staff imports must come after the sys.modules redirect above: predict.py's own
# `from submission.model import build_refiner` resolves at import time, using whatever is
# registered under "submission" right now.
import baseline  # noqa: E402  (staff module)
import predict  # noqa: E402  (staff module)

from roadseg.active_encoder import load_baseline  # noqa: E402

CAPB_ROOT = Path(__file__).resolve().parents[1] / "cli" / "submission_rrquiroz"


def source_hash():
    """submission_rrquiroz's real source hash (predict.py's own source_hash() would read the
    unmodified cli/submission/ instead; see the module docstring, KL-073)."""
    import hashlib
    h = hashlib.sha256()
    for path in sorted(CAPB_ROOT.rglob("*.py")):
        h.update(str(path.relative_to(CAPB_ROOT.parent)).encode())
        h.update(path.read_bytes())
    return h.hexdigest()


def patch_baseline(loader):
    baseline.load_official_baseline = loader


def main(argv=None, loader=load_baseline):
    patch_baseline(loader)
    predict.main(argv)


if __name__ == "__main__":
    main(sys.argv[1:])
