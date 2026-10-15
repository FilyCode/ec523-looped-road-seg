"""Import first in every script: puts the repo root and the staff cli/ on sys.path."""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
for p in (REPO, REPO / "cli"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
