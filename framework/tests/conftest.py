import sys
from pathlib import Path

# Make `advevolve` importable however pytest is invoked (from framework/ or the repo root).
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import advevolve  # noqa: E402,F401 - limits numerical-library threads before any test module imports numpy
