"""Root conftest: ensure src/ is on sys.path for pytest runs without editable install."""

from __future__ import annotations

import sys
from pathlib import Path

# Needed because Python 3.14 does not always honour .pth files written by
# hatch editable installs when the interpreter is invoked directly via pytest.
_SRC = Path(__file__).parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
