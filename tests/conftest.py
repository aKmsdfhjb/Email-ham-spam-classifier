"""Shared pytest configuration.

The project root is added to ``sys.path`` so tests can import ``config``
and the ``src`` package exactly like the CLI entry points do.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
