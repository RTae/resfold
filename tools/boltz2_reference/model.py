#!/usr/bin/env python3
"""Run pinned native Boltz-2 through the shared measurement driver."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.tier2_reference.runner import main

if __name__ == "__main__":
    raise SystemExit(main("boltz2"))
