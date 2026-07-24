#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

THIS_FILE = Path(__file__).resolve()
REPO_ROOT = THIS_FILE.parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from localization_bench.adapters.mini_swe_agent_adapter.cli import main


if __name__ == "__main__":
    raise SystemExit(main())
