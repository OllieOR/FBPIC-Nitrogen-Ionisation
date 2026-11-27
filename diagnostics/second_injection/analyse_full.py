#!/usr/bin/env python3
"""Standalone launcher for complete double-injection matched diagnostics."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from full_analysis.analyse import main

if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError, KeyError, RuntimeError) as error:
        sys.exit(f"Analysis failed safely without modifying run files: {error}")
