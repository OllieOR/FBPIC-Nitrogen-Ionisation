#!/usr/bin/env python3
from pathlib import Path

from flat_pre_k.cli import main

if __name__ == "__main__":
    raise SystemExit(main(Path(__file__).resolve().parents[2]))
