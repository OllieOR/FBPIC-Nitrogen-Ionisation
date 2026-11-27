"""Redraw the extended flat pre-K diagnostics."""

from pathlib import Path
import sys

from flat_pre_k.cli import main

if __name__ == "__main__":
    if not any(arg == "--case" or arg.startswith("--case=") for arg in sys.argv[1:]):
        sys.argv.extend(("--case", "extended"))
    raise SystemExit(main(Path(__file__).resolve().parents[2]))
