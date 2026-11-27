#!/usr/bin/env python3
"""Analyse a single 1 mm injection run or compare matched runs."""

import argparse
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from diagnostics.injection_1mm.analysis import analyse, compare_analysis, three_analysis


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis", choices=("individual", "three-way", "20-vs-5"))
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        parser.print_help()
        return 0
    args = parser.parse_args(sys.argv[1:2])
    options = sys.argv[2:]
    commands = {
        "individual": analyse.main,
        "three-way": three_analysis.main,
        "20-vs-5": compare_analysis.main,
    }
    return commands[args.analysis](options)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, KeyError, ValueError, RuntimeError) as error:
        sys.exit(str(error))
