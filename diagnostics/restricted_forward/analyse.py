#!/usr/bin/env python3
from pathlib import Path

if __name__ == "__main__":
    import sys

    if "--beam-loading-only" in sys.argv:
        from beam_loading import main as beam_loading_main

        sys.argv.remove("--beam-loading-only")
        raise SystemExit(beam_loading_main())
    else:
        from flat_pre_k.cli import main

        raise SystemExit(main(Path(__file__).resolve().parents[2]))
