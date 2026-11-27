"""Generate and publish the numbered figure sets."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import sys

if not __package__ or not __package__.startswith("diagnostics."):
    project_path = str(Path(__file__).resolve().parents[3])
    if project_path not in sys.path:
        sys.path.insert(0, project_path)

from diagnostics.result_layout import staged_results

from .figures import MARKER, comparison_plan, render, standalone_plan
from .run import FLAT_PROFILE, ORIGINAL_PROFILE, Run

CASES = {
    "short": (
        "restricted_100um_flat_pre_k_run",
        "Flat pre-K",
        "flat_pre_k_short",
        FLAT_PROFILE,
    ),
    "extended": (
        "restricted_100um_flat_pre_k_1mm_run",
        "Flat pre-K 1 mm",
        "flat_pre_k_1mm",
        FLAT_PROFILE,
    ),
    "midpoint": (
        "restricted_100um_mid_pre_k_run",
        "Mid pre-K",
        "mid_pre_k_short",
        "N100_T10_He_moderate_pre_K_upramp",
    ),
}
ORIGINAL = "restricted_100um_run"
COMPARE_OUTPUT = "flat_pre_k_vs_original_restricted"


def main(project):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project", type=Path, default=project, help="Nitrogen-ionization project root."
    )
    parser.add_argument(
        "--case",
        choices=("both", *CASES, "comparison"),
        default="both",
        help="'both' analyses the short and extended flat pre-K runs.",
    )
    parser.add_argument("--short-run", type=Path, help="Override the standard short-run path.")
    parser.add_argument("--extended-run", type=Path, help="Override the standard 1 mm run path.")
    parser.add_argument(
        "--midpoint-run", type=Path, help="Override the standard midpoint run path."
    )
    parser.add_argument(
        "--original-run", type=Path, help="Override the original restricted run path."
    )
    parser.add_argument(
        "--compare-restricted",
        action="store_true",
        help="Also compare the short flat pre-K run with the original restricted run.",
    )
    parser.add_argument(
        "--allow-partial", action="store_true", help="Analyse saved frames of an unfinished run."
    )
    args = parser.parse_args()
    project = args.project.expanduser().resolve()
    parent = project / "results"
    parent.mkdir(parents=True, exist_ok=True)
    selected = ["short", "extended"] if args.case == "both" else [args.case]
    if args.compare_restricted and "comparison" not in selected:
        selected.append("comparison")

    def read(case):
        run_name, label, _, profile = CASES[case]
        path = getattr(args, f"{case}_run") or project / "runs" / run_name
        print(f"Reading {label} from {path}", flush=True)
        return Run(
            path.expanduser().resolve(),
            label,
            profile,
            args.allow_partial,
            track_peak=case == "extended",
            track_capture=case == "short" and "comparison" in selected,
        )

    failed, short = False, None
    lock = os.open(parent, os.O_RDONLY)
    try:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f"Another analysis is writing to {parent}.")
        for case in selected:
            paired = case == "comparison"
            if paired:
                label, output_name = "Flat pre-K vs original restricted", COMPARE_OUTPUT
            else:
                _, label, output_name, _ = CASES[case]
            category = "02_comparisons" if paired else "01_individual"
            group = parent / category / "02_restricted_injection"
            group.mkdir(parents=True, exist_ok=True)
            output = group / output_name
            try:
                if output.is_symlink() or (
                    output.exists()
                    and not ((output / MARKER).is_file() or (output / "source.json").is_file())
                ):
                    raise ValueError(
                        f"Move the existing unrecognised output directory before rebuilding: {output}"
                    )
                if paired:
                    short = short or read("short")
                    path = args.original_run or project / "runs" / ORIGINAL
                    print(f"Reading original restricted from {path}", flush=True)
                    original = Run(
                        path.expanduser().resolve(),
                        "Original restricted",
                        ORIGINAL_PROFILE,
                        args.allow_partial,
                        track_capture=True,
                    )
                    runs = (short, original)
                    stages, phase, span = comparison_plan(*runs)
                else:
                    run = read(case)
                    if case == "short":
                        short = run
                    runs, span = (run,), None
                    stages, phase = standalone_plan(run)
                complete = all(not run.missing for run in runs)
                if not complete and output.exists():
                    previous = json.loads((output / "source.json").read_text())
                    if not previous["missing_iterations"]:
                        raise ValueError(f"A complete figure set already exists in {output}.")
                with staged_results(output) as stage:
                    render(runs, stages, phase, stage, span, track_peak=case == "extended")
                print(
                    f"  Wrote {len(list(output.glob('*/*.png')))} figures to {output}", flush=True
                )
            except (OSError, ValueError, KeyError) as error:
                failed = True
                print(f"{label}: {error}", file=sys.stderr, flush=True)
    finally:
        os.close(lock)
    return int(failed)
