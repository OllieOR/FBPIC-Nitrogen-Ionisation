"""Build the forward leading-bunch four-way ionisation comparison."""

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

from .figures import MARKER, comparison_plan, render
from .run import FLAT_PROFILE, MID_PROFILE, ORIGINAL_PROFILE, Run

CASES = {
    "flat": ("Flat pre-K", "restricted_100um_flat_pre_k_run", FLAT_PROFILE),
    "midpoint": ("Mid pre-K", "restricted_100um_mid_pre_k_run", MID_PROFILE),
    "original": ("Original restricted", "restricted_100um_run", ORIGINAL_PROFILE),
}
UNRESTRICTED = ("Unrestricted ionisation", "ionization_run", None)


def build(parent, name, runs, stages, phase, span=None):
    output = parent / name
    if output.is_symlink() or (
        output.exists() and not ((output / MARKER).is_file() or (output / "source.json").is_file())
    ):
        raise ValueError(f"Output path exists and was not created by these diagnostics: {output}")
    if output.exists() and any(run.missing for run in runs):
        old = json.loads((output / "source.json").read_text())
        if not old.get("missing_iterations"):
            raise ValueError(f"A complete figure set already exists in {output}.")

    with staged_results(output) as stage:
        render(runs, stages, phase, stage, span)
    print(f"Wrote {len(list(output.glob('*/*.png')))} figures to {output}", flush=True)


def main(project):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=project)
    parser.add_argument("--allow-partial", action="store_true")
    for key, (label, _, _) in CASES.items():
        parser.add_argument(f"--{key}-run", type=Path, help=f"Override the {label} run directory.")
    parser.add_argument("--unrestricted-run", type=Path, help="Override runs/ionization_run.")
    args = parser.parse_args()
    project = args.project.expanduser().resolve()
    parent = project / "results"
    parent.mkdir(exist_ok=True)
    selected = {**CASES, "unrestricted": UNRESTRICTED}

    try:
        descriptor = os.open(parent, os.O_RDONLY)
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            runs = []
            for key, (label, directory, profile) in selected.items():
                path = getattr(args, f"{key}_run") or project / "runs" / directory
                print(f"Reading {label} from {path}", flush=True)
                runs.append(Run(path.expanduser().resolve(), label, profile, args.allow_partial))
            stages, phase, span = comparison_plan(*runs)
            comparison_parent = parent / "02_comparisons/02_restricted_injection"
            comparison_parent.mkdir(parents=True, exist_ok=True)
            build(
                comparison_parent, "restricted_profiles_four_way_forward", runs, stages, phase, span
            )
        finally:
            os.close(descriptor)
    except BlockingIOError:
        parser.error(f"Another analysis is writing to {parent}.")
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")
    return 0
