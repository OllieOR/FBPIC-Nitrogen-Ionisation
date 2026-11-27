#!/usr/bin/env python3
"""Matched, read-only full diagnostics: original restricted vs second nitrogen injection."""

import argparse
from pathlib import Path
import sys

if not __package__ or not __package__.startswith("diagnostics."):
    project_path = str(Path(__file__).resolve().parents[3])
    if project_path not in sys.path:
        sys.path.insert(0, project_path)

from diagnostics.result_layout import staged_results

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from .reader import DOUBLE_PROFILE, RESTRICTED_PROFILE, RecordedRun, STAGES
from .present import render


def protect_output(output, paths):
    for original in paths:
        if output == original or original in output.parents or output in original.parents:
            raise ValueError(f"Output cannot overlap a run directory: {output} / {original}")


def check_compatibility(runs):
    baseline = runs[0].config
    keys = (
        "Nz",
        "Nr",
        "Nm",
        "dt",
        "a0",
        "w0",
        "tau",
        "z0",
        "z_foc",
        "lambda0",
        "theta_pol",
        "p_zmin",
    )
    import numpy as np

    for r in runs[1:]:
        bad = [
            key
            for key in keys
            if key not in r.config
            or not np.isclose(baseline[key], r.config[key], rtol=1e-10, atol=1e-20)
        ]
        if bad:
            raise ValueError(f"Incompatible comparison inputs for {r.label}: {bad}")
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--double-run", type=Path, default=PROJECT / "runs/second_injection_175_205um_run"
    )
    ap.add_argument("--restricted-run", type=Path, default=PROJECT / "runs/restricted_100um_run")
    ap.add_argument("--baseline-run", type=Path, default=PROJECT / "runs/ionization_run")
    ap.add_argument(
        "--no-baseline",
        action="store_true",
        help="Compare only double and original restricted runs",
    )
    ap.add_argument(
        "--scan-step",
        type=int,
        default=50,
        help="50 is complete saved cadence; use 200 for quicker exploratory scan",
    )
    ap.add_argument(
        "--output-root",
        type=Path,
        default=PROJECT / "results/02_comparisons/03_double_injection/second_injection_vs_controls",
    )
    ap.add_argument(
        "--allow-partial",
        action="store_true",
        help="Permit incomplete saved output ONLY after the simulation is stopped (never read active HDF5)",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate files and expected output without writing files",
    )
    ap.add_argument(
        "--self-test",
        action="store_true",
        help="Run synthetic input/selection tests without simulation files",
    )
    args = ap.parse_args()
    if args.self_test:
        from .selftest import test_all

        test_all()
        print("Synthetic-data self-test passed.", flush=True)
        return 0
    paths = [args.double_run.resolve(), args.restricted_run.resolve()]
    if not args.no_baseline:
        paths.append(args.baseline_run.resolve())
    output_root = args.output_root.expanduser().resolve()
    protect_output(output_root, paths)
    labels = ["Double injection", "Original restricted"] + (
        [] if args.no_baseline else ["Ionisation baseline"]
    )
    profiles = [DOUBLE_PROFILE, RESTRICTED_PROFILE] + ([] if args.no_baseline else [None])
    runs = [
        RecordedRun(path, label, profile, args.scan_step, require_complete=not args.allow_partial)
        for path, label, profile in zip(paths, labels, profiles, strict=True)
    ]
    check_compatibility(runs)
    common = set.intersection(*(set(r.index) for r in runs))
    important = sorted(set(STAGES) & common)
    if not important:
        raise ValueError("No common plotted wake snapshots; cannot make matched comparison.")
    for r in runs:
        print(
            f"{r.label}: {len(r.index)} saved snapshots, {len(r.chosen)} selected, "
            f"latest {r.latest}, complete={r.complete}.",
            flush=True,
        )
        if r.missing:
            print(f"  WARNING missing {len(r.missing)} regular snapshots.", flush=True)
    print("Matched wake stages:", important, flush=True)
    print("Run directories:", *paths, sep="\n  ", flush=True)
    print("Output parent:", output_root, flush=True)
    if args.dry_run:
        print("Inputs verified.", flush=True)
        return 0
    for run in runs:
        run.scan()
    with staged_results(output_root) as stage:
        render(runs, stage)
    print(output_root, flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError, KeyError, RuntimeError) as error:
        sys.exit(f"Analysis failed safely without modifying any run files: {error}")
