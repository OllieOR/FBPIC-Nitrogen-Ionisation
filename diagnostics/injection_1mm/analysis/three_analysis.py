#!/usr/bin/env python3
"""Compare all three 1 mm nitrogen-injection cases using particle-defined leading cuts."""

from pathlib import Path
from diagnostics.result_layout import source_path, staged_results
from datetime import datetime, timezone
import argparse, json, sys
import pandas as pd
from .joined import ExtendedRun
from .three_runs import ControlRun, FlatRun, crosscheck
from .three_figures import (
    curves,
    laser,
    wake,
    spectra_phase,
    selection_audit,
    fband,
    field_charge,
    injection,
    frozen_separatrices,
    fixed_id,
    overlap,
)

PACKAGE = Path(__file__).resolve().parents[1]
PROJECT = PACKAGE.parents[1]


def safely_separated(dest, sources):
    out = dest.resolve()
    for source in sources:
        q = source.resolve()
        if out == q or q in out.parents or out in q.parents:
            raise ValueError(f"Results must be outside simulation input directories: {out} / {q}")


def input_runs(args):
    p = args.project.expanduser().resolve()
    paths = {
        "double_original": p / "runs/second_injection_175_205um_run",
        "double_extension": p / "runs/second_injection_175_205um_1mm_extension",
        "restricted_original": p / "runs/restricted_100um_run",
        "restricted_extension": p / "runs/restricted_100um_1mm_matched_control",
        "flat": p / "runs/restricted_100um_flat_pre_k_1mm_run",
    }
    for name in paths:
        custom = getattr(args, name)
        if custom is not None:
            paths[name] = custom.expanduser().resolve()
    dest = (
        (args.output_root or p / "results/02_comparisons/03_double_injection/injection_1mm_three_way")
        .expanduser()
        .resolve()
    )
    safely_separated(dest, list(paths.values()))
    double = ExtendedRun(paths["double_original"], paths["double_extension"], args.scan_step)
    control = ControlRun(
        paths["restricted_original"], paths["restricted_extension"], args.scan_step
    )
    flat = FlatRun(paths["flat"], args.scan_step)
    runs = (double, control, flat)
    crosscheck(runs)
    if set(double.index) != set(control.index) or set(double.index) != set(flat.index):
        raise ValueError("Three saved field iteration sets are not identical")
    return runs, paths, dest


def run(args):
    runs, paths, dest = input_runs(args)
    print("\nDouble injection, restricted control and flat pre-K at 1 mm", flush=True)
    for r in runs:
        print(" ", r.label, ":", r.path, flush=True)
        print(
            "   fields:",
            len(r.index),
            "history:",
            len(r.history_index),
            "end:",
            r.latest,
            flush=True,
        )
    print(" Results:", dest, flush=True)
    print(" 1 mm / 1.2 mm / Nm=2 / p=2×2×8 verified for all cases.", flush=True)
    if args.dry_run:
        print(
            "DRY RUN PASSED: checked all saved manifests and diagnostic cadences; no outputs written.",
            flush=True,
        )
        return 0
    with staged_results(dest) as output:
        if args.mode == "overlap":
            overlap(runs, output / "09_validation")
        else:
            # Selection-check is deliberately short but retains all decisive stages.
            if args.mode == "selection-check":
                use = set((0, 2000, 6000, 10750, 14000, 18000, 19950))
                for r in runs:
                    r.chosen = [i for i in r.chosen if i in use]
            for r in runs:
                print("Scanning", r.label, flush=True)
                r.scan(collect_context=args.mode in ("full", "context"))
            if args.mode in ("full", "selection-check"):
                selection_audit(runs, output / "00_selection_check")
            if args.mode in ("full", "context"):
                wake(runs, output / "01_wake")
                laser(runs, output / "02_laser")
                injection(
                    runs,
                    output / "04_injection",
                    with_history=not args.skip_history,
                    with_cohort=not args.skip_cohort,
                )
                if not args.skip_separatrix:
                    frozen_separatrices(runs, output / "05_separatrix")
            if args.mode == "full":
                curves(runs, output / "03_electrons" / "01_leading_evolution")
                spectra_phase(runs, output / "03_electrons" / "02_spectra_and_phase")
                fband(runs, output / "06_energy_bands")
                field_charge(runs, output / "07_field_and_charge")
                if not args.skip_tracking:
                    fixed_id(runs, output / "08_particle_tracking", sample_step=args.tracking_step)
            if args.mode in ("full", "context"):
                overlap(runs, output / "09_validation")
            if args.mode == "full":
                data_folder = output / "03_electrons/data"
                data_folder.mkdir(parents=True, exist_ok=True)
                pd.concat([r.beam for r in runs], ignore_index=True).to_csv(
                    data_folder / "leading_energy_cuts.csv", index=False
                )
        source_path(output, args.mode).write_text(
            json.dumps(
                dict(
                    analysis="three_1mm_complete_leading_v1",
                    date_utc=datetime.now(timezone.utc).isoformat(),
                    mode=args.mode,
                    selection="separately detected, combined near-axis nitrogen K>=20 MeV charge gap within each run",
                    populations="double N1, double N2, restricted N1, flat pre-K N1",
                    comparison_scopes="matched 1 mm propagation length, source laser and numerical resolution; plasma composition differs",
                    primary_beam_metrics="all radii within selected longitudinal leading cut, forward uz>=1, K>=20 MeV",
                    first_bucket_model="05 separatrix only; never a beam-statistics selection",
                    source_paths={k: str(v) for k, v in paths.items()},
                    sources=[r.source() for r in runs],
                ),
                indent=2,
                default=str,
            )
        )
    print(dest, flush=True)
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project", type=Path, default=PROJECT)
    for name in (
        "double_original",
        "double_extension",
        "restricted_original",
        "restricted_extension",
        "flat",
    ):
        p.add_argument("--" + name.replace("_", "-"), type=Path)
    p.add_argument("--output-root", type=Path)
    p.add_argument(
        "--mode", choices=("full", "selection-check", "overlap", "context"), default="full"
    )
    p.add_argument("--scan-step", type=int, default=50)
    p.add_argument("--tracking-step", type=int, default=200)
    p.add_argument("--skip-tracking", action="store_true")
    p.add_argument("--skip-history", action="store_true")
    p.add_argument("--skip-cohort", action="store_true")
    p.add_argument("--skip-separatrix", action="store_true")
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)
    if args.self_test:
        from .three_tests import run_tests

        run_tests()
        return 0
    return run(args)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, KeyError, ValueError, RuntimeError) as exc:
        sys.exit(f"Analysis stopped safely: {exc}")
