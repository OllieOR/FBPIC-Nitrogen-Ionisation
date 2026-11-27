#!/usr/bin/env python3
"""Measure the first- and second-injector electrons in a single 1 mm run."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from diagnostics.result_layout import source_path, staged_results
import sys

from .joined import ExtendedRun
from .fresh import FreshRun
from .figures import evolution, plot_spectra, plot_phase, field_vs_charge, audit, cut_sensitivity
from .tracking import track, overlap_report
from .context import (
    restore_wake_and_separatrix,
    restore_laser,
    density_profile,
    release_history,
    seed_cohort,
    band_figures,
)

PROJECT = Path(__file__).resolve().parents[3]


def safe_output(output, inputs):
    output = output.resolve()
    for source in inputs:
        source = source.resolve()
        if output == source or output in source.parents or source in output.parents:
            raise ValueError(f"Results overlap simulation input directory: {output} / {source}")


def run_analysis(a):
    project = a.project.expanduser().resolve()
    original = (
        (a.original_run or project / "runs/second_injection_175_205um_run").expanduser().resolve()
    )
    extension = (
        (a.extension_run or project / "runs/second_injection_175_205um_1mm_extension")
        .expanduser()
        .resolve()
    )
    fresh = a.case == "5pct"
    if fresh:
        source = (a.run or project / "runs/double_injection_N1_5pct_1mm_run").expanduser().resolve()
        run = FreshRun(source, a.scan_step)
        inputs = [source]
    else:
        run = ExtendedRun(original, extension, a.scan_step)
        inputs = [original, extension]
    root = (
        (a.output_root or project / f"results/01_individual/03_double_injection/double_injection_{a.case}_1mm")
        .expanduser()
        .resolve()
    )
    safe_output(root, inputs)
    print(run.label, flush=True)
    print("Result:", root, flush=True)
    print(
        "Field snapshots:",
        len(run.index),
        "· history snapshots:",
        len(run.history_index),
        "· final:",
        run.latest,
        flush=True,
    )
    if a.dry_run:
        print("Saved diagnostics verified.", flush=True)
        return 0
    with staged_results(root) as out:
        if fresh and a.mode != "selection-check":
            validation = out / "09_validation"
            validation.mkdir(exist_ok=True)
            (validation / "verified_configuration.json").write_text(
                json.dumps(run.source(), indent=2)
            )
        if a.mode == "overlap":
            overlap_report(run, out / "09_validation")
        else:
            if a.mode == "selection-check":
                run.chosen = sorted(
                    {
                        it
                        for it in run.chosen
                        if it % 200 == 0 or it in (2000, 6000, 10750, 14000, 18000, 19950)
                    }
                )
            run.scan(collect_context=a.mode in ("full", "context"))
            if a.mode in ("full", "selection-check"):
                audit(run, out / "00_selection_check")
                cut_sensitivity(run, out / "00_selection_check")
            if a.mode in ("full", "context"):
                # The original wake period is restored exclusively for wake/trapping
                # context; no N1/N2 beam cuts or metrics depend on it.
                restore_wake_and_separatrix(
                    run,
                    out / "01_wake",
                    out / "05_separatrix",
                    with_separatrix=not a.skip_separatrix,
                )
                restore_laser(run, out / "02_laser")
                density_profile(run, out / "04_injection")
                release_history(run, out / "04_injection")
                if not a.skip_cohort:
                    seed_cohort(run, out / "04_injection")
            if a.mode == "full":
                electron_curves = out / "03_electrons/01_leading_evolution"
                evolution(run, electron_curves)
                plot_spectra(run, out / "03_electrons" / "02_spectra_and_phase")
                plot_phase(run, out / "03_electrons" / "02_spectra_and_phase")
                field_vs_charge(run, out / "07_field_and_charge")
                band_figures(run, out / "06_energy_bands")
                if not a.skip_tracking:
                    track(run, out / "08_particle_tracking")
                if not fresh:
                    overlap_report(run, out / "09_validation")
                data_folder = out / "03_electrons/data"
                data_folder.mkdir(parents=True, exist_ok=True)
                run.beam.to_csv(data_folder / "leading_energy_cuts.csv", index=False)
            if a.mode == "context" and not fresh:
                overlap_report(run, out / "09_validation")
        source_path(out, a.mode).write_text(
            json.dumps(
                dict(
                    first_injector=a.case,
                    created_utc=datetime.now(timezone.utc).isoformat(),
                    mode=a.mode,
                    selection="particle-defined common near-axis N1+N2 charge-gap, K>=20 MeV",
                    quality_metrics="all saved radii inside selected leading window, K>=20 MeV",
                    model="frozen wake separatrix context only; never selects beam statistics",
                    source=run.source(),
                ),
                indent=2,
                default=str,
            )
        )
    print(root, flush=True)
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project", type=Path, default=PROJECT)
    p.add_argument("--case", choices=("20pct", "5pct"), default="20pct")
    p.add_argument("--run", type=Path, help="Override the fresh 5% run")
    p.add_argument("--original-run", type=Path)
    p.add_argument("--extension-run", type=Path)
    p.add_argument("--output-root", type=Path)
    p.add_argument(
        "--mode", choices=("full", "selection-check", "overlap", "context"), default="full"
    )
    p.add_argument("--scan-step", type=int, default=50)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--skip-tracking", action="store_true")
    p.add_argument("--skip-cohort", action="store_true")
    p.add_argument("--skip-separatrix", action="store_true")
    a = p.parse_args(argv)
    if a.case == "5pct" and a.mode == "overlap":
        p.error("The 5% run starts at iteration zero and has no restart overlap.")
    if a.case == "5pct" and (a.original_run or a.extension_run):
        p.error("Use --run for the fresh 5% case.")
    if a.case == "20pct" and a.run:
        p.error("Use --original-run and --extension-run for the 20% case.")
    if a.self_test:
        if a.case == "5pct":
            from .tests_fresh import run_tests
        else:
            from .tests_complete import run_tests
        run_tests()
        return 0
    return run_analysis(a)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, KeyError, OSError, RuntimeError) as err:
        sys.exit(f"Analysis stopped safely: {err}")
