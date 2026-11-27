#!/usr/bin/env python3
"""Generate the complete 1 mm double-injection resolution comparison."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from compare import draw_final_spectra, load_runs, write_tables
from full_diagnostics import compare_figures as figures, joined, reader
from full_diagnostics.core import measurements
from run import CASES, END, PROJECT, prepare_case


def prepare_comparison(name, step):
    reference, refined = load_runs(name, step, joined, reader)
    refined.is_fresh = True
    refined.history_index = measurements.file_index(refined.path / "particle_history" / "hdf5")
    cadence = int(refined.config["history_period"])
    joined.cadence_check(
        refined.history_index, 0, (END - 1) // cadence * cadence, cadence,
        "Refined particle history", extra_final=refined.latest,
    )
    joined.validate_times(refined.history_index, refined.config["dt"], "Refined particle history")
    if set(reference.history_index) != set(refined.history_index):
        raise ValueError("Particle histories must cover the same iterations in both runs.")

    # The refined launcher uses the archived original input and records its new
    # density profile separately. Verify that file against the executed source.
    case, _ = prepare_case(PROJECT, name)
    if case.parameters() != refined.config:
        raise ValueError("The refined run configuration does not match its archived input.")
    saved = np.loadtxt(refined.path / "prescribed_density_profile.csv", delimiter=",", skiprows=1)
    if saved.shape != (2401, 7) or not np.all(np.isfinite(saved)):
        raise ValueError("The refined run has an invalid saved density profile.")
    expected = case.density_columns(np.linspace(0, case.p_zmax, 2401))
    # Floating coordinates on the sampled taper boundaries may round slightly.
    np.testing.assert_allclose(saved[:, 0], expected[:, 0], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(saved[:, 1:] / 1e24, expected[:, 1:] / 1e24, rtol=1e-12, atol=1e-12)
    profile = case.density_columns(np.linspace(0, 270e-6, 541))
    return (reference, refined), profile


def render(runs, profile, dest, tracking_step):
    steps = (
        ("Check reference checkpoint overlap", figures.overlap, "00_Run_validation"),
        ("Draw wake density and longitudinal fields", figures.wake, "01_wake"),
        ("Compare laser evolution", figures.laser, "02_laser"),
        ("Audit the leading-bunch selection", figures.selection_audit, "00_selection_check"),
        ("Compare beam evolution and energy cuts", figures.curves, "03_electrons/01_leading_evolution"),
        ("Draw spectra and longitudinal phase space", figures.spectra_phase, "03_electrons/02_spectra_and_phase"),
        ("Compare energy-band metrics", figures.fband, "06_energy_bands"),
        ("Compare field and charge density", figures.field_charge, "07_field_and_charge"),
        ("Calculate the frozen-wake separatrices", figures.frozen_separatrices, "05_separatrix"),
    )
    for message, plot, folder in steps:
        print(message, flush=True)
        plot(runs, dest / folder)

    print("Compare first observations and the iteration-6000 cohorts", flush=True)
    figures.injection(runs, dest / "04_injection", profile)
    print("Track the fixed leading-particle IDs", flush=True)
    figures.fixed_id(runs, dest / "08_particle_tracking", sample_step=tracking_step)

    tables = dest / "09_source_data"
    tables.mkdir()
    write_tables(runs, tables)
    draw_final_spectra(runs, reader, dest)
    metadata = {
        "comparison": "double-injection resolution at a fixed gas profile",
        "physics": "Identical initial gas density and two nitrogen windows in both runs.",
        "reference_restart_iteration": joined.RESTART,
        "refined_initial_iteration": 0,
        "paired_field_iterations": runs[0].chosen,
        "matched_particle_history_iterations": sorted(runs[0].history_index),
        "beam_selection": "Per-run leading interval from combined N1/N2 K >= 20 MeV, r <= 2 µm.",
        "runs": [run.source() for run in runs],
    }
    (dest / "sources.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (dest / "START_HERE.md").write_text(
        "# Double-injection convergence comparison\n\n"
        f"The 1 mm reference ({runs[0].label}) is compared with the fresh run ({runs[1].label}).\n"
        "The nitrogen profile, laser and longitudinal and radial grids are matched.\n"
        "The original continuation starts at checkpoint 10,000. Its overlap is checked separately.\n\n"
        "- **00_Run_validation** compares the original run on either side of that restart.\n"
        "- **00_selection_check** shows the same particle-defined leading-bunch audit in each run.\n"
        "- **01_wake** and **02_laser** compare wake structure, longitudinal fields and laser evolution.\n"
        "- **03_electrons** shows bunch properties, energy cuts, spectra and longitudinal phase space.\n"
        "- **04_injection** shows the prescribed profile, first sampled appearances and the 6000-step cohort.\n"
        "- **05_separatrix** gives frozen-wake context for the matched stages.\n"
        "- **06_energy_bands** and **07_field_and_charge** compare spectral bands and longitudinal fields.\n"
        "- **08_particle_tracking** follows fixed particle IDs selected independently in each run.\n"
        "- **09_source_data** includes the matched beam tables and final differences at iteration 19950.\n\n"
        "The leading interval is identified independently in each run from combined near-axis N1/N2 "
        "charge at K ≥ 20 MeV. Reported bunch moments use all radii within that interval. "
        "Frozen-wake contours provide physical context. Particles may have been released before their "
        "first saved appearance. Particle IDs are specific to "
        "each species and run. An on-axis field proxy is used for the charge overlays, with gathered "
        "fields shown separately for tracked particles.\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, default="nm3-nt16")
    parser.add_argument("--scan-step", type=int, default=50)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    try:
        runs, profile = prepare_comparison(args.case, args.scan_step)
        print(
            f"{len(runs[0].chosen)} matched field snapshots and "
            f"{len(runs[0].history_index)} particle histories per run.",
            flush=True,
        )
        if args.dry_run:
            return
        for run in runs:
            print(f"Scanning {run.label}", flush=True)
            run.scan(collect_context=True)

        root = PROJECT / "results" / "02_comparisons" / "03_double_injection" / "convergence"
        root.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
        destination = root / f"full_{args.case}_{stamp}"
        with TemporaryDirectory(prefix=".comparison_", dir=root) as stage:
            staging = Path(stage) / "results"
            staging.mkdir()
            render(runs, profile, staging, tracking_step=max(args.scan_step, 200))
            staging.rename(destination)
        print(destination, flush=True)
    except (AssertionError, KeyError, OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
