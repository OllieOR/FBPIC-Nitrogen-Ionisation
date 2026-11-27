#!/usr/bin/env python3
"""Compare the leading bunch for 20% and 5% first-injector nitrogen at 1 mm."""

from pathlib import Path
from diagnostics.result_layout import source_path, staged_results
from datetime import datetime, timezone
import argparse, json, sys
import numpy as np
import pandas as pd
from .joined import ExtendedRun
from .fresh import FreshRun
from .compare_figures import (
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

PROJECT = Path(__file__).resolve().parents[3]
SHARED = (
    "Nz",
    "Nr",
    "Nm",
    "dt",
    "zmin",
    "zmax",
    "rmax",
    "p_rmax",
    "p_zmin",
    "p_zmax",
    "p_nz",
    "p_nr",
    "p_nt",
    "a0",
    "w0",
    "tau",
    "z0",
    "z_foc",
    "lambda0",
    "theta_pol",
    "v_window",
    "window_travel",
    "N_step",
    "diag_period",
    "history_period",
    "last_snapshot",
    "nitrogen_full_end",
    "nitrogen_taper_length",
    "n_N_second",
    "random_seed",
)


def verify_pair(old, new):
    for name in SHARED:
        a, b = old.config.get(name), new.config.get(name)
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            ok = np.isclose(a, b, rtol=1e-12, atol=0)
        else:
            ok = a == b
        if not ok:
            raise ValueError(f"Numerical/injection mismatch {name}: 20%={a}, 5%={b}")
    assert old.config["N_step"] == new.config["N_step"] == 20000
    if len(old.index) != 400 or len(new.index) != 400 or set(old.index) != set(new.index):
        raise ValueError("Expected 400 exactly matched field snapshots ending at 19950")
    if len(old.history_index) != 101 or len(new.history_index) != 101:
        raise ValueError("Expected 101 unfiltered histories in each 1-mm run")
    if new.path in (old.path, old.original):
        raise ValueError("Simulation run directories must be distinct")
    expected_n = 11e24 * 0.05 / 1.3
    if not (
        np.isclose(old.config["n_N"], 1e24, rtol=1e-12)
        and np.isclose(new.config["n_N"], expected_n, rtol=1e-12)
        and np.isclose(2 * old.config["n_He"] + 7 * old.config["n_N"], 11e24, rtol=1e-12)
        and np.isclose(2 * new.config["n_He"] + 7 * new.config["n_N"], 11e24, rtol=1e-12)
    ):
        raise ValueError("5%-versus-20% mixture and fully-stripped density mismatch")
    return True


def protect_output(out, inputs):
    out = out.resolve()
    for source in inputs:
        src = source.resolve()
        if out == src or out in src.parents or src in out.parents:
            raise ValueError(f"Unsafe result location {out} / {src}")


def run(a):
    project = a.project.expanduser().resolve()
    paths = {
        "original20": (a.original20 or project / "runs/second_injection_175_205um_run")
        .expanduser()
        .resolve(),
        "extension20": (a.extension20 or project / "runs/second_injection_175_205um_1mm_extension")
        .expanduser()
        .resolve(),
        "fresh5": (a.fresh5 or project / "runs/double_injection_N1_5pct_1mm_run")
        .expanduser()
        .resolve(),
    }
    dest = (
        (a.output_root or project / "results/02_comparisons/03_double_injection/injection_1mm_20_vs_5pct")
        .expanduser()
        .resolve()
    )
    protect_output(dest, paths.values())
    old = ExtendedRun(paths["original20"], paths["extension20"], a.scan_step)
    new = FreshRun(paths["fresh5"], a.scan_step)
    runs = (old, new)
    verify_pair(old, new)
    print("\nN1 20% and 5% at 1 mm")
    for r in runs:
        print(
            f"  {r.label}: {r.path} | fields {len(r.index)}, histories {len(r.history_index)}, final {r.latest}",
            flush=True,
        )
    print("  Output:", dest, flush=True)
    if a.dry_run:
        print(
            "DRY RUN PASSED: complete 20% original/extension and fresh 5% input verified; no files written."
        )
        return 0
    with staged_results(dest) as out:
        if a.mode == "overlap":
            overlap(runs, out / "09_validation")
        else:
            if a.mode == "selection-check":
                stages = {0, 2000, 6000, 10750, 14000, 18000, 19950}
                for r in runs:
                    r.chosen = [it for it in r.chosen if it in stages]
            for r in runs:
                print("Scanning", r.label, flush=True)
                r.scan(collect_context=a.mode in ("full", "context"))
            if a.mode in ("full", "selection-check"):
                selection_audit(runs, out / "00_selection_check")
            if a.mode in ("full", "context"):
                wake(runs, out / "01_wake")
                laser(runs, out / "02_laser")
                injection(
                    runs,
                    out / "04_injection",
                    with_history=not a.skip_history,
                    with_cohort=not a.skip_cohort,
                )
                if not a.skip_separatrix:
                    frozen_separatrices(runs, out / "05_separatrix")
            if a.mode == "full":
                curves(runs, out / "03_electrons" / "01_leading_evolution")
                spectra_phase(runs, out / "03_electrons" / "02_spectra_and_phase")
                fband(runs, out / "06_energy_bands")
                field_charge(runs, out / "07_field_and_charge")
                if not a.skip_tracking:
                    fixed_id(runs, out / "08_particle_tracking", sample_step=a.tracking_step)
            if a.mode in ("full", "context"):
                overlap(runs, out / "09_validation")
            if a.mode == "full":
                data_folder = out / "03_electrons/data"
                data_folder.mkdir(parents=True, exist_ok=True)
                pd.concat([r.beam for r in runs], ignore_index=True).to_csv(
                    data_folder / "leading_energy_cuts.csv", index=False
                )
        source_path(out, a.mode).write_text(
            json.dumps(
                dict(
                    package="double_N1_20_vs_5_1mm_complete_leading_v1",
                    created_utc=datetime.now(timezone.utc).isoformat(),
                    mode=a.mode,
                    cases=["20% N1", "20% N2", "5% N1", "5% N2"],
                    selection="independent per-run leading charge gap from combined near-axis K>=20 MeV N1+N2",
                    beam_metrics="shared within-run longitudinal interval, all radii, forward u_z>=1, K>=20 MeV",
                    physics="fully stripped N1 density held 11e24 m^-3, pre-K differs; N2 source unchanged",
                    caution="different initial plasma composition; not a pure beam-loading isolation",
                    sources={k: str(v) for k, v in paths.items()},
                    run_metadata=[r.source() for r in runs],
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
    p.add_argument("--original20", type=Path)
    p.add_argument("--extension20", type=Path)
    p.add_argument("--fresh5", type=Path)
    p.add_argument("--output-root", type=Path)
    p.add_argument(
        "--mode", choices=("full", "selection-check", "context", "overlap"), default="full"
    )
    p.add_argument("--scan-step", type=int, default=50)
    p.add_argument("--tracking-step", type=int, default=200)
    p.add_argument("--skip-history", action="store_true")
    p.add_argument("--skip-cohort", action="store_true")
    p.add_argument("--skip-separatrix", action="store_true")
    p.add_argument("--skip-tracking", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--self-test", action="store_true")
    a = p.parse_args(argv)
    if a.self_test:
        from .compare_tests import run_tests

        run_tests()
        return 0
    return run(a)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, KeyError, RuntimeError, OSError) as error:
        sys.exit(f"Comparison stopped safely: {error}")
