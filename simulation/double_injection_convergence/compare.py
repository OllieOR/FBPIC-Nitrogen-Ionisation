#!/usr/bin/env python3
"""Compare the two nitrogen populations using the existing leading-bunch diagnostic."""

import argparse
from importlib import import_module
import json
from pathlib import Path
import sys
from tempfile import mkdtemp

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from run import CASES, END, EXTENSION, FINAL, ORIGINAL, PROFILE, PROJECT, changes, read_json, run_folder

METRICS = {
    "charge_pC": ("Charge (pC)", 1),
    "mean_K_MeV": ("Mean energy (MeV)", 1),
    "relative_rms_spread": ("Relative RMS spread (%)", 100),
    "rms_x_um": ("RMS size x (µm)", 1),
    "rms_y_um": ("RMS size y (µm)", 1),
    "normalised_emittance_x_mm_mrad": ("Normalised emittance x (mm mrad)", 1),
    "normalised_emittance_y_mm_mrad": ("Normalised emittance y (mm mrad)", 1),
}


def analysis_modules():
    sys.path.insert(0, str(PROJECT))
    for folder in ("injection_1mm", "double_1mm_complete_leading"):
        package = f"diagnostics.{folder}.analysis"
        path = PROJECT.joinpath(*package.split("."))
        if all((path / f"{name}.py").is_file() for name in ("joined", "reader", "figures")):
            return [import_module(f"{package}.{name}") for name in ("joined", "reader", "figures")]
    raise ValueError("The existing 1 mm leading-bunch diagnostic is missing.")


def load_runs(name, step, joined, reader):
    old = joined.ExtendedRun(PROJECT / "runs" / ORIGINAL, PROJECT / "runs" / EXTENSION, step)
    old.label = "Nm 2, p_nt 8"
    new_path = run_folder(PROJECT, name)
    record = read_json(new_path / "run_config.json")
    modes, sampling = CASES[name]
    if record.get("resolution_case") != name or record["completed_iteration"] != END:
        raise ValueError(f"Incomplete or incorrect run configuration in {new_path}.")
    origin = read_json(PROJECT / "runs" / ORIGINAL / "run_config.json")
    if any(record.get(k) != origin.get(k) for k in ("input_fingerprint", "software")):
        raise ValueError("Fresh run and reference differ in input source or software version.")

    new = reader.RecordedRun(new_path, f"Nm {modes}, p_nt {sampling}", PROFILE, step, require_complete=True)
    allow = {"Nm", "p_nt"} if modes != old.config["Nm"] else {"p_nt"}
    if changes(old.config, new.config) != allow or (new.config["Nm"], new.config["p_nt"]) != (modes, sampling):
        raise ValueError("The compared runs differ beyond the requested resolution change.")
    if set(old.index) != set(new.index) or new.latest != FINAL:
        raise ValueError("Expected the same saved iterations through the 1 mm endpoint.")
    # The joined reader also includes the full particle-history cadence. Use
    # exactly the fresh reader's selected iterations for both field scans.
    old.chosen = list(new.chosen)
    return old, new


def draw_evolution(runs, dest):
    fig, axs = plt.subplots(2, 4, figsize=(15, 7), layout="constrained")
    for ax, (key, (label, scale)) in zip(axs.flat, METRICS.items()):
        for run, style in zip(runs, ("-", "--")):
            for origin, color in (("N1", "#215a9a"), ("N2", "#b05225")):
                frame = run.scope(origin, "leading", 20.)
                ax.plot(frame.iteration, frame[key] * scale, style, color=color, label=f"{origin} · {run.label}")
        ax.set(xlabel="Iteration", ylabel=label)
        ax.grid(alpha=.2)
    lines, labels = axs[0, 0].get_legend_handles_labels()
    axs[1, 3].axis("off")
    axs[1, 3].legend(lines, labels, loc="center", frameon=False)
    fig.suptitle("Double injection · leading bunch, K ≥ 20 MeV")
    fig.savefig(dest / "evolution.png", dpi=160)
    plt.close(fig)


def draw_final_spectra(runs, reader, dest):
    samples = {}
    for run in runs:
        panel = run.panels[FINAL]
        for origin in ("N1", "N2"):
            population = panel.populations[origin]
            selection = reader.selected(population, panel.frame, threshold=20.)
            samples[(run.label, origin)] = population["K"][selection], population["q"][selection]
    max_energy = max((float(energy.max()) for energy, _ in samples.values() if energy.size), default=22.)
    edges = np.arange(20., max(24., np.ceil(max_energy / 2) * 2 + 2), 2.)
    fig, axs = plt.subplots(1, 2, figsize=(10, 4), sharex=True, layout="constrained")
    rows = []
    for ax, run in zip(axs, runs):
        for origin, color in (("N1", "#215a9a"), ("N2", "#b05225")):
            energy, charge = samples[(run.label, origin)]
            hist = np.histogram(energy, bins=edges, weights=charge)[0]
            per_mev = hist / np.diff(edges)
            rows.extend(zip([run.label] * len(hist), [origin] * len(hist), edges[:-1], edges[1:], per_mev))
            ax.stairs(per_mev, edges, label=origin, color=color)
        ax.set(title=run.label, xlabel="Kinetic energy (MeV)", ylabel="dQ/dK (pC/MeV)")
        ax.legend()
    fig.suptitle(f"Leading-bunch spectra · iteration {FINAL}")
    fig.savefig(dest / "final_spectra.png", dpi=160)
    plt.close(fig)
    pd.DataFrame(rows, columns=["case", "origin", "bin_low_MeV", "bin_high_MeV", "dQ_dK_pC_per_MeV"]).to_csv(
        dest / "final_spectra.csv", index=False
    )


def write_tables(runs, directory):
    beam = pd.concat([run.beam for run in runs], ignore_index=True)
    beam.to_csv(directory / "leading_energy_cuts.csv", index=False)
    pd.concat([run.snapshots for run in runs], ignore_index=True).to_csv(directory / "leading_windows.csv", index=False)
    pd.concat([run.sensitivity for run in runs], ignore_index=True).to_csv(directory / "window_sensitivity.csv", index=False)
    endpoint = beam.loc[
        beam.iteration.eq(FINAL) & beam.origin.isin(("N1", "N2")) &
        beam.energy_min_MeV.isin((20., 50., 100.)) & ~beam.compact_only
    ]
    index = ["origin", "energy_min_MeV"]
    reference = endpoint.loc[endpoint.case.eq(runs[0].label)].set_index(index)[list(METRICS)]
    rerun = endpoint.loc[endpoint.case.eq(runs[1].label)].set_index(index)[list(METRICS)]
    pd.concat({"reference": reference, "rerun": rerun, "rerun_minus_reference": rerun - reference}, axis=1).to_csv(
        directory / "final_comparison.csv"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, default="nm3-nt16")
    parser.add_argument("--scan-step", type=int, default=200)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    try:
        joined, reader, figures = analysis_modules()
        runs = load_runs(args.case, args.scan_step, joined, reader)
        print(f"{len(runs[0].chosen)} matched snapshots through iteration {FINAL}.", flush=True)
        if args.dry_run:
            return
        for run in runs:
            run.scan()
        root = PROJECT / "results" / "02_comparisons" / "03_double_injection" / "convergence"
        root.mkdir(parents=True, exist_ok=True)
        dest = Path(mkdtemp(prefix=f"{args.case}_", dir=root))
        write_tables(runs, dest)
        draw_evolution(runs, dest)
        draw_final_spectra(runs, reader, dest)
        for run, folder in zip(runs, ("reference_phase", "rerun_phase")):
            figures.plot_phase(run, dest / folder)
        (dest / "sources.json").write_text(json.dumps([run.source() for run in runs], indent=2, default=str) + "\n")
        print(dest)
    except (KeyError, OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
