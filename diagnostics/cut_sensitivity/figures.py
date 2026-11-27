#!/usr/bin/env python3
"""Draw the Section 2.5 cut comparisons from the saved table."""

from __future__ import annotations
import argparse
from pathlib import Path
import sys

if not __package__ or not __package__.startswith("diagnostics."):
    project_path = str(Path(__file__).resolve().parents[2])
    if project_path not in sys.path:
        sys.path.insert(0, project_path)

from diagnostics.result_layout import output_lock, staged_results

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = (
    Path(__file__).resolve().parents[2]
    / "results/02_comparisons/02_restricted_injection/ionisation_vs_restricted/10_cut_sensitivity"
)
INPUT = ROOT / "data/cut_sensitivity.csv"

EMITTANCE_MEASURES = [
    ("normalised_emittance_x_mm_mrad", "Normalised x-emittance (mm mrad)", "Emittance_x"),
    ("normalised_emittance_y_mm_mrad", "Normalised y-emittance (mm mrad)", "Emittance_y"),
]
MEASURES = [
    ("charge_pC", "Charge (pC)", "Charge"),
    ("mean_K_MeV", "Mean kinetic energy (MeV)", "Mean_energy"),
    ("relative_rms_spread_pct", "Relative RMS energy spread (%)", "Energy_spread"),
    ("rms_transverse_size_um", "RMS transverse size (µm)", "Transverse_size"),
    *EMITTANCE_MEASURES,
]
CUTS = [
    ("K_ge_20_MeV", "K ≥ 20 MeV", "#1f77b4", "-"),
    ("K_ge_50_MeV", "K ≥ 50 MeV", "#ff7f0e", "-"),
    ("K_ge_100_MeV", "K ≥ 100 MeV", "#2ca02c", "-"),
    ("K_ge_20_MeV_r_le_2_um", "K ≥ 20 MeV; r ≤ 2 µm", "#d62728", "-."),
]
CASES = [
    ("baseline", "Ionisation baseline", "#1f77b4", "-"),
    ("restricted", "Restricted injection", "#ff7f0e", "--"),
]


def load_data(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError("Missing embedded sensitivity data: " + str(path))
    data = pd.read_csv(path)
    expected = {
        "case",
        "iteration",
        "distance_um",
        "selection",
        "status",
        "effective_macroparticles",
    } | {m[0] for m in MEASURES}
    if missing := expected - set(data.columns):
        raise ValueError("Embedded sensitivity CSV missing columns: " + repr(sorted(missing)))
    if not set(data.case.unique()).issubset({"baseline", "restricted"}):
        raise ValueError("Unexpected case labels; refusing to plot")
    if (data.charge_pC < 0).any():
        raise ValueError("Negative charge found; expected positive charge magnitude")
    for case in ("baseline", "restricted"):
        for cut, _, _, _ in CUTS:
            sub = data.loc[data.case.eq(case) & data.selection.eq(cut)]
            if sub.empty or sub.iteration.duplicated().any():
                raise ValueError(f"Absent or duplicate snapshots for {case}, {cut}")
            if (sub["status"].isin(["resolved", "low_effective_count"]) == False).any():
                raise ValueError(f"Unexpected status for {case} {cut}")
    return data


def values(data: pd.DataFrame, case: str, cut: str, metric: str) -> tuple[np.ndarray, np.ndarray]:
    sub = data.loc[data.case.eq(case) & data.selection.eq(cut)].sort_values("distance_um")
    x = sub.distance_um.to_numpy(dtype=float)
    y = sub[metric].to_numpy(dtype=float)
    # Charge can be reported even for <20 effective macroparticles.
    # Statistical beam-quality metrics cannot be trusted at very low counts.
    if metric != "charge_pC":
        y = np.where(sub.effective_macroparticles.to_numpy(dtype=float) >= 20, y, np.nan)
    return x, y


def configure():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.labelsize": 12,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 9,
            "axes.grid": True,
            "grid.alpha": 0.24,
            "grid.linewidth": 0.8,
            "lines.linewidth": 2.1,
            "savefig.dpi": 200,
        }
    )


def k100_comparisons(data: pd.DataFrame, output: Path) -> None:
    OUT_K100 = output / "01_comparison_100mev"
    OUT_K100.mkdir(parents=True, exist_ok=True)
    for j, (key, ylabel, tag) in enumerate(MEASURES, start=1):
        fig, ax = plt.subplots(figsize=(9.7, 5.3), constrained_layout=True)
        for case, label, color, style in CASES:
            x, y = values(data, case, "K_ge_100_MeV", key)
            ax.plot(x, y, color=color, linestyle=style, label=label)
        ax.set(
            xlabel="Laser distance from plasma entrance (µm)",
            ylabel=ylabel,
            title="Ionisation vs restricted — K ≥ 100 MeV",
        )
        ax.set_xlim(0, 550)
        if key != "mean_K_MeV":
            ax.set_ylim(bottom=0)
        ax.legend(loc="best")
        path = OUT_K100 / f"{j:02d}_{tag}.png"
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)


def plot_cut_curves(ax, data, case, metric):
    for cut, label, color, style in CUTS:
        x, y = values(data, case, cut, metric)
        ax.plot(x, y, label=label, color=color, linestyle=style, linewidth=1.9)
    ax.set_xlim(0, 550)


def save_cut_figure(fig, first_axis, path):
    handles, labels = first_axis.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=4, frameon=False)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def cut_comparisons(data: pd.DataFrame, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for j, (key, ylabel, tag) in enumerate(MEASURES, start=1):
        fig, axes = plt.subplots(
            1, 2, figsize=(13.3, 5.0), sharex=True, sharey=True, constrained_layout=True
        )
        for ax, (case, caselabel, _, _) in zip(axes, CASES):
            plot_cut_curves(ax, data, case, key)
            ax.set_title(caselabel)
            ax.set_xlabel("Laser distance from plasma entrance (µm)")
        if key != "mean_K_MeV":
            axes[0].set_ylim(bottom=0)
        axes[0].set_ylabel(ylabel)
        save_cut_figure(fig, axes[0], folder / f"{j:02d}_{tag}.png")

    fig, axes = plt.subplots(
        2, 2, figsize=(13.3, 8.0), sharex=True, sharey="row", constrained_layout=True
    )
    for (key, ylabel, _), row in zip(EMITTANCE_MEASURES, axes):
        for ax, (case, _, _, _) in zip(row, CASES):
            plot_cut_curves(ax, data, case, key)
        row[0].set_ylim(bottom=0)
        row[0].set_ylabel(ylabel)
    for ax, (_, caselabel, _, _) in zip(axes[0], CASES):
        ax.set_title(caselabel)
    fig.supxlabel("Laser distance from plasma entrance (µm)")
    save_cut_figure(fig, axes[0, 0], folder / "07_Normalised_emittance.png")


def check(data):
    print("Snapshot count per case and selection:")
    print(data.groupby(["case", "selection"]).size().to_string())
    print("Final K ≥ 100 MeV values:")
    latest = (
        data.loc[data.selection.eq("K_ge_100_MeV")].sort_values("iteration").groupby("case").tail(1)
    )
    print(
        latest[
            [
                "case",
                "iteration",
                "charge_pC",
                "mean_K_MeV",
                "relative_rms_spread_pct",
                "normalised_emittance_x_mm_mrad",
                "normalised_emittance_y_mm_mrad",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate embedded data and show last-snapshot values without writing files",
    )
    parser.add_argument("--input", type=Path, default=INPUT)
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument(
        "--cuts-only", action="store_true", help="Redraw just the four-cut comparison figures"
    )
    args = parser.parse_args()
    data = load_data(args.input)
    check(data)
    if args.check:
        return
    output = args.output.expanduser().resolve()
    if args.cuts_only:
        output.mkdir(parents=True, exist_ok=True)
        with output_lock(output), staged_results(output / "02_cut_comparison") as stage:
            configure()
            cut_comparisons(data, stage)
    else:
        with staged_results(output) as stage:
            render(data, stage)


def render(data, output):
    configure()
    k100_comparisons(data, output)
    cut_comparisons(data, output / "02_cut_comparison")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError) as exc:
        print("ERROR:", exc, file=sys.stderr)
        sys.exit(1)
