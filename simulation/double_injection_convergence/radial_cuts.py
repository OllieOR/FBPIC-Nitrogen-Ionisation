#!/usr/bin/env python3
"""Apply the restricted four-way radial-gap sweep to the double-injection runs."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from compare import load_runs
from full_diagnostics import joined, reader
from full_diagnostics.core import fields, measurements, particles
from full_diagnostics.core.bunch import MIN_EFFECTIVE_COUNT
from radial_cut_figures import draw_evolution, draw_phase, draw_radial_map, draw_spectra
from run import CASES, FINAL, PROJECT

NEAR_AXIS_UM = 2.0
RADIAL_BIN_UM = 0.25
MIN_GAP_UM = 1.0
MIN_INNER_FRACTION = 0.05
ORIGINS = ("N1", "N2", "N_total")


def low_charge_radial_gap(radius, charge, max_gap_charge):
    """Find the first weakly occupied 1 µm interval before any outer charge."""
    weights = charge[radius <= NEAR_AXIS_UM]
    if not np.any(weights > 0) or weights.sum() ** 2 < MIN_EFFECTIVE_COUNT * (weights @ weights):
        return None
    bins = np.floor(radius / RADIAL_BIN_UM).astype(int)
    charge_by_bin = np.bincount(bins, weights=charge)
    cumulative = np.r_[0., charge_by_bin.cumsum()]
    width = round(MIN_GAP_UM / RADIAL_BIN_UM)
    starts = np.arange(round(NEAR_AXIS_UM / RADIAL_BIN_UM), len(cumulative) - width)
    ends = starts + width
    inside = cumulative[starts]
    gap_charge = cumulative[ends] - inside
    last_occupied = np.flatnonzero(charge_by_bin > 0)[-1]
    min_inner = MIN_INNER_FRACTION * cumulative[-1]
    valid = np.flatnonzero((gap_charge <= max_gap_charge)
                           & (inside >= min_inner) & (ends <= last_occupied))
    if valid.size:
        i = valid[0]
        return float(starts[i] * RADIAL_BIN_UM), float(ends[i] * RADIAL_BIN_UM)
    return None


def beam_metrics(data, mask, radius, resolved):
    values = measurements.statistics(data, mask)
    charge = values["charge_pC"]
    compact_charge = float(data["q"][mask & (radius <= NEAR_AXIS_UM)].sum())
    values["compact_charge_pC"] = compact_charge
    values["compact_fraction"] = compact_charge / charge if charge > 0 else np.nan
    emittance = np.sqrt(
        values["normalised_emittance_x_mm_mrad"] * values["normalised_emittance_y_mm_mrad"]
    )
    mean = values["mean_K_MeV"]
    spread = values["rms_spread_MeV"]
    terms = np.asarray([charge, mean, spread, emittance])
    merit = charge * mean / (spread * emittance) if np.all(np.isfinite(terms) & (terms > 0)) else np.nan
    values["geometric_mean_normalised_emittance_mm_mrad"] = emittance
    values["F_improved_pC_per_mm_mrad"] = merit
    values["F_energy_weighted_pC_MeV_per_mm_mrad"] = merit * mean
    return values if resolved else dict.fromkeys(values, np.nan)


def measure(run, frame, by_origin, minimum_energy, percentages, keep_panel):
    combined = reader.combine(by_origin["N1"], by_origin["N2"])
    frame.bunch = particles.detect_bunch(combined, frame)
    resolved = frame.bunch.resolved
    uncut = reader.selected(combined, frame, threshold=minimum_energy)
    split = int(uncut[:len(by_origin["N1"]["q"])].sum())
    energetic = {key: values[uncut] for key, values in combined.items() if key != "id"}
    radius = np.hypot(energetic["x"], energetic["y"])
    charge = energetic["q"]
    full_charge = float(charge.sum())
    base = dict(
        case=run.label, iteration=frame.iteration,
        distance_from_entrance_um=frame.laser_um - run.entrance_um,
        selection=f"xi_window_K{minimum_energy:g}" if resolved else "unresolved_xi",
        longitudinal_status=frame.bunch.status, minimum_K_MeV=minimum_energy,
        xi_rear_um=frame.bunch.low, xi_front_um=frame.bunch.high,
    )
    rows, gaps, limits = [], [], {}
    parts = {"N1": slice(0, split), "N2": slice(split, None), "N_total": slice(None)}
    data_by_origin = {
        origin: {key: values[part] for key, values in energetic.items()}
        for origin, part in parts.items()
    }
    all_energetic = np.ones(len(radius), dtype=bool)
    before = {
        origin: beam_metrics(data_by_origin[origin], all_energetic[part], radius[part], resolved)
        for origin, part in parts.items()
    }
    for percent in percentages:
        allowed = full_charge * percent / 100
        gap = low_charge_radial_gap(radius, charge, allowed) if resolved else None
        low, high = gap or (np.nan, np.nan)
        limit = (low + high) / 2
        limits[percent] = limit
        filtered = radius <= limit if gap else all_energetic
        status = "applied" if gap else ("no radial gap" if resolved else "unresolved longitudinal window")
        note = dict(
            **base, max_gap_charge_percent=percent, radial_status=status,
            radial_gap_low_um=low, radial_gap_high_um=high, radial_cut_um=limit,
            max_gap_charge_pC=allowed if resolved else np.nan,
            gap_charge_pC=float(charge[(radius >= low) & (radius < high)].sum()) if gap else np.nan,
            min_inner_charge_percent=100 * MIN_INNER_FRACTION,
        )
        gaps.append(note)
        for origin, part in parts.items():
            data = data_by_origin[origin]
            previous = before[origin]
            after = beam_metrics(data, filtered[part], radius[part], resolved) if gap else previous
            before_charge = previous["charge_pC"]
            rows.append(dict(
                **note, origin=origin,
                retained_charge_fraction=after["charge_pC"] / before_charge if before_charge > 0 else np.nan,
                **{f"before_{key}": value for key, value in previous.items()}, **after,
            ))
    panel = None
    if keep_panel:
        panel = dict(
            case=run.label, distance=base["distance_from_entrance_um"], resolved=resolved,
            radius=radius, q=charge, K=energetic["K"],
            xi=energetic["z"] - frame.laser_um, uz=energetic["uz"],
            is_n1=np.arange(len(radius)) < split, limits=limits,
        )
    return rows, gaps, panel


def scan(runs, minimum_energy, percentages):
    from openpmd_viewer import OpenPMDTimeSeries

    tables, boundaries, panels = [], [], {}
    stage_steps = {*reader.PLOT_STAGES, FINAL}
    for run in runs:
        series = {}
        for count, iteration in enumerate(run.chosen, 1):
            path = run.index[iteration][0]
            if path.parent not in series:
                series[path.parent] = OpenPMDTimeSeries(
                    str(path.parent), check_all_files=False, backend="h5py"
                )
            frame = fields.read_frame(series[path.parent], iteration, run.config, save_maps=False)
            by_origin = {
                origin: reader.read_population(path, iteration, species)
                for origin, species in zip(ORIGINS[:2], reader.SOURCE_NAMES, strict=True)
            }
            rows, gaps, panel = measure(
                run, frame, by_origin, minimum_energy, percentages, iteration in stage_steps
            )
            tables.extend(rows)
            boundaries.extend(gaps)
            if panel is not None:
                panels.setdefault(iteration, []).append(panel)
            if count == 1 or count % 25 == 0 or count == len(run.chosen):
                print(f"{run.label} · {count}/{len(run.chosen)} · iteration {iteration}", flush=True)
    return pd.DataFrame(tables), pd.DataFrame(boundaries), panels


def write_results(dest, runs, tables, boundaries, panels, minimum_energy, percentages):
    endpoint = tables.loc[tables.iteration.eq(FINAL)].copy()
    summary = [
        "case", "origin", "max_gap_charge_percent", "radial_status", "radial_cut_um",
        "before_charge_pC", "charge_pC", "retained_charge_fraction",
        "before_mean_K_MeV", "mean_K_MeV", "before_rms_spread_MeV", "rms_spread_MeV",
        "before_relative_rms_spread", "relative_rms_spread",
    ]
    endpoint[summary].to_csv(dest / "final_radial_cut_summary.csv", index=False)
    values = ["charge_pC", "mean_K_MeV", "rms_spread_MeV", "relative_rms_spread"]
    comparison = endpoint.pivot(index=["max_gap_charge_percent", "origin"], columns="case", values=values)
    for key in values:
        comparison[(key, "refined minus reference")] = comparison[key][runs[1].label] - comparison[key][runs[0].label]
    comparison.sort_index(axis=1).to_csv(dest / "final_resolution_comparison.csv")

    for percent in percentages:
        suffix = f"{percent:g}".replace(".", "p")
        folder = dest / f"10_radial_cut_gap_{suffix}pct"
        phase_folder = folder / "02_Longitudinal_phase_space"
        phase_folder.mkdir(parents=True)
        subset = tables.loc[tables.max_gap_charge_percent.eq(percent)]
        subset.to_csv(folder / "radial_cut_beam_metrics.csv", index=False)
        cut_table = boundaries.loc[boundaries.max_gap_charge_percent.eq(percent)]
        cut_table.to_csv(folder / "radial_cut_evolution.csv", index=False)
        print(f"{percent:g}% · {cut_table.radial_status.eq('applied').sum()} radial cuts", flush=True)
        draw_evolution(folder, subset, minimum_energy, percent, runs[0].config)
        for iteration, samples in sorted(panels.items()):
            draw_phase(phase_folder, iteration, samples, minimum_energy, percent)
            draw_radial_map(folder, iteration, samples, minimum_energy, percent)
        draw_spectra(folder, FINAL, panels[FINAL], minimum_energy, percent)

    metadata = {
        "minimum_energy_MeV": minimum_energy,
        "gap_charge_percent": list(percentages),
        "radial_bin_um": RADIAL_BIN_UM,
        "gap_width_um": MIN_GAP_UM,
        "min_gap_start_um": NEAR_AXIS_UM,
        "min_inner_charge_fraction": MIN_INNER_FRACTION,
        "source": [run.source() for run in runs],
        "radial_sample": "combined forward N1+N2 in existing longitudinal window",
        "fallback": "report uncut metrics if the longitudinal window resolves without a radial gap",
    }
    (dest / "sources.json").write_text(json.dumps(metadata, indent=2, default=str) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, default="nm3-nt16")
    parser.add_argument("--scan-step", type=int, default=50)
    parser.add_argument("--min-energy", type=float, default=20.0)
    parser.add_argument("--gap-charge-percent", type=float, nargs="+", default=(0.1, 0.5, 1.0))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    percent = sorted(set(args.gap_charge_percent))
    if not np.isfinite(args.min_energy) or args.min_energy <= 0:
        parser.error("--min-energy must be finite and positive")
    if any(not 0 < value < 100 for value in percent):
        parser.error("--gap-charge-percent values must be between 0 and 100")

    try:
        runs = load_runs(args.case, args.scan_step, joined, reader)
        print(f"{len(runs[0].chosen)} matched snapshots per run through iteration {FINAL}.", flush=True)
        if args.dry_run:
            return
        tables, boundaries, panels = scan(runs, args.min_energy, percent)
        root = PROJECT / "results" / "02_comparisons" / "03_double_injection" / "convergence"
        root.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
        dest = root / f"radial_{args.case}_{stamp}"
        with TemporaryDirectory(prefix=".radial_", dir=root) as stage:
            result = Path(stage) / "results"
            result.mkdir()
            write_results(result, runs, tables, boundaries, panels, args.min_energy, percent)
            result.rename(dest)
        print(dest, flush=True)
    except (ImportError, KeyError, OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
