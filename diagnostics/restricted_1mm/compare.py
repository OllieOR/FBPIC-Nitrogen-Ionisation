#!/usr/bin/env python3
"""Compare the flat, midpoint and original restricted cases over 1 mm."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from core import band, fields, injection, laser, measurements, particles, plots
from core.bunch import figure_of_merit
from core.radial import low_charge_radial_gap
from figures import make_panel, render
from runs import CADENCE, FINAL, RESTART, read_runs, selected_series

PROJECT = Path(__file__).resolve().parents[2]
STAGES = {
    2000: "Before taper",
    2200: "Through taper",
    2400: "After taper",
    4000: "Early bunch development",
    6000: "Developed bunch and first-observation cohort",
    6900: "Around detached outer charge in the original run",
    8000: "Bunch evolution",
    10750: "Original short-run endpoint",
    14000: "Long-run evolution",
    17000: "Late evolution",
    FINAL: "Final common snapshot",
}
GAP_PERCENT = 0.1
MIN_ENERGY = 20.0
COHORT_STEP = 6000


def metrics(data, mask, radius, resolved):
    values = measurements.statistics(data, mask)
    if not resolved:
        values = dict.fromkeys(values, np.nan)
    charge = values["charge_pC"]
    compact = float(data["q"][mask & (radius <= 2)].sum()) if resolved else np.nan
    values.update(compact_charge_pC=compact, compact_fraction=compact / charge if charge > 0 else np.nan)
    return {**values, **figure_of_merit(values)}


def measure(run, data, frame):
    frame.bunch = cut = particles.detect_bunch(data, frame)
    radius = np.hypot(data["x"], data["y"])
    energetic = particles.bunch_selection(data, frame) & (data["K"] >= MIN_ENERGY)
    allowed = float(data["q"][energetic].sum()) * GAP_PERCENT / 100
    gap = low_charge_radial_gap(radius[energetic], data["q"][energetic], allowed) if cut.resolved else None
    low, high = gap or (np.nan, np.nan)
    limit = (low + high) / 2
    retained = energetic & (radius <= limit) if gap else energetic
    before = metrics(data, energetic, radius, cut.resolved)
    after = metrics(data, retained, radius, cut.resolved) if gap else before
    along = frame.laser_um - run.config["p_zmin"] * 1e6
    q_before = before["charge_pC"]
    row = dict(
        case=run.label, iteration=frame.iteration, time_ps=frame.time_ps, laser_z_um=frame.laser_um,
        distance_from_entrance_um=along,
        source_segment="fresh" if run.original is None else ("original" if frame.iteration < RESTART else "extension"),
        selection="xi_window_K20" if cut.resolved else "unresolved_xi",
        xi_status=cut.status, xi_rear_um=cut.low, xi_front_um=cut.high,
        xi_peak_um=cut.peak, xi_gap_relative_level=cut.gap_level,
        xi_rear_gap_low_um=cut.gap_low, xi_rear_gap_high_um=cut.gap_high,
        xi_front_gap_low_um=cut.front_gap_low, xi_front_gap_high_um=cut.front_gap_high,
        first_wake_status=frame.bucket_status, laser_peak_at_edge=frame.laser_peak_at_edge,
        minimum_K_MeV=MIN_ENERGY, max_gap_charge_percent=GAP_PERCENT,
        max_gap_charge_pC=allowed if cut.resolved else np.nan,
        radial_status=("applied" if gap else "no radial gap" if cut.resolved else "unresolved longitudinal window"),
        radial_gap_low_um=low, radial_gap_high_um=high, radial_cut_um=limit,
        gap_charge_pC=float(data["q"][energetic & (radius >= low) & (radius < high)].sum()) if gap else np.nan,
        retained_charge_fraction=after["charge_pC"] / q_before if q_before > 0 else np.nan,
        **{f"before_{key}": value for key, value in before.items()}, **after,
        **(band.band_metrics(data, retained) if cut.resolved else band.missing_metrics()),
    )
    # Perturb the longitudinal window while holding the nominal radial limit fixed.
    for name, rear, front in (("rear_minus", -.5, 0), ("rear_plus", .5, 0),
                              ("front_minus", 0, -.5), ("front_plus", 0, .5)):
        altered = particles.bunch_selection(data, frame, rear, front) & (data["K"] >= MIN_ENERGY)
        if gap:
            altered &= radius <= limit
        row[f"charge_{name}_0p5_pC"] = float(data["q"][altered].sum()) if cut.resolved else np.nan
    return row, energetic, retained, radius


def record_entry(frame, data, selected, seen, last, distance):
    """Report first saved ID observations under the energetic radial selection."""
    ids = data["id"]
    charge = np.nan
    censored = np.nan
    status = "measured"
    if not frame.bunch.resolved:
        return dict(laser_distance_um=distance, newly_qualified_pC=charge, censored_pC=censored,
                    status=frame.bunch.status), None
    picked = ids[selected] if ids is not None else None
    if picked is None or len(np.unique(picked)) != len(picked):
        status = "missing or duplicate selected nitrogen IDs"
        last_usable = None
    else:
        known = np.fromiter((int(i) in seen for i in picked), dtype=bool, count=len(picked))
        new = float(data["q"][selected][~known].sum())
        seen.update(map(int, picked[~known]))
        if last == frame.iteration - CADENCE:
            charge, censored = new, 0.
        else:
            status, censored = "no usable preceding snapshot", new
        last_usable = frame.iteration
    return dict(laser_distance_um=distance, newly_qualified_pC=charge, censored_pC=censored,
                status=status), last_usable


def scan(run, steps):
    beam, optical, observations = [], [], []
    panels, seed, seen, last = {}, None, set(), None
    print(f"{run.label} · {len(run.fields)} saved field snapshots", flush=True)
    with selected_series(run.fields) as series:
        for count, (iteration, path) in enumerate(run.fields.items(), 1):
            detail = iteration in steps
            frame = fields.read_frame(series, iteration, run.config, save_maps=detail)
            data = particles.nitrogen_snapshot(path, iteration)
            row, original, retained, radius = measure(run, data, frame)
            beam.append(row)
            optical.append(dict(case=run.label, distance_from_entrance_um=row["distance_from_entrance_um"],
                                **laser.laser_measure(series, frame, run.config)))
            obs, last = record_entry(frame, data, retained, seen, last, row["distance_from_entrance_um"])
            observations.append(dict(case=run.label, iteration=iteration, **obs))
            if detail:
                panels[iteration] = make_panel(frame, data, original, retained, radius, row)
            if iteration == COHORT_STEP and frame.bunch.resolved:
                seed_data = {key: value[retained] if value is not None else None for key, value in data.items()}
                seed = seed_data, frame
            if count == 1 or count % 25 == 0 or count == len(run.fields):
                print(f"  {count}/{len(run.fields)} · iteration {iteration:,}", flush=True)

    table = pd.DataFrame(beam)
    run.laser = pd.DataFrame(optical)
    run.laser["energy_fraction_of_first_saved"] = run.laser.optical_energy_mJ / run.laser.optical_energy_mJ.iloc[0]
    origin_dir = run.original or run.path
    cohort_status = "computed"
    origins, history = [], []
    if seed is None:
        cohort_status = "unresolved longitudinal window at iteration 6000"
    else:
        try:
            times = measurements.file_index(origin_dir / "particle_history/hdf5")
            positions = table.set_index("iteration").laser_z_um.to_dict()
            origins, history = injection.cohort(*seed, times, run.config["history_period"], positions)
            origins = pd.DataFrame(origins).assign(case=run.label)
            history = pd.DataFrame(history).assign(case=run.label)
        except (KeyError, OSError, ValueError) as error:
            cohort_status = str(error)
            print(f"  Cohort unavailable · {cohort_status}", flush=True)
    return table, panels, pd.DataFrame(observations), origins, history, cohort_status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=PROJECT)
    parser.add_argument("--dry-run", action="store_true", help="Check completion and snapshot coverage.")
    parser.add_argument("--iterations", nargs="+", type=int, metavar="ITERATION",
                        help="Override detailed stages. Iteration 19,950 is always included.")
    args = parser.parse_args()
    project = args.project.expanduser().resolve()
    selected = sorted(set(args.iterations or STAGES) | {FINAL})
    try:
        invalid = [i for i in selected if i < 0 or i > FINAL or i % CADENCE]
        if invalid:
            raise ValueError(f"Detailed iterations must be saved multiples of 50 up to 19,950: {invalid}.")
        runs = read_runs(project)
        print("Verified 400 matched field snapshots per run, through iteration 19,950.", flush=True)
        for i in selected:
            print(f"  {i:5,} · {STAGES.get(i, 'requested snapshot')}", flush=True)
        if args.dry_run:
            return 0
        results = [scan(run, selected) for run in runs]
        parent = project / "results/02_comparisons/02_restricted_injection"
        parent.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
        name = f"restricted_three_way_1mm_radial_{stamp}"
        with TemporaryDirectory(prefix=".restricted-three-", dir=parent) as work:
            stage = Path(work) / name
            stage.mkdir()
            render(stage, runs, results, {i: STAGES.get(i, "Requested snapshot") for i in selected})
            metadata = {
                "detailed_iterations": selected, "common_final_iteration": FINAL, "restart_iteration": RESTART,
                "minimum_kinetic_energy_MeV": MIN_ENERGY, "gap_charge_percent": GAP_PERCENT,
                "runs": {run.label: {"run": str(run.path), "original_run": str(run.original) if run.original else None,
                                     "parameters": run.config, "saved_iterations": list(run.fields),
                                     "cohort_status": result[-1]} for run, result in zip(runs, results, strict=True)},
            }
            (stage / "source.json").write_text(json.dumps(metadata, indent=2) + "\n")
            stage.rename(parent / name)
        print(f"Saved comparison: {parent / name}", flush=True)
        return 0
    except (FileNotFoundError, KeyError, OSError, ValueError) as error:
        parser.exit(1, f"Restricted 1 mm comparison: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
