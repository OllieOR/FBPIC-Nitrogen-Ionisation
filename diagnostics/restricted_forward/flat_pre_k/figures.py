"""Render forward-bunch diagnostics at matched snapshots."""

import json

import numpy as np
import pandas as pd
from scipy.constants import c

from . import plots, separatrix, band_plots
from .injection import CAPTURE_INTERVAL_STEPS
from .run import SEED, frame_record
from .particles import nitrogen_snapshot, bunch_selection

MARKER = ".leading-bunch-forward-figures"
SECTIONS = ("01_wake", "02_laser", "03_electrons", "04_injection", "05_separatrix")
COMPARISON_STAGES = {
    2000: "before_taper",
    2200: "within_taper",
    2400: "after_taper",
    4000: "mid_run",
    6000: "developed_beam",
    8000: "late_run",
}


def comparison_plan(flat, *others):
    for key in (
        "p_zmin",
        "ramp_length",
        "n_He",
        "n_N",
        "helium_level_start",
        "nitrogen_level_start",
        "a0",
        "w0",
        "tau",
        "lambda0",
        "z0",
        "z_foc",
        "theta_pol",
    ):
        if any(
            not np.isclose(flat.config[key], run.config[key], rtol=1e-10, atol=0.0)
            for run in others
        ):
            raise ValueError(f"The comparison requires the same {key} across the runs.")
    taper_keys = ("nitrogen_full_end", "nitrogen_taper_length")
    taper = tuple(flat.config[key] for key in taper_keys)
    for run in others:
        if "nitrogen_full_end" in run.config:
            if not np.allclose(
                [run.config[key] for key in taper_keys], taper, rtol=1e-10, atol=0.0
            ):
                raise ValueError("Restricted runs must use the same nitrogen taper interval.")
    distances = [
        run.snapshots.loc[~run.snapshots.laser_peak_at_edge, "distance_from_entrance_um"]
        for run in (flat, *others)
    ]
    if any(values.empty for values in distances):
        raise ValueError("At least one run has no resolved optical peak.")
    flat_z, *other_z = distances
    span = max(values.min() for values in distances), min(values.max() for values in distances)
    if not span[0] < span[1]:
        raise ValueError("The runs have no shared propagation range with a resolved optical peak.")
    # A nearby final frame can be paired across the end of the shared scalar range.
    half_cadence = 0.5 * c * flat.config["dt"] * flat.config["diag_period"] * 1e6
    common = flat_z[flat_z.between(span[0] - half_cadence, span[1] + half_cadence)]
    if common.empty:
        raise ValueError(
            "No flat pre-K snapshots can be matched within the common propagation range."
        )

    latest = int(common.idxmax())
    targets = [
        (it, stage)
        for it, stage in COMPARISON_STAGES.items()
        if it in common.index and it != latest
    ]
    targets.append((latest, "latest_common"))
    stages, phase = [], set()
    for i, (it, label) in enumerate(targets, 1):
        matches = tuple(int((values - common.at[it]).abs().idxmin()) for values in other_z)
        name = f"{i:02}_{label}"
        stages.append((name, (it, *matches)))
        if it in (2000, 6000, latest):
            phase.add(name)
    return stages, phase, span


def keyed_table(runs, attribute):
    tables = [getattr(run, attribute) for run in runs]
    return pd.concat(
        [table.assign(case=run.label) for table, run in zip(tables, runs)], ignore_index=True
    )


def render(runs, stages, phase_stages, out, span):
    wake_dir, laser_dir, beam_dir, injection_dir, sep_dir = (out / name for name in SECTIONS)
    for folder in (wake_dir, laser_dir, beam_dir, injection_dir, sep_dir):
        (folder / "data").mkdir(parents=True)

    wake_panels, pairs, contours, overlays = [], [], [], []
    phase = {run.label: [] for run in runs}
    snapshot_table = keyed_table(runs, "snapshots")
    snapshot_table.to_csv(wake_dir / "snapshots.csv", index=False)
    for name, iterations in stages:
        maps, models = [], []
        draw_separatrix = max(iterations) >= 2000
        for index, (run, it) in enumerate(zip(runs, iterations, strict=True), 1):
            panel = run.at(it)
            frame = panel.frame
            record = frame_record(frame, run.config)
            record.update(stage=name, case=run.label)
            pairs.append(record)
            maps.append((frame, run.label, run.config))
            if name in phase_stages:
                phase[run.label].append(panel)
            suffix = f"_{index}"
            np.savez_compressed(
                wake_dir / "data" / f"wake_{name}{suffix}.npz",
                xi_um=frame.xi,
                r_um=frame.r,
                density_m3=frame.ne,
                ez_GVm=frame.ez,
                ez_axis_GVm=frame.ez_axis,
            )
            if not draw_separatrix:
                continue
            model, status = separatrix.contours(frame)
            markers = panel.particles
            models.append((frame, model, status, markers, run.label))
            keys = {"stage": name, "case": run.label}
            contours.append(
                dict(
                    record,
                    separatrix_status=status,
                    reference_ne_m3=frame.density,
                    beta_ref=frame.beta,
                    rear_saddle_xi_um=model.get("rear"),
                    front_saddle_xi_um=model.get("front"),
                    island_left_xi_um=model.get("left"),
                    island_right_xi_um=model.get("right"),
                    particles_plotted=len(markers),
                )
            )
            overlays.extend(
                dict(
                    keys,
                    iteration=it,
                    rank=rank,
                    id="" if pid is None else str(pid),
                    row=row,
                    xi_um=xi,
                    uz=uz,
                )
                for rank, (pid, xi, uz, row) in enumerate(markers, 1)
            )
        wake_panels.append((name, maps))
        if models:
            separatrix.draw(models, sep_dir / f"separatrix_{name}.png", common_range=True)

    matches = pd.DataFrame(pairs)
    matches["distance_offset_from_flat_um"] = matches.distance_from_entrance_um - matches.groupby(
        "stage"
    ).distance_from_entrance_um.transform("first")
    matches.to_csv(wake_dir / "snapshot_pairs.csv", index=False)
    plots.wake_frames(wake_panels, wake_dir)
    sep_fields = [*snapshot_table.columns, "stage"]
    pd.DataFrame(
        contours,
        columns=[
            *sep_fields,
            "reference_ne_m3",
            "beta_ref",
            "rear_saddle_xi_um",
            "front_saddle_xi_um",
            "island_left_xi_um",
            "island_right_xi_um",
            "particles_plotted",
        ],
    ).to_csv(sep_dir / "data/snapshots.csv", index=False)
    pd.DataFrame(
        overlays, columns=["stage", "case", "iteration", "rank", "id", "row", "xi_um", "uz"]
    ).to_csv(sep_dir / "data/particles.csv", index=False)

    keyed_table(runs, "laser").to_csv(laser_dir / "data/laser_evolution.csv", index=False)
    beam = keyed_table(runs, "beam")
    beam.to_csv(beam_dir / "data/bunch_evolution.csv", index=False)
    beam[
        ["case", "iteration", "distance_from_entrance_um", "selection_status", "maximum_K_MeV"]
    ].to_csv(beam_dir / "data/maximum_energy.csv", index=False)
    selection_dir = out / "00_selection_check"
    (selection_dir / "data").mkdir(parents=True, exist_ok=True)
    keyed_table(runs, "sensitivity").to_csv(
        selection_dir / "data/rear_cut_sensitivity.csv", index=False
    )
    final_summary(runs, stages[-1][1]).to_csv(
        beam_dir / "data/final_figure_of_merit.csv", index=False
    )
    plots.laser_summary(runs, laser_dir, span)
    plots.electron_figures(runs, beam_dir, span)
    plots.cut_comparison(runs, selection_dir, span)
    populations = []
    for run, it in zip(runs, stages[-1][1], strict=True):
        frame = run.at(it).frame
        nitrogen = nitrogen_snapshot(run.files[it][0], it)
        selected = bunch_selection(nitrogen, frame)
        score = run.beam.loc[run.beam.iteration.eq(it)].iloc[0]
        populations.append((run.label, nitrogen["K"][selected], nitrogen["q"][selected], score))
    band_plots.write_all(
        {run.label: run.beam for run in runs}, runs[0].config, out / "06_energy_bands", populations
    )
    np.savez_compressed(beam_dir / "data/phase_space.npz", **plots.phase_space(phase, beam_dir))
    np.savez_compressed(
        beam_dir / "data/phase_space_all_radii.npz",
        **plots.phase_space(phase, beam_dir, all_radii=True),
    )

    keyed_table(runs, "density").to_csv(injection_dir / "data/input_density.csv", index=False)
    plots.paired_input_density(runs, injection_dir)
    raw, binned = [], []
    for run in runs:
        events, intervals = run.capture.intervals(run.snapshots)
        raw.append(events.assign(case=run.label))
        binned.append(intervals.assign(case=run.label))
    pd.concat(raw, ignore_index=True).to_csv(
        injection_dir / "data/first_bunch_entry_snapshots.csv", index=False
    )
    charge = pd.concat(binned, ignore_index=True)
    charge.to_csv(injection_dir / "data/first_bunch_entry_intervals.csv", index=False)
    plots.first_bunch_entry(
        charge,
        CAPTURE_INTERVAL_STEPS,
        runs[0].config,
        span,
        injection_dir / "04_First_bunch_entry_charge.png",
    )
    for index, run in enumerate(runs, 1):
        if run.cohort is None:
            continue
        origins, history = run.cohort
        suffix = f"_{index}"
        origins.to_csv(
            injection_dir / "data" / f"injection_first_observations{suffix}.csv", index=False
        )
        history.to_csv(injection_dir / "data" / f"injection_evolution{suffix}.csv", index=False)
        plots.cohort_figures(origins, history, SEED, run.label, injection_dir, run.config, suffix)

    write_source(runs, out, span)
    (out / MARKER).touch()


def final_summary(runs, iterations):
    columns = [
        "iteration",
        "distance_from_entrance_um",
        "selection_status",
        "min_uz",
        "charge_pC",
        "compact_charge_pC",
        "mean_K_MeV",
        "maximum_K_MeV",
        "rms_spread_MeV",
        "relative_rms_spread",
        "normalised_emittance_x_mm_mrad",
        "normalised_emittance_y_mm_mrad",
        "geometric_mean_normalised_emittance_mm_mrad",
        "effective_macroparticles",
        "F_mean_pC_MeV_per_mm_mrad",
        "F_band_pC",
        "F_band_center_MeV",
        "F_band_150_pC",
        "Q_K100_pC",
        "Q_K150_pC",
        "Q_fixed_150_200_pC",
        "F_band_fraction_of_leading",
        "F_band_effective_macroparticles",
    ]
    return pd.concat(
        [
            run.beam.loc[run.beam.iteration.eq(iteration), columns].assign(case=run.label)
            for run, iteration in zip(runs, iterations, strict=True)
        ],
        ignore_index=True,
    )


def write_source(runs, out, span):
    sources = dict(
        runs={run.label: run.source() for run in runs},
        shared_distance_um=span,
        missing_iterations={run.label: run.missing for run in runs if run.missing},
        bunch_selection={
            "species": "nitrogen_electrons",
            "min_uz": 1.0,
            "energy_floor_MeV": None,
            "window_seed_min_K_MeV": 20.0,
            "window_seed_max_r_um": 2.0,
        },
        figure_of_merit="Q * mean_K / (sqrt(epsilon_nx * epsilon_ny) * relative_rms_spread)",
    )
    sources["F_band"] = dict(
        window_width_MeV=20.0,
        minimum_band_energy_MeV=100.0,
        secondary_floor_MeV=150.0,
        moving_window=True,
        selection="existing forward leading nitrogen bunch, uz >= 1",
    )
    (out / "source.json").write_text(json.dumps(sources, indent=2) + "\n")
