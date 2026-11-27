"""Render the numbered figure sets at individual and matched snapshots."""

import json

import numpy as np
import pandas as pd
from scipy.constants import c

from . import plots, separatrix
from .injection import CAPTURE_CUTS_MEV, CAPTURE_INTERVAL_STEPS
from .run import SEED, frame_record

MARKER = ".flat-pre-k-figures"
SECTIONS = ("01_wake", "02_laser", "03_electrons", "04_injection", "05_separatrix")
COMPARISON_STAGES = {
    2000: "before_taper",
    2200: "within_taper",
    2400: "after_taper",
    4000: "mid_run",
    6000: "developed_beam",
    8000: "late_run",
}


def standalone_plan(run):
    stages = [(f"{it:05}", (it,)) for it in run.wake_steps]
    phase = {f"{it:05}" for it in run.phase_steps}
    return stages, phase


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
    if len(runs) == 1:
        return tables[0]
    return pd.concat(
        [table.assign(case=run.label) for table, run in zip(tables, runs)], ignore_index=True
    )


def render(runs, stages, phase_stages, out, span=None, track_peak=False):
    paired = len(runs) > 1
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
            if paired:
                record.update(stage=name, case=run.label)
                pairs.append(record)
            maps.append((frame, run.label, run.config))
            if name in phase_stages:
                phase[run.label].append(panel)
            suffix = f"_{index}" if paired else ""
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
            keys = {"stage": name, "case": run.label} if paired else {}
            contours.append(
                dict(
                    record,
                    status=status,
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
            separatrix.draw(models, sep_dir / f"separatrix_{name}.png", common_range=paired)

    if paired:
        matches = pd.DataFrame(pairs)
        matches["distance_offset_from_flat_um"] = (
            matches.distance_from_entrance_um
            - matches.groupby("stage").distance_from_entrance_um.transform("first")
        )
        matches.to_csv(wake_dir / "snapshot_pairs.csv", index=False)
    plots.wake_frames(wake_panels, wake_dir)
    sep_fields = list(snapshot_table.columns) + (["stage"] if paired else [])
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
        overlays,
        columns=[
            *(("stage", "case") if paired else ()),
            "iteration",
            "rank",
            "id",
            "row",
            "xi_um",
            "uz",
        ],
    ).to_csv(sep_dir / "data/particles.csv", index=False)

    keyed_table(runs, "laser").to_csv(laser_dir / "data/laser_evolution.csv", index=False)
    keyed_table(runs, "beam").to_csv(beam_dir / "data/bunch_evolution.csv", index=False)
    keyed_table(runs, "maxima").to_csv(beam_dir / "data/maximum_energy.csv", index=False)
    selection_dir = out / "00_selection_check"
    (selection_dir / "data").mkdir(parents=True, exist_ok=True)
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
    np.savez_compressed(beam_dir / "data/phase_space.npz", **plots.phase_space(phase, beam_dir))
    np.savez_compressed(
        beam_dir / "data/phase_space_all_radii.npz",
        **plots.phase_space(phase, beam_dir, all_radii=True),
    )

    keyed_table(runs, "density").to_csv(injection_dir / "data/input_density.csv", index=False)
    if paired:
        plots.paired_input_density(runs, injection_dir)
        raw, binned = [], []
        for run in runs:
            events, intervals = run.capture.intervals(run.snapshots)
            raw.append(events.assign(case=run.label))
            binned.append(intervals.assign(case=run.label))
        pd.concat(raw, ignore_index=True).to_csv(
            injection_dir / "data/first_bucket_injected_charge_snapshots.csv", index=False
        )
        charge = pd.concat(binned, ignore_index=True)
        charge.to_csv(
            injection_dir / "data/first_bucket_injected_charge_intervals.csv", index=False
        )
        plots.first_bucket_injected_charge(
            charge,
            CAPTURE_CUTS_MEV,
            CAPTURE_INTERVAL_STEPS,
            runs[0].config,
            span,
            injection_dir / "04_First_bucket_injected_charge.png",
        )
    else:
        plots.input_density(runs[0].density, injection_dir, runs[0].config)
    for index, run in enumerate(runs, 1):
        if run.cohort is None:
            continue
        origins, history = run.cohort
        suffix = f"_{index}" if paired else ""
        origins.to_csv(
            injection_dir / "data" / f"injection_first_observations{suffix}.csv", index=False
        )
        history.to_csv(injection_dir / "data" / f"injection_evolution{suffix}.csv", index=False)
        plots.cohort_figures(origins, history, SEED, run.label, injection_dir, run.config, suffix)

    track_status = ""
    if track_peak:
        from .tracking import render_track

        track_status = render_track(runs[0], wake_panels, out / "08_particle_tracking")
    write_guide(runs, out, span, track_status)
    (out / MARKER).touch()


def final_summary(runs, iterations):
    columns = [
        "iteration",
        "distance_from_entrance_um",
        "selection_status",
        "charge_pC",
        "maximum_K_MeV",
        "rms_spread_MeV",
        "delta_E_over_E_peak",
        "normalised_emittance_x_mm_mrad",
        "normalised_emittance_y_mm_mrad",
        "effective_macroparticles",
        "F_pC_MeV_per_mm_mrad",
    ]
    return pd.concat(
        [
            run.beam.loc[
                run.beam.selection.eq("beam") & run.beam.iteration.eq(iteration), columns
            ].assign(case=run.label)
            for run, iteration in zip(runs, iterations, strict=True)
        ],
        ignore_index=True,
    )


def write_guide(runs, out, span, track_status):
    lines = ["# " + " vs ".join(run.label for run in runs)]
    for run in runs:
        status = f"{run.label} has {len(run.files)} saved field snapshots through iteration {run.latest:,}."
        if run.missing:
            status += f" Partial output. {len(run.missing)} regular snapshots are missing through {run.expected:,}."
        lines.extend([status, f"{run.label} cohort. {run.cohort_status}"])
    if span is not None:
        lines.append(
            f"The shared propagation range is {span[0]:.2f}–{span[1]:.2f} µm. "
            "Wake and phase-space snapshots use the closest measured optical peak. "
            "See the matched iterations and offsets in `01_wake/snapshot_pairs.csv`."
        )
        if any("nitrogen_full_end" not in run.config for run in runs):
            lines.append(
                "The shaded 100–110 µm interval on comparison curves marks the nitrogen taper "
                "in the three restricted runs. The unrestricted run has continuous nitrogen."
            )
        lines.append(
            "`04_injection/04_First_bucket_injected_charge.png` counts each species and particle ID "
            "at its first saved observation inside the first wake bucket with `u_z ≥ 1` and `K ≥ 5 MeV`. "
            "Each point sums four 50-step snapshots, and its x coordinate is the laser position at the "
            "end of the 200-step interval. The plot extends past the taper and the last nonzero measurement. "
            "Intervals with incomplete coverage are gaps. The CSVs include "
            "a 20 MeV sensitivity cut, censored charge, and snapshot quality flags. The measured position "
            "can lag capture and ionisation, and the cut does not establish long-term trapping."
        )
    if track_status:
        lines.append(track_status)
    (out / "selection.md").write_text("\n\n".join(lines) + "\n")
    if len(runs) == 1:
        sources = runs[0].source()
    else:
        sources = dict(
            runs={run.label: run.source() for run in runs},
            shared_distance_um=span,
            missing_iterations={run.label: run.missing for run in runs if run.missing},
        )
    (out / "source.json").write_text(json.dumps(sources, indent=2) + "\n")
