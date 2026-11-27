"""Apply the four-way phase-space selection to the electron evolution plots."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil

import combine_square as combined
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from diagnostics.restricted_forward.flat_pre_k import plots
from diagnostics.restricted_forward.flat_pre_k.bunch import figure_of_merit
from diagnostics.result_layout import staged_results

ISOLATED = "isolated_high_momentum_K20"
REFERENCE = "xi_window_K20"
UNRESOLVED = "unresolved_xi"
METRICS = (
    ("01_Main_accelerated_charge.png", "Accelerated nitrogen charge",
     (("Total charge (pC)", "charge_pC", 1), ("Within 2 µm (pC)", "compact_charge_pC", 1))),
    ("03_Mean_kinetic_energy.png", "Mean kinetic energy",
     (("Mean energy (MeV)", "mean_K_MeV", 1),)),
    ("04_Relative_energy_spread.png", "Relative RMS energy spread",
     (("Relative RMS spread (%)", "relative_rms_spread", 100),)),
    ("05_Maximum_kinetic_energy.png", "Maximum kinetic energy",
     (("Maximum kinetic energy (MeV)", "maximum_K_MeV", 1),)),
    ("06_Compact_fraction.png", "Near-axis charge fraction",
     (("Charge within 2 µm (%)", "compact_fraction", 100),)),
    ("07_RMS_divergence.png", "RMS divergence",
     (("RMS angle x (mrad)", "rms_divergence_x_mrad", 1),
      ("RMS angle y (mrad)", "rms_divergence_y_mrad", 1))),
    ("08_Normalised_emittance.png", "Normalised emittance",
     (("Emittance x (mm·mrad)", "normalised_emittance_x_mm_mrad", 1),
      ("Emittance y (mm·mrad)", "normalised_emittance_y_mm_mrad", 1))),
    ("09_Figure_of_merit.png", "Mean-energy figure of merit",
     (("F (pC·MeV / mm·mrad)", "F_mean_pC_MeV_per_mm_mrad", 1),)),
)
QUALITY_COLUMNS = (
    "mean_K_MeV", "relative_rms_spread", "compact_fraction",
    "rms_divergence_x_mrad", "rms_divergence_y_mrad",
    "normalised_emittance_x_mm_mrad", "normalised_emittance_y_mm_mrad",
)
DATA_FILENAME = "phase_space_bunch_evolution.csv"
CORE_COLORS = ("#243b6b", "#937018", "#b31b62", "#424242")


def beam_metrics(particles, mask):
    values = combined.statistics(particles, mask)
    compact = np.hypot(particles["x"][mask], particles["y"][mask]) <= 2
    compact_q = particles["q"][mask][compact].sum()
    charge = values["charge_pC"]
    values["compact_charge_pC"] = compact_q
    values["compact_fraction"] = compact_q / charge if charge > 0 else np.nan
    return values


def measure(particles, frame, label, entrance_um):
    selection = combined.select(particles, frame)
    cut = selection.cut
    gap_low, gap_high = selection.gap or (np.nan, np.nan)
    base = dict(
        case=label, iteration=frame.iteration, time_ps=frame.time_ps,
        laser_z_um=frame.laser_um, distance_from_entrance_um=frame.laser_um - entrance_um,
        xi_status=cut.status, min_K_MeV=combined.ENERGY_MIN,
        xi_rear_um=cut.low, xi_front_um=cut.high, xi_peak_um=cut.peak,
        uz_gap_low=gap_low, uz_gap_high=gap_high,
    )
    scopes = [(REFERENCE if cut.resolved else UNRESOLVED, selection.energetic)]
    if cut.resolved and selection.gap:
        scopes.append((ISOLATED, selection.isolated))
    for kind, mask in scopes:
        values = beam_metrics(particles, mask)
        if kind == UNRESOLVED:
            values = dict.fromkeys(values, np.nan)
        threshold = selection.threshold if kind == ISOLATED else None
        yield dict(base, selection=kind, uz_threshold=threshold,
                   **values, **figure_of_merit(values))


def scan(label, config, paths):
    square = combined.square
    entrance_um = config["p_zmin"] * 1e6
    rows = []
    print(f"Reading {label} ({len(paths)} saved snapshots)", flush=True)
    with square.selected_series(paths) as series:
        for index, (iteration, path) in enumerate(paths.items(), 1):
            stamp = combined.file_stamp(path)
            try:
                frame = square.read_frame(series, iteration, config, save_maps=False)
                particles = square.nitrogen_snapshot(path, iteration)
                rows.extend(measure(particles, frame, label, entrance_um))
                del particles
                if combined.file_stamp(path) != stamp:
                    raise ValueError("The snapshot changed while it was being read.")
            except (OSError, KeyError, ValueError) as error:
                raise ValueError(f"{path}: cannot analyse snapshot: {error}") from error
            if index == 1 or index % 25 == 0 or index == len(paths):
                print(f"  {index}/{len(paths)} · iteration {iteration}", flush=True)
    return pd.DataFrame.from_records(rows)


def draw_metrics(folder, tables, config, span, *, title_note="", minimum_energy=combined.ENERGY_MIN,
                 radial_tables=None):
    colors = [color for color, _ in plots.CASE_STYLES]
    legend = [Line2D([], [], color=color, ls="--", lw=2, label=label)
              for label, color in zip(tables, colors, strict=True)]
    series = []
    for (label, table), color, core_color in zip(tables.items(), colors, CORE_COLORS, strict=True):
        table = table.set_index("iteration")
        table.loc[~table.effective_macroparticles.ge(combined.MIN_EFFECTIVE_COUNT),
                  list(QUALITY_COLUMNS)] = np.nan
        reference = table.loc[table.selection.ne(ISOLATED)]
        # Put NaNs at snapshots with no resolved core so gaps stay visible.
        core = table.loc[table.selection.eq(ISOLATED)].reindex(reference.index)
        radial_series = ()
        if radial_tables is not None:
            radial = radial_tables[label].set_index("iteration")
            radial = radial.loc[radial.radial_cut_um.notna()].copy()
            radial.loc[~radial.effective_macroparticles.ge(combined.MIN_EFFECTIVE_COUNT),
                       list(QUALITY_COLUMNS)] = np.nan
            radial_series = tuple(radial.loc[radial.selection.eq(scope)].reindex(reference.index)
                                  for scope in (REFERENCE, ISOLATED))
        series.append((reference, core, color, core_color, radial_series))
        if core.selection.eq(ISOLATED).any():
            legend.append(Line2D([], [], color=core_color, lw=2.2,
                                 label=f"{label} · isolated core"))
    if radial_tables is not None:
        for index, style, label in (
            (0, "-", "Radially separated bunch"),
            (1, ":", "Isolated core with radial cut"),
        ):
            if any(group[-1][index].radial_cut_um.notna().any() for group in series):
                legend.append(Line2D([], [], color=".28", ls=style, lw=1.8, label=label))

    for name, title, panels in METRICS:
        fig, axes = plots.summary_axes([panel[0] for panel in panels], "",
                                      "Distance from plasma entrance (µm)")
        fig.suptitle(f"{title} · forward nitrogen, K ≥ {minimum_energy:g} MeV{title_note}",
                     y=.986, fontsize=14)
        fig.get_layout_engine().set(rect=(0, 0, 1, .86))
        for ax, (_, column, scale) in zip(axes, panels, strict=True):
            for reference, core, color, core_color, radial_series in series:
                distance = reference.distance_from_entrance_um
                ax.plot(distance, reference[column] * scale, color=color,
                        ls="--", lw=1.55, marker=".", markersize=3)
                if core[column].notna().any():
                    ax.plot(distance, core[column] * scale, color=core_color,
                            lw=2.0, marker=".", markersize=3, zorder=4)
                for filtered, cut_color, style in zip(radial_series, (color, core_color), ("-", ":")):
                    if filtered[column].notna().any():
                        ax.plot(distance, filtered[column] * scale, color=cut_color, ls=style,
                                lw=1.8, marker=".", markersize=3, zorder=5 if style == ":" else 3.5)
            plots.taper(ax, config, offset=config["p_zmin"] * 1e6)
            if span is not None:
                ax.set_xlim(*span)
            if name.startswith("06_"):
                ax.set_ylim(-3., 105.)
            if name.startswith("09_") and any(table[column].gt(0).any() for table in tables.values()):
                ax.set_yscale("log")
        fig.legend(handles=legend, loc="upper center", bbox_to_anchor=(.5, .942),
                   frameon=False, ncol=3 if len(legend) <= 6 else 4, fontsize=8.5)
        plots.finish(fig, folder / name)


def write_results(output, tables, config, span, *, replot=False):
    with staged_results(output) as stage:
        old = output / "03_electrons"
        folder = stage / "03_electrons"
        folder.mkdir()
        data = folder / "data"
        data.mkdir()
        if old.is_dir():
            plot_names = {item[0] for item in METRICS}

            def exclude(source, entries):
                source = Path(source)
                if source == old:
                    return plot_names.intersection(entries)
                if source == old / "data" and not replot:
                    return {DATA_FILENAME}.intersection(entries)
                return ()

            shutil.copytree(old, folder, dirs_exist_ok=True, symlinks=True, ignore=exclude)
        if not replot:
            records = [row for table in tables.values() for row in table.to_dict("records")]
            pd.DataFrame.from_records(records).to_csv(data / DATA_FILENAME, index=False, na_rep="")
        draw_metrics(folder, tables, config, span)


def saved_tables(path, inputs):
    data = pd.read_csv(path)
    if set(data.case) != {label for label, _, _, _ in inputs}:
        raise ValueError("The saved electron data do not match the four runs. Rerun without --replot.")
    tables = {}
    for label, _, _, steps in inputs:
        table = data.loc[data.case.eq(label)].sort_values("iteration")
        reference = table.loc[table.selection.isin((REFERENCE, UNRESOLVED)), "iteration"]
        isolated = table.loc[table.selection.eq(ISOLATED), "iteration"]
        if reference.tolist() != steps or isolated.duplicated().any() or not isolated.isin(reference).all():
            raise ValueError(f"Saved electron data for {label} lack the complete reference series. "
                             "Rerun without --replot.")
        tables[label] = table
    return tables


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    square = combined.square
    parser.add_argument("--project", type=Path, default=square.PROJECT)
    parser.add_argument("--replot", action="store_true",
                        help="Use the saved reference and isolated-core data without reopening snapshots.")
    args = parser.parse_args(argv)
    project = args.project.expanduser().resolve()
    result_root = project / "results"
    parent = result_root / "02_comparisons"
    output = parent / "02_restricted_injection" / combined.RESULT_NAME
    if not output.exists() and (parent / combined.RESULT_NAME).is_dir():
        output = parent / combined.RESULT_NAME
    cases = (*square.CASES.values(), square.UNRESTRICTED)

    try:
        if any(path.is_symlink() for path in (
            output, output / "03_electrons", output / "03_electrons/data"
        )):
            raise ValueError(f"Symbolic link in the results destination: {output}")
        descriptor = os.open(result_root, os.O_RDONLY)
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            source = json.loads((output / "source.json").read_text())
            inputs = []
            for label, default_dir, profile in cases:
                run = source["runs"][label]
                path = Path(run["run"]).expanduser()
                if not path.is_dir():
                    path = project / "runs" / default_dir
                config = square.run_config(path, profile)
                steps = sorted(set(run["saved_iterations"]))
                if not steps:
                    raise ValueError(f"No saved iterations recorded for {label}.")
                inputs.append((label, config, path, steps))
            if args.replot:
                tables = saved_tables(output / "03_electrons" / "data" / DATA_FILENAME, inputs)
            else:
                files = {label: {step: square.snapshot_path(path, step) for step in steps}
                         for label, _, path, steps in inputs}
                tables = {label: scan(label, config, files[label])
                          for label, config, _, _ in inputs}
            write_results(output, tables, inputs[0][1], source.get("shared_distance_um"),
                          replot=args.replot)
        finally:
            os.close(descriptor)
    except BlockingIOError:
        parser.exit(1, f"Another diagnostics job is writing to {result_root}.\n")
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")
    count = sum(int(table.selection.eq(ISOLATED).sum()) for table in tables.values())
    print(f"Updated electron figures in {output / '03_electrons'}", flush=True)
    total = sum(table.iteration.nunique() for table in tables.values())
    print(f"Isolated a momentum population in {count}/{total} snapshots.",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
