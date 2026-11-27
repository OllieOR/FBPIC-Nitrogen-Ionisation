#!/usr/bin/env python3
"""Add the missing peak optical field figures to the nitrogen ionisation results."""

import argparse
import csv
import importlib
import json
import math
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

REFERENCE = Path(__file__).resolve().parent / "reference"
FIGURE = "03_Laser_peak_field.png"
TABLE = "peak_laser_field.csv"
AMPLITUDE = "a_E_input_frequency"
DISTANCE = "distance_from_entrance_um"
FIELDS = ("case", "iteration", "time_ps", DISTANCE, AMPLITUDE, "boundary_flag")
STYLES = {
    "Ionisation": ("#1f77b4", "-"),
    "Restricted": ("#d55e00", "--"),
    "R8": ("#d55e00", "--"),
    "Unrestricted ionisation": ("#744b8e", ":"),
    "Flat pre-K": ("#28688c", "-"),
    "Mid pre-K": ("#b65839", "--"),
    "Original restricted": ("#197c73", "-."),
}


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def is_flagged(row):
    return str(row.get("boundary_flag", "")).lower() in {"true", "1"}


def plot_rows(rows, label=None):
    records = []
    keys = set()
    for row in rows:
        case = label or row.get("case") or "Ionisation"
        step = int(row["iteration"])
        if (case, step) in keys:
            raise ValueError(f"{case}: duplicate iteration {step}")
        keys.add((case, step))
        distance = (
            row.get(DISTANCE) or row.get("laser_position_from_entrance_um") or row["laser_z_um"]
        )
        value = float(row[AMPLITUDE])
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{case}: invalid peak field at iteration {step}")
        records.append(
            dict(
                case=case,
                iteration=step,
                time_ps=float(row["time_ps"]),
                distance_from_entrance_um=float(distance),
                a_E_input_frequency=value,
                boundary_flag=is_flagged(row),
            )
        )
    if not records:
        raise ValueError("The peak-field table contains no snapshots.")
    return sorted(records, key=lambda row: row["iteration"])


def project_laser(project, case):
    local = project / "diagnostics/ionisation/reference_data" / case / "laser.csv"
    return local if local.is_file() else REFERENCE / f"{case}.csv"


def use_native_laser(project):
    for folder in ("diagnostics/restricted", "Flat_PreK_Diagnostics", "diagnostics/extended"):
        source = project / folder
        if (source / "flat_pre_k/laser.py").is_file():
            sys.path.insert(0, str(source))
            return importlib.import_module("flat_pre_k.laser").laser_measure
    raise FileNotFoundError("The project's flat_pre_k laser diagnostic is missing.")


def locate_r8(project, explicit):
    if explicit is not None:
        return explicit.expanduser().resolve()
    relative = "downramp_comparison/R8"
    patterns = (relative, f"*/{relative}", f"*/*/{relative}")
    candidates = sorted(
        {
            path.resolve()
            for pattern in patterns
            for path in project.parent.glob(pattern)
            if (path / "run_config.json").is_file()
            and any(item.suffix in {".h5", ".hdf5"} for item in (path / "diags/hdf5").glob("*"))
        }
    )
    if len(candidates) == 1:
        return candidates[0]
    if candidates:
        raise ValueError(
            "Several R8 runs were found. Supply --r8-run with the intended run directory."
        )
    raise FileNotFoundError(
        "R8 fields were not found. Supply --r8-run pointing to the R8 run with diags/hdf5."
    )


def r8_peak_rows(project, explicit):
    positions = read_rows(REFERENCE / "r8_positions.csv")
    run = locate_r8(project, explicit)
    folder = run / "diags/hdf5"
    if not any(folder.glob("*.h5")) and not any(folder.glob("*.hdf5")):
        raise FileNotFoundError(f"No R8 field diagnostics under {folder}")
    config = json.loads((run / "run_config.json").read_text(encoding="utf-8"))
    config = config.get("parameters", config)
    expected = json.loads((REFERENCE / "r8_config.json").read_text(encoding="utf-8"))
    for key in (
        "Nz",
        "Nr",
        "Nm",
        "dt",
        "lambda0",
        "theta_pol",
        "a0",
        "w0",
        "tau",
        "ramp_start",
        "downramp_start",
        "downramp_length",
        "n_e",
        "lower_density_factor",
        "p_nz",
        "p_nr",
        "p_nt",
        "random_seed",
    ):
        if config.get(key) != expected[key]:
            raise ValueError(f"{run}: {key} differs from the R8 comparison run")

    from openpmd_viewer import OpenPMDTimeSeries

    measure = use_native_laser(project)
    series = OpenPMDTimeSeries(str(folder), check_all_files=False, backend="h5py")
    times = dict(zip(series.iterations, series.t, strict=True))
    missing = sorted({int(row["iteration"]) for row in positions}.difference(times))
    if missing:
        raise ValueError(
            f"R8 is missing {len(missing)} comparison snapshots, first at iteration {missing[0]}"
        )
    records = []
    entrance = float(config["ramp_start"]) * 1e6
    for index, row in enumerate(positions, 1):
        step = int(row["iteration"])
        time_ps = float(row["time_ps"])
        if not math.isclose(times[step] * 1e12, time_ps, rel_tol=1e-8, abs_tol=1e-9):
            raise ValueError(f"R8 iteration {step} has a different saved time from the comparison.")
        if index == 1 or index % 25 == 0 or index == len(positions):
            print(f"  R8 optical fields: {index}/{len(positions)} snapshots", flush=True)
        distance = float(row["laser_position_from_entrance_um"])
        frame = SimpleNamespace(
            iteration=step, time_ps=time_ps, laser_um=distance + entrance, laser_peak_at_edge=False
        )
        measured = measure(series, frame, config)
        records.append(
            dict(
                case="R8",
                iteration=step,
                time_ps=time_ps,
                distance_from_entrance_um=distance,
                a_E_input_frequency=measured[AMPLITUDE],
                boundary_flag=is_flagged(row) or measured["boundary_flag"],
            )
        )
    return plot_rows(records)


def series_for(project, laser, explicit):
    for path in (
        laser / "data" / TABLE,
        laser / "data/laser_evolution.csv",
        laser / "laser_evolution.csv",
        laser / "data/laser.csv",
        laser / "laser.csv",
    ):
        if path.is_file():
            rows = read_rows(path)
            if rows and AMPLITUDE in rows[0]:
                return plot_rows(rows)

    name = laser.parent.name
    if name == "ionisation_baseline":
        return plot_rows(read_rows(project_laser(project, "ionisation")), "Ionisation")
    if name.startswith("ionisation_vs_restricted"):
        return [
            *plot_rows(read_rows(project_laser(project, "ionisation")), "Ionisation"),
            *plot_rows(read_rows(project_laser(project, "restricted")), "Restricted"),
        ]
    if name == "ionisation_vs_r8":
        return [
            *plot_rows(read_rows(project_laser(project, "ionisation")), "Ionisation"),
            *r8_peak_rows(project, explicit),
        ]
    raise ValueError("No saved peak-field series was found in this laser analysis folder.")


def draw(rows, folder, figures, shade_taper):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    traces = {}
    for row in rows:
        traces.setdefault(row["case"], []).append(row)
    if any(not any(not row["boundary_flag"] for row in trace) for trace in traces.values()):
        raise ValueError("Every snapshot is flagged for at least one run.")
    style = {
        "font.size": 12,
        "axes.labelsize": 13,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "legend.fontsize": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelcolor": "#182433",
        "text.color": "#182433",
        "axes.edgecolor": "#6d7785",
    }
    with plt.rc_context(style):
        fig, ax = plt.subplots(figsize=(8.8, 4.9), layout="constrained")
        ax.set(
            title="Peak laser field",
            xlabel="Laser position from plasma entrance (µm)",
            ylabel=r"Peak field $a_E$",
        )
        ax.title.set_fontsize(14)
        ax.grid(axis="y", alpha=0.16)
        ax.set_axisbelow(True)
        if shade_taper:
            ax.axvspan(100, 110, color="#e3b255", alpha=0.25, linewidth=0, zorder=0)
        for case, trace in traces.items():
            color, ls = STYLES.get(case, (None, "-"))
            ax.plot(
                [row[DISTANCE] for row in trace],
                [math.nan if row["boundary_flag"] else row[AMPLITUDE] for row in trace],
                color=color,
                ls=ls,
                lw=1.9,
                label=case,
            )
        ax.set_xlim(left=0)
        if len(traces) > 1:
            ax.legend(loc="best", frameon=False)
        try:
            data = folder / "data"
            data.mkdir(exist_ok=True)
            with TemporaryDirectory(prefix=".peak-field-", dir=folder) as temp:
                stage = Path(temp)
                with (stage / TABLE).open("w", encoding="utf-8", newline="") as handle:
                    writer = csv.DictWriter(handle, fieldnames=FIELDS)
                    writer.writeheader()
                    writer.writerows(rows)
                fig.savefig(stage / FIGURE, dpi=190)
                (stage / TABLE).replace(data / TABLE)
                (stage / FIGURE).replace(figures / FIGURE)
        finally:
            plt.close(fig)


def add_plots(project, explicit):
    results = project / "results"
    if not results.is_dir():
        raise FileNotFoundError(f"Could not find the ionisation results at {results}")
    folders = sorted(
        folder
        for group in ("01_individual", "02_comparisons")
        for folder in (results / group).glob("*/*/02_laser")
        if folder.is_dir()
    )
    if not folders:
        raise FileNotFoundError(f"No 02_laser folders were found under {results}")
    skipped, failed = 0, []
    for folder in folders:
        figures = folder / "figures" if (folder / "figures").is_dir() else folder
        if any((root / FIGURE).is_file() for root in (folder, figures)):
            skipped += 1
            continue
        try:
            rows = series_for(project, folder, explicit)
            shade = "restricted" in folder.parent.name or "pre_k" in folder.parent.name
            draw(rows, folder, figures, shade)
        except (OSError, ValueError, KeyError, ImportError) as error:
            failed.append((folder, error))
        else:
            print(f"Added {figures.relative_to(project) / FIGURE}")
    print(f"Kept {skipped} existing peak-field plot(s).")
    for folder, error in failed:
        print(f"{folder.relative_to(project)}: {error}", file=sys.stderr)
    return bool(failed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument(
        "--r8-run", type=Path, help="R8 run directory with run_config.json and diags/hdf5"
    )
    args = parser.parse_args()
    try:
        return int(add_plots(args.project.expanduser().resolve(), args.r8_run))
    except OSError as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
