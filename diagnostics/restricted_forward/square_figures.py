"""Draw square four-run figures from saved FBPIC snapshots."""

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
import json
from math import lcm
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from diagnostics.restricted_forward.flat_pre_k.cli import CASES, UNRESTRICTED
from diagnostics.restricted_forward.flat_pre_k.fields import XI_LABEL, profile, read_frame
from diagnostics.restricted_forward.flat_pre_k.measurements import edges
from diagnostics.restricted_forward.flat_pre_k.particles import detect_bunch, marker_points, nitrogen_snapshot
from diagnostics.restricted_forward.flat_pre_k import separatrix
from openpmd_viewer import OpenPMDTimeSeries

PHASE_STEPS = (2000, 4000, 6000, 8000)
WAKE_STEPS = (2000, 2200, 2400, 4000, 6000, 8000)
XI_EDGES = np.linspace(-28, 4, 181)
FIELD_COLOUR = "#16758e"


@dataclass
class Snapshot:
    label: str
    config: dict
    frame: object
    accel: tuple | None
    model: dict
    status: str
    markers: list
    phase: tuple | None


def run_config(path, expected_profile):
    source = path / "run_config.json"
    record = json.loads(source.read_text())
    config = record.get("parameters", record)
    if config.get("profile_name") != expected_profile:
        raise ValueError(f"{source}: expected profile {expected_profile!r}.")
    return config


def snapshot_path(run, iteration):
    folder = run / "diags/hdf5"
    for extension in (".h5", ".hdf5"):
        path = folder / f"data{iteration:08d}{extension}"
        if path.is_file():
            return path.resolve()
    raise FileNotFoundError(f"Iteration {iteration} is missing from {folder}. "
                            "If this is an active run, wait for that snapshot to finish saving.")


@contextmanager
def selected_series(paths):
    # The viewer sees only the requested files, so it never scans snapshots
    # that the running simulation might be in the middle of creating.
    with TemporaryDirectory(prefix="lwfa-square-read-") as folder:
        for path in paths.values():
            (Path(folder) / path.name).symlink_to(path)
        yield OpenPMDTimeSeries(folder, check_all_files=False, backend="h5py")


def accelerating_interval(frame):
    if frame.bucket is None:
        return None
    x, field = frame.xi, frame.ez_axis
    indices = np.flatnonzero((x >= frame.bucket[0]) & (x <= frame.bucket[1]))
    if not len(indices):
        return None
    peak = indices[np.argmin(field[indices])]
    before = np.flatnonzero(field[:peak] >= 0)
    after = np.flatnonzero(field[peak + 1:] >= 0)
    if field[peak] >= 0 or not len(before) or not len(after):
        return None

    def crossing(i, j):
        return x[i] - field[i] * (x[j] - x[i]) / (field[j] - field[i])

    i, j = before[-1], peak + 1 + after[0]
    return crossing(i, i + 1), crossing(j - 1, j), x[peak]


def charge_histograms(particles, frame):
    xi = particles["z"] - frame.laser_um
    uz = particles["uz"]
    q = particles["q"]
    forward = (uz >= 1) & (q > 0) & (xi >= XI_EDGES[0]) & (xi <= XI_EDGES[-1])
    radius = np.hypot(particles["x"], particles["y"])
    momentum_edges = np.arange(1., 3. + np.ceil(uz[forward].max(initial=1.)))
    histograms = []
    for select in (forward & (radius <= 2), forward):
        hist, _, _ = np.histogram2d(xi[select], uz[select], bins=(XI_EDGES, momentum_edges),
                                   weights=q[select])
        histograms.append(hist.T)
    return momentum_edges, *histograms


def read_case(label, run, config, paths, phase_steps):
    snapshots = {}
    print(f"Reading {label} from {run}", flush=True)
    with selected_series(paths) as series:
        for iteration, path in paths.items():
            print(f"  {iteration}: {path.name}", flush=True)
            try:
                frame = read_frame(series, iteration, config, save_maps=True)
                if frame.laser_peak_at_edge:
                    raise ValueError("The laser peak is at the saved mesh edge.")
                particles = nitrogen_snapshot(path, iteration)
                frame.bunch = detect_bunch(particles, frame)
                model, status = separatrix.contours(frame)
            except (OSError, KeyError, ValueError) as error:
                raise ValueError(f"{path}: cannot read a complete snapshot: {error}") from error
            phase = charge_histograms(particles, frame) if iteration in phase_steps else None
            snapshots[iteration] = Snapshot(label, config, frame, accelerating_interval(frame),
                                            model, status, marker_points(particles, frame), phase)
    return snapshots


def square(title, ylabel, *, sharey=True):
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 8.7), sharex=True, sharey=sharey,
                             layout="constrained")
    fig.suptitle(title, fontsize=15)
    fig.supxlabel(XI_LABEL)
    fig.supylabel(ylabel)
    return fig, axes.ravel()


def heading(snapshot):
    distance = snapshot.frame.laser_um - snapshot.config["p_zmin"] * 1e6
    return f"{snapshot.label} · {distance:.1f} µm"


def save(fig, path):
    fig.savefig(path, dpi=220)
    plt.close(fig)


def wake_grid(rows, step, kind, folder, limits):
    xlim, density_max, field_max, trace_max = limits
    title, unit = {
        "density": ("Electron density", "Electron density (10²⁴ m⁻³)"),
        "electric_field": ("Longitudinal electric field", "Mode-0 E_z (GV/m)"),
        "on_axis_field": ("On-axis longitudinal field", "On-axis E_z (GV/m)"),
    }[kind]
    line_plot = kind == "on_axis_field"
    fig, axes = square(f"{title} · iteration {step}", unit if line_plot else "Transverse position (µm)")
    for ax, snapshot in zip(axes, rows, strict=True):
        f = snapshot.frame
        if line_plot:
            ax.plot(f.xi, f.ez_axis, color="#28688c")
            ax.axhline(0, color=".65", lw=.8)
            ax.set_ylim(-trace_max, trace_max)
        else:
            density = kind == "density"
            values = f.ne / 1e24 if density else f.ez
            vmin, vmax = (0, density_max) if density else (-field_max, field_max)
            image = ax.pcolormesh(edges(f.xi), edges(f.r), values, vmin=vmin, vmax=vmax,
                                  cmap="viridis" if density else "RdBu_r")
            ax.set_ylim(-12, 12)
        ax.axvline(0, ls=":", color=".52", lw=.9)
        if f.bucket is not None:
            for boundary in f.bucket:
                ax.axvline(boundary, ls="--", color=".52", lw=.8)
        if "nitrogen_full_end" in snapshot.config:
            start = snapshot.config["nitrogen_full_end"] * 1e6 - f.laser_um
            width = snapshot.config["nitrogen_taper_length"] * 1e6
            ax.axvspan(start, start + width, color="#d29a32", alpha=.18, lw=0)
        ax.set(xlim=xlim, title=heading(snapshot))
    if not line_plot:
        fig.colorbar(image, ax=list(axes), label=unit, extend="max" if kind == "density" else "both")
    save(fig, folder / f"{kind}_{step:05d}.png")


def phase_grid(rows, step, index, norm, folder):
    near_axis = index == 1
    selection = "r ≤ 2 µm" if near_axis else "all radii"
    fig, axes = square(f"Longitudinal phase space · iteration {step} · {selection}",
                       r"Normalised longitudinal momentum, $u_z$")
    upper = max(5, *(row.phase[0][-1] for row in rows))
    for ax, snapshot in zip(axes, rows, strict=True):
        phase = snapshot.phase
        image = ax.pcolormesh(XI_EDGES, phase[0], np.ma.masked_less_equal(phase[index], 0),
                              cmap="magma_r", norm=norm)
        if snapshot.accel is not None:
            low, high, peak = snapshot.accel
            ax.axvspan(low, high, color="#deeff8", lw=0, zorder=0)
            ax.axvline(peak, color=FIELD_COLOUR, ls="--", lw=1)
        ax.set(xlim=(XI_EDGES[0], XI_EDGES[-1]), ylim=(0, upper), title=heading(snapshot))
    axes[0].legend(handles=[
        Patch(facecolor="#deeff8", label="On-axis accelerating interval"),
        Line2D([], [], color=FIELD_COLOUR, ls="--", label="Most negative on-axis E_z"),
    ], loc="upper left", fontsize=8, facecolor="white")
    fig.colorbar(image, ax=list(axes), label="Charge per bin (pC)")
    suffix = "r_le_2um" if near_axis else "all_radii"
    save(fig, folder / f"phase_space_{step:05d}_{suffix}.png")


def separatrix_grid(rows, step, folder, xlim):
    fig, axes = square(f"Separatrix · iteration {step}", r"Normalised longitudinal momentum, $u_z$",
                       sharey=False)
    for ax, snapshot in zip(axes, rows, strict=True):
        separatrix.draw_panel(ax, snapshot.frame, snapshot.model, snapshot.status,
                              snapshot.markers, snapshot.label, xlim=xlim)
        ax.set(xlabel="", ylabel="", title=heading(snapshot))
    low = min(ax.get_ylim()[0] for ax in axes)
    high = max(ax.get_ylim()[1] for ax in axes)
    for ax in axes:
        ax.set_ylim(low, high)
    save(fig, folder / f"separatrix_{step:05d}.png")


def render(snapshots, output):
    wake, phase, sep = (output / name for name in ("01_wake", "03_electrons", "05_separatrix"))
    for folder in (wake, phase, sep):
        folder.mkdir()
    rows = [row for stage in snapshots.values() for row in stage]
    frames = [row.frame for row in rows]
    xlim = max(-28., *(f.xi[0] for f in frames)), min(10., *(f.xi[-1] for f in frames))
    density_max = 5 * max(float(profile(row.config, row.config["p_zmin"])) for row in rows) / 1e24
    field_max = max(1., *(np.percentile(abs(f.ez[abs(f.r) <= 12]), 99.5) for f in frames))
    trace_max = max(1., *(np.abs(f.ez_axis).max() for f in frames)) * 1.06
    charge_max = max(max(row.phase[1].max(), row.phase[2].max()) for row in rows if row.phase is not None)
    norm = LogNorm(vmin=charge_max * 1e-5, vmax=charge_max) if charge_max > 0 else LogNorm(1e-6, 1.)
    for step, stage in snapshots.items():
        for kind in ("density", "electric_field", "on_axis_field"):
            wake_grid(stage, step, kind, wake, (xlim, density_max, field_max, trace_max))
        separatrix_grid(stage, step, sep, xlim)
        if stage[0].phase is not None:
            for index in (1, 2):
                phase_grid(stage, step, index, norm, phase)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=PROJECT)
    cases = {**CASES, "unrestricted": UNRESTRICTED}
    for key, (label, _, _) in cases.items():
        parser.add_argument(f"--{key}-run", type=Path, help=f"Use this saved run for {label}.")
    parser.add_argument("--output-name", default="restricted_profiles_four_way_square",
                        help="Name of a new folder under results/02_comparisons/02_restricted_injection.")
    args = parser.parse_args()
    if Path(args.output_name).name != args.output_name or args.output_name in ("", ".", ".."):
        parser.error("--output-name must be a single folder name.")
    project = args.project.expanduser().resolve()
    output = project / "results/02_comparisons/02_restricted_injection" / args.output_name

    try:
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"{output} already exists. Use a new --output-name.")
        sources = []
        for key, (label, directory, expected_profile) in cases.items():
            run = (getattr(args, f"{key}_run") or project / "runs" / directory).expanduser().resolve()
            sources.append((label, run, run_config(run, expected_profile)))
        configs = [config for _, _, config in sources]
        periods = [int(config["diag_period"]) for config in configs]
        ends = [int(config.get("last_snapshot", (int(config["N_step"]) - 1) // period * period))
                for config, period in zip(configs, periods, strict=True)]
        cadence = lcm(*periods)
        final = min(ends) // cadence * cadence
        if final <= PHASE_STEPS[-1]:
            raise ValueError(f"The common final snapshot ({final}) must be later than iteration 8000.")
        phase_steps = (*PHASE_STEPS, final)
        steps = (*WAKE_STEPS, final)
        paths = [{step: snapshot_path(run, step) for step in steps} for _, run, _ in sources]
        by_case = [read_case(*source, files, phase_steps)
                   for source, files in zip(sources, paths, strict=True)]
        by_step = {step: [case[step] for case in by_case] for step in steps}
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".square-figures-", dir=output.parent) as temp:
            stage = Path(temp) / "figures"
            stage.mkdir()
            render(by_step, stage)
            output.mkdir()
            stage.replace(output)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")

    print(f"Wrote {len(list(output.glob('*/*.png')))} figures to {output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
