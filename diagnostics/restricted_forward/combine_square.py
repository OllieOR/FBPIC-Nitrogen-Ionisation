"""Update the forward four-way figures from saved diagnostic snapshots."""

import argparse
import csv
from dataclasses import dataclass
import fcntl
import os
from pathlib import Path
import shutil

import square_figures as square
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

from diagnostics.injection_1mm.analysis.core import particles as leading
from diagnostics.restricted_forward.flat_pre_k.measurements import statistics
from diagnostics.result_layout import staged_results

RESULT_NAME = "restricted_profiles_four_way_forward"
ENERGY_MIN = 20.0
GAP_BIN = 3.0
GAP_BINS = 4
MIN_CHARGE_FRACTION = .05
MIN_EFFECTIVE_COUNT = 20
XI_COLOR = "#00775b"
CORE_COLOR = "#2851a3"
TAIL_COLOR = "#b34623"
SECTIONS = ("01_wake", "03_electrons", "05_separatrix", "00_selection_check")
LEGACY_STAGES = (
    "01_before_taper", "02_within_taper", "03_after_taper", "04_mid_run",
    "05_developed_beam", "06_late_run", "07_latest_common",
)


@dataclass
class Selection:
    cut: object
    forward: np.ndarray
    window: np.ndarray
    energetic: np.ndarray
    isolated: np.ndarray
    gap: tuple | None
    threshold: float | None


def momentum_gap(uz, q):
    """Return the highest sustained empty gap with material charge on both sides."""
    if not uz.size:
        return None
    edges = 1 + GAP_BIN * np.arange(2 + int(np.floor((uz.max() - 1) / GAP_BIN)))
    charge = np.histogram(uz, bins=edges, weights=q)[0]
    empty = np.flatnonzero(np.diff(np.r_[False, charge == 0, False]))
    q_min = MIN_CHARGE_FRACTION * q.sum()
    for first, last in empty.reshape(-1, 2)[::-1]:
        if first == 0 or last == len(charge) or last - first < GAP_BINS:
            continue
        low, high = edges[first], edges[last]
        if min(charge[:first].sum(), charge[last:].sum()) < q_min:
            continue
        # Exact particle coordinates confirm the histogram gap, including edge bins.
        if np.any((uz > low) & (uz < high)):
            continue
        below, above = q[uz <= low], q[uz >= high]
        if any(w.size == 0 or w.sum()**2 / (w @ w) < MIN_EFFECTIVE_COUNT for w in (below, above)):
            continue
        return float(low), float(high)
    return None


def select(particles, frame, *, minimum_energy=ENERGY_MIN):
    cut = leading.detect_bunch(particles, frame)
    forward = leading.forward_inside(particles, frame)
    xi = particles["z"] - frame.laser_um
    window = forward & (xi >= cut.low) & (xi <= cut.high)
    energetic = window & (particles["K"] >= minimum_energy)
    # Test momentum separation before applying the energy threshold.
    gap = momentum_gap(particles["uz"][window], particles["q"][window])
    threshold = sum(gap) / 2 if gap else None
    isolated = energetic & (particles["uz"] >= threshold) if gap else np.zeros_like(window)
    if gap:
        q = particles["q"][isolated]
        if not q.size or q.sum()**2 / (q @ q) < MIN_EFFECTIVE_COUNT:
            gap, threshold = None, None
            isolated = np.zeros_like(window)
    return Selection(cut, forward, window, energetic, isolated, gap, threshold)


def parameters(particles, frame, selection, case):
    cut, gap = selection.cut, selection.gap or (None, None)
    base = dict(
        case=case, iteration=frame.iteration, time_ps=frame.time_ps,
        xi_rear_um=cut.low, xi_front_um=cut.high, xi_peak_um=cut.peak,
        xi_rear_gap_low_um=cut.gap_low, xi_rear_gap_high_um=cut.gap_high,
        xi_front_gap_low_um=cut.front_gap_low, xi_front_gap_high_um=cut.front_gap_high,
        xi_gap_relative_level=cut.gap_level, xi_status=cut.status,
        uz_gap_low=gap[0], uz_gap_high=gap[1], uz_threshold=selection.threshold,
        minimum_K_MeV=ENERGY_MIN,
        momentum_status="resolved" if selection.gap else "no resolved momentum gap",
    )
    for scope, mask in (
        ("xi_window_forward", selection.window),
        ("xi_window_K20", selection.energetic),
        ("isolated_high_momentum_K20", selection.isolated),
    ):
        available = cut.resolved and (scope != "isolated_high_momentum_K20" or selection.gap)
        values = statistics(particles, mask)
        if not available:
            values = dict.fromkeys(values, float("nan"))
        yield dict(base, selection=scope, **values)


def thin_phase(particles, frame, selection):
    xi = particles["z"] - frame.laser_um
    uz, q = particles["uz"], particles["q"]
    shown = selection.forward & (xi >= square.XI_EDGES[0]) & (xi <= square.XI_EDGES[-1])
    near = np.hypot(particles["x"], particles["y"]) <= 2
    edges = np.arange(1., 3. + np.ceil(uz[shown].max(initial=1.)))

    def histogram(mask):
        return np.histogram2d(xi[mask], uz[mask], (square.XI_EDGES, edges), weights=q[mask])[0].T

    chosen = selection.isolated if selection.gap else selection.energetic
    return edges, tuple((histogram(shown & radius), histogram(shown & radius & chosen))
                        for radius in (near, np.ones_like(near)))


def transverse_plane(particles, selection, axis):
    x, u, q = particles[axis], particles["u" + axis], particles["q"]
    if not selection.window.any():
        return None
    x_max = max(.25, np.abs(x[selection.window]).max())
    u_max = max(.25, np.abs(u[selection.window]).max())
    edges = (np.linspace(-x_max, x_max, 121), np.linspace(-u_max, u_max, 121))
    area = np.diff(edges[0])[0] * np.diff(edges[1])[0]
    chosen = selection.isolated if selection.gap else selection.energetic
    grids = tuple(np.histogram2d(x[m], u[m], edges, weights=q[m])[0].T / area
                  for m in (chosen, selection.window & ~chosen))
    return *edges, *grids


@dataclass
class Panel:
    source: square.Snapshot
    cut: object = None
    gap: tuple | None = None
    threshold: float | None = None
    charge_rows: tuple = ()
    longitudinal: tuple | None = None
    transverse: tuple | None = None


def file_stamp(path):
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns


def read_case(label, config, paths, phase_steps):
    records = {}
    print(f"Reading {label}", flush=True)
    with square.selected_series(paths) as series:
        for iteration, path in paths.items():
            stamp = file_stamp(path)
            try:
                frame = square.read_frame(series, iteration, config, save_maps=True)
                if frame.laser_peak_at_edge:
                    raise ValueError("The laser peak is at the saved mesh edge.")
                particles = square.nitrogen_snapshot(path, iteration)
                frame.bunch = square.detect_bunch(particles, frame)
                model, status = square.separatrix.contours(frame)
                panel = Panel(square.Snapshot(label, config, frame, square.accelerating_interval(frame),
                                              model, status, square.marker_points(particles, frame), None))
                if iteration in phase_steps:
                    found = select(particles, frame)
                    panel.cut, panel.gap, panel.threshold = found.cut, found.gap, found.threshold
                    panel.charge_rows = tuple(parameters(particles, frame, found, label))
                    panel.longitudinal = thin_phase(particles, frame, found)
                    panel.transverse = tuple(transverse_plane(particles, found, axis) for axis in "xy")
                records[iteration] = panel
                del particles
                if file_stamp(path) != stamp:
                    raise ValueError("The snapshot changed while it was being read.")
            except (OSError, ValueError, KeyError) as error:
                raise ValueError(f"{path}: cannot analyse snapshot: {error}") from error
            print(f"  {iteration} complete", flush=True)
    return records


def norm_for(maximum):
    return LogNorm(vmin=maximum * 1e-5, vmax=maximum) if maximum > 0 else LogNorm(1e-6, 1.)


def phase_grid(rows, iteration, index, norm, folder, *, radial_limits=None,
               minimum_energy=ENERGY_MIN, gap_charge_percent=None):
    kind = "r ≤ 2 µm" if index == 0 else "all radii"
    title = f"Longitudinal phase space · iteration {iteration} · {kind}"
    if radial_limits is not None:
        note = ("radial gap selection" if gap_charge_percent is None
                else f"gap charge ≤ {gap_charge_percent:g}%")
        title += f" · K ≥ {minimum_energy:g} MeV · {note}"
    fig, axes = square.square(title, r"Normalised longitudinal momentum, $u_z$")
    fig.suptitle(title, fontsize=15, y=.985)
    fig.get_layout_engine().set(rect=(0, 0, 1, .91))
    upper = max(5, *(row.longitudinal[0][-1] for row in rows))
    limits = radial_limits if radial_limits is not None else [None] * len(rows)
    for ax, row, limit in zip(axes, rows, limits, strict=True):
        edges, maps = row.longitudinal
        total, chosen = maps[index]
        frame = row.source
        if frame.accel is not None:
            lo, hi, peak = frame.accel
            ax.axvspan(lo, hi, color="#deeff8", lw=0)
            ax.axvline(peak, color=square.FIELD_COLOUR, ls="--", lw=.8)
        ax.pcolormesh(square.XI_EDGES, edges, np.ma.masked_less_equal(total, 0),
                      cmap="magma_r", norm=norm, alpha=.25)
        image = ax.pcolormesh(square.XI_EDGES, edges, np.ma.masked_less_equal(chosen, 0),
                              cmap="magma_r", norm=norm)
        if row.cut.resolved:
            for bound in (row.cut.low, row.cut.high):
                ax.axvline(bound, color=XI_COLOR, lw=1.1)
        if row.gap is not None:
            ax.hlines(row.threshold, row.cut.low, row.cut.high, color=CORE_COLOR, ls=":",
                      lw=1.4, zorder=4)
        status = "Isolated high-momentum charge" if row.gap else (
            f"K ≥ {minimum_energy:g} MeV in window · gap unresolved"
            if row.cut.resolved else "ξ window unresolved")
        if gap_charge_percent is not None and row.cut.resolved:
            status = f"K ≥ {minimum_energy:g} MeV in window"
        if radial_limits is not None and row.cut.resolved:
            status += f"\nr ≤ {limit:.2f} µm" if np.isfinite(limit) else "\nNo radial gap cut"
        ax.text(.98, .94, status, transform=ax.transAxes, ha="right", va="top", fontsize=8,
                bbox=dict(facecolor="white", edgecolor="none", alpha=.9, pad=3))
        ax.set(title=square.heading(frame), xlim=(square.XI_EDGES[0], square.XI_EDGES[-1]),
               ylim=(0, upper))
    fig.colorbar(image, ax=list(axes), label="Charge per bin (pC)")
    legend = [
        Line2D([], [], color=XI_COLOR, label="Leading ξ window"),
        Patch(facecolor="#deeff8", label="On-axis accelerating interval"),
        Line2D([], [], color=square.FIELD_COLOUR, ls="--", label="Most negative on-axis field"),
    ]
    if gap_charge_percent is None:
        legend.insert(1, Line2D([], [], color=CORE_COLOR, ls=":", label="Momentum cut"))
    fig.legend(handles=legend, loc="upper center", bbox_to_anchor=(.5, .955),
               ncols=2, fontsize=8, frameon=False)
    suffix = "r_le_2um" if index == 0 else "all_radii"
    square.save(fig, folder / f"phase_space_{iteration:05d}_{suffix}.png")


def transverse_grid(rows, iteration, index, folder):
    axis = "xy"[index]
    title = f"Transverse phase space inside the leading ξ window · {iteration}"
    fig, axes = square.square(title, f"Normalised transverse momentum, u_{axis}")
    fig.suptitle(title, fontsize=15, y=.985)
    fig.get_layout_engine().set(rect=(0, 0, 1, .925))
    fig.supxlabel(f"{axis} (µm)")
    planes = [row.transverse[index] for row in rows if row.transverse[index] is not None]
    span_x = max(.25, *(p[0][-1] for p in planes)) if planes else .25
    span_u = max(.25, *(p[1][-1] for p in planes)) if planes else .25
    vmax = max((p[2].max() for p in planes), default=0.)
    norm = norm_for(vmax)
    for ax, row in zip(axes, rows, strict=True):
        panel = row.transverse[index]
        ax.set(title=square.heading(row.source), xlim=(-span_x, span_x), ylim=(-span_u, span_u))
        if panel is None:
            ax.text(.5, .5, "No resolved ξ window", transform=ax.transAxes, ha="center")
            continue
        x_edges, u_edges, chosen, remainder = panel
        ax.pcolormesh(x_edges, u_edges, np.ma.masked_less_equal(chosen, 0),
                      cmap="Blues", norm=norm)
        if remainder.max() > 0 and remainder.min() < remainder.max():
            xmid, umid = ((e[1:] + e[:-1]) / 2 for e in (x_edges, u_edges))
            ax.contour(xmid, umid, remainder, levels=remainder.max()*np.array([.03, .15, .5]),
                       colors=[TAIL_COLOR], linewidths=.8)
        ax.text(.98, .96, "Isolated bunch" if row.gap else "K ≥ 20 MeV · gap unresolved",
                transform=ax.transAxes, ha="right", va="top", fontsize=8,
                bbox=dict(facecolor="white", edgecolor="none", alpha=.9, pad=3))
    fig.colorbar(ScalarMappable(norm=norm, cmap="Blues"), ax=list(axes),
                 label="Selected charge density (pC per µm per unit momentum)")
    fig.legend(handles=[
        Patch(facecolor=CORE_COLOR, label="Selected charge at all radii"),
        Line2D([], [], color=TAIL_COLOR, label="Remaining charge in ξ window"),
    ], loc="upper center", bbox_to_anchor=(.5, .955), ncols=2, fontsize=8, frameon=False)
    square.save(fig, folder / f"transverse_phase_{axis}_{iteration:05d}.png")


def render(by_step, stage):
    wake, electrons, separatrix, selection_check = (stage / name for name in SECTIONS)
    for directory in (wake, electrons, separatrix, selection_check):
        directory.mkdir()
    (selection_check / "data").mkdir()
    rows = [row for group in by_step.values() for row in group]
    frames = [row.source.frame for row in rows]
    xlim = max(-28., *(f.xi[0] for f in frames)), min(10., *(f.xi[-1] for f in frames))
    density_max = 5 * max(float(square.profile(row.source.config, row.source.config["p_zmin"]))
                          for row in rows) / 1e24
    field_max = max(1., *(np.percentile(abs(f.ez[abs(f.r) <= 12]), 99.5) for f in frames))
    trace_max = max(1., *(np.abs(f.ez_axis).max() for f in frames)) * 1.06
    maximum = max((pair[0].max() for row in rows if row.longitudinal
                   for pair in row.longitudinal[1]), default=0.)
    norm = norm_for(maximum)
    table = [record for row in rows for record in row.charge_rows]
    with (selection_check / "data/phase_space_selection.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    for step, group in by_step.items():
        context = [panel.source for panel in group]
        for kind in ("density", "electric_field", "on_axis_field"):
            square.wake_grid(context, step, kind, wake, (xlim, density_max, field_max, trace_max))
        square.separatrix_grid(context, step, separatrix, xlim)
        if group[0].longitudinal is not None:
            for index in (0, 1):
                phase_grid(group, step, index, norm, electrons)
                transverse_grid(group, step, index, electrons)


def retain_existing(output, stage):
    superseded = {
        "01_wake": {f"{kind}_{name}.png" for kind in ("density", "electric_field")
                    for name in LEGACY_STAGES},
        "03_electrons": {"02_Longitudinal_phase_space.png", "02b_Longitudinal_phase_space_all_radii.png"},
        "05_separatrix": {f"separatrix_{name}.png" for name in LEGACY_STAGES},
        "00_selection_check": set(),
    }
    for section in SECTIONS:
        old_root = output / section
        new_root = stage / section
        if not old_root.is_dir():
            continue

        def skip(source, names):
            current = Path(source)
            new = new_root / current.relative_to(old_root)
            return [name for name in names if (
                (current == old_root and name in superseded[section])
                or (new / name).is_file()
            )]

        shutil.copytree(old_root, new_root, dirs_exist_ok=True, symlinks=True, ignore=skip)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=square.PROJECT)
    cases = {**square.CASES, "unrestricted": square.UNRESTRICTED}
    for key, (label, _, _) in cases.items():
        parser.add_argument(f"--{key}-run", type=Path, help=f"Override the saved run for {label}.")
    args = parser.parse_args(argv)
    project = args.project.expanduser().resolve()
    result_root = project / "results"
    parent = result_root / "02_comparisons"
    output = parent / "02_restricted_injection" / RESULT_NAME
    if not output.exists() and (parent / RESULT_NAME).is_dir():
        output = parent / RESULT_NAME
    try:
        if output.is_symlink() or not (output / "source.json").is_file():
            raise ValueError(f"Could not identify the existing forward comparison: {output}")
        if any((output / section).is_symlink() for section in SECTIONS):
            raise ValueError(f"Symbolic link in results destination: {output}")
        # Same result-root lock used by the standard forward diagnostics.
        descriptor = os.open(result_root, os.O_RDONLY)
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            sources = []
            for key, (label, directory, profile) in cases.items():
                path = (getattr(args, f"{key}_run") or project / "runs" / directory).expanduser().resolve()
                sources.append((label, path, square.run_config(path, profile)))
            periods = [int(config["diag_period"]) for _, _, config in sources]
            ends = [int(config.get("last_snapshot", (int(config["N_step"])-1)//period*period))
                    for (_, _, config), period in zip(sources, periods, strict=True)]
            cadence = square.lcm(*periods)
            final = min(ends) // cadence * cadence
            if final <= square.PHASE_STEPS[-1]:
                raise ValueError(f"The common final snapshot ({final}) must be later than 8000.")
            phase_steps, steps = (*square.PHASE_STEPS, final), (*square.WAKE_STEPS, final)
            paths = [{step: square.snapshot_path(path, step) for step in steps} for _, path, _ in sources]
            cases_data = [read_case(label, config, files, phase_steps)
                          for (label, _, config), files in zip(sources, paths, strict=True)]
            by_step = {step: [data[step] for data in cases_data] for step in steps}
            with staged_results(output) as stage:
                render(by_step, stage)
                retain_existing(output, stage)
        finally:
            os.close(descriptor)
    except BlockingIOError:
        parser.exit(1, f"Another diagnostics job is writing to {result_root}.\n")
    except (OSError, KeyError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(f"Updated square figures and phase-space selection in {output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
