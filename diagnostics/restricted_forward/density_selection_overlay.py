"""Overlay the original restricted-run electron selection on its wake density."""

import argparse
import csv
import fcntl
import json
import os
from pathlib import Path

import radial_cuts as radial
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

combined = radial.combined
square = radial.square
STEPS = (6000, 6900, 8000)
MINIMUM_ENERGY = 20.0
BIN_UM = 0.125
DETAIL_RADIUS_UM = 5.5
DETAIL_HALF_WIDTH_UM = 2.5
CANDIDATE_COLOR = '#748396'
KEPT_COLOR = '#155a9b'
REJECTED_COLOR = '#b64b21'
DENSITY_COLOR = '#b6bfc8'
SUBFOLDER = "11_density_selection_overlay"


def occupied_bins(xi, radius, mask):
    positions = np.column_stack((xi[mask], radius[mask]))
    bins = np.unique(np.floor(positions / BIN_UM).astype(np.int64), axis=0)
    return (bins + 0.5) * BIN_UM


def measure(particles, frame, config):
    selection = combined.select(particles, frame, minimum_energy=MINIMUM_ENERGY)
    xi = particles["z"] - frame.laser_um
    radius = np.hypot(particles["x"], particles["y"])
    q = particles["q"]
    candidate = selection.energetic
    gap = radial.radial_gap(radius[candidate], q[candidate]) if selection.cut.resolved else None
    limit = (gap[0] + gap[1]) / 2 if gap is not None else None
    retained = candidate & (radius <= limit) if limit is not None else candidate
    selected_bins = occupied_bins(xi, radius, retained)
    rejected_bins = occupied_bins(xi, radius, candidate & ~retained)
    q_before = float(q[candidate].sum()) if selection.cut.resolved else float("nan")
    q_after = float(q[retained].sum()) if selection.cut.resolved else float("nan")
    record = dict(
        iteration=frame.iteration,
        distance_um=frame.laser_um - config["p_zmin"] * 1e6,
        minimum_K_MeV=MINIMUM_ENERGY,
        xi_low_um=selection.cut.low,
        xi_high_um=selection.cut.high,
        xi_peak_um=selection.cut.peak,
        xi_resolved=selection.cut.resolved,
        radial_gap_low_um=gap[0] if gap else None,
        radial_gap_high_um=gap[1] if gap else None,
        radial_cut_um=limit,
        full_window_pC=q_before,
        full_window_displayed_pC=q_before,
        radial_selection_pC=q_after,
        radial_selection_displayed_pC=q_after,
        rejected_pC=q_before - q_after,
        full_window_within_2um_pC=float(q[candidate & (radius <= 2)].sum())
        if selection.cut.resolved else float("nan"),
        radial_selection_within_2um_pC=float(q[retained & (radius <= 2)].sum())
        if selection.cut.resolved else float("nan"),
    )
    return frame, selected_bins, rejected_bins, record


def render(rows, path):
    fig, axes = plt.subplots(len(rows), 2, figsize=(11.3, 2.65 * len(rows) + 1.15),
                             sharex="col", squeeze=False, layout="constrained",
                             gridspec_kw={"width_ratios": [1.15, 1]})
    fig.suptitle("Original restricted run · nitrogen-electron selection (K ≥ 20 MeV)",
                 fontsize=15)
    legend = [
        Line2D([], [], color=CANDIDATE_COLOR, marker="s", ls="none", label="Gap unresolved"),
        Line2D([], [], color=KEPT_COLOR, marker="s", ls="none", label="Retained"),
        Line2D([], [], color=REJECTED_COLOR, marker="s", ls="none", label="Excluded"),
        Line2D([], [], color=DENSITY_COLOR, label="Wake density contours"),
        Line2D([], [], color=KEPT_COLOR, ls="--", label="Radial boundary"),
    ]
    fig.legend(handles=legend, loc="upper center", bbox_to_anchor=(.5, .954),
               ncols=5, frameon=False, fontsize=9)
    fig.get_layout_engine().set(rect=(0, 0, 1, .91))
    fig.supxlabel("Position relative to the laser, ξ (µm)")
    fig.supylabel("Radius from the axis (µm)")

    bounds = [record for *_, record in rows if record["xi_resolved"]]
    xleft = min((r["xi_low_um"] for r in bounds), default=-14.0) - 1
    xright = max((r["xi_high_um"] for r in bounds), default=-4.0) + 1
    center = float(np.median([r["xi_peak_um"] for r in bounds])) if bounds else -9.0
    detail = center - DETAIL_HALF_WIDTH_UM, center + DETAIL_HALF_WIDTH_UM
    rmax = max((bins[:, 1].max(initial=0.) for _, kept, excluded, _ in rows
                for bins in (kept, excluded)), default=0.)
    rmax = max(10., 5. * np.ceil((rmax + BIN_UM) / 5.))

    for row_index, ((frame, kept, excluded, record), (left, right)) in enumerate(zip(rows, axes)):
        positive = frame.r >= 0
        density = frame.ne[positive] / 1e24
        levels = [v for v in (15., 30., 45.) if density.min() < v < density.max()]
        limit = record["radial_cut_um"]
        color = KEPT_COLOR if limit is not None else CANDIDATE_COLOR
        for ax in (left, right):
            if levels:
                ax.contour(frame.xi, frame.r[positive], density, levels=levels,
                           colors=DENSITY_COLOR, linewidths=.7, zorder=1)
            for bins, hue in ((excluded, REJECTED_COLOR), (kept, color)):
                ax.scatter(bins[:, 0], bins[:, 1], color=hue, marker="s", s=6,
                           linewidths=0, alpha=.88, rasterized=True, zorder=2)
            if limit is not None:
                ax.hlines(limit, record["xi_low_um"], record["xi_high_um"],
                          color=KEPT_COLOR, linewidth=.9, linestyle="--", zorder=3)
            ax.grid(False)
        left.set(xlim=(xleft, xright), ylim=(0., rmax))
        right.set(xlim=detail, ylim=(0., DETAIL_RADIUS_UM))
        left_title = f'{record["distance_um"]:.1f} µm  ·  iteration {frame.iteration}'
        if limit is not None:
            right_title = (f'{record["radial_selection_pC"]:.2f} pC retained'
                           f'  ·  {record["rejected_pC"]:.2f} pC excluded')
        elif record["xi_resolved"]:
            right_title = f'{record["full_window_pC"]:.2f} pC in window  ·  gap unresolved'
        else:
            right_title = "Longitudinal window unresolved"
        if row_index == 0:
            left_title = "Full radius\n" + left_title
            right_title = "Near-axis close-up\n" + right_title
        left.set_title(left_title, loc="left", fontsize=10)
        right.set_title(right_title, loc="left", fontsize=10)
    square.save(fig, path)


def run(project, iterations):
    result_root = project / "results"
    parent = result_root / "02_comparisons"
    output = parent / "02_restricted_injection" / combined.RESULT_NAME
    legacy = parent / combined.RESULT_NAME
    if not output.exists() and legacy.is_dir():
        output = legacy
    destination = output / "03_electrons"
    if any(path.is_symlink() for path in (output, destination, destination / SUBFOLDER)):
        raise ValueError(f"Symbolic link in results destination: {destination}")
    label = "Original restricted"
    _, default, profile = next(case for case in square.CASES.values() if case[0] == label)
    fd = os.open(result_root, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        source = json.loads((output / "source.json").read_text())["runs"][label]
        run_path = Path(source["run"]).expanduser()
        if not run_path.is_dir():
            run_path = project / "runs" / default
        config = square.run_config(run_path, profile)
        paths = {step: square.snapshot_path(run_path, step) for step in sorted(set(iterations))}
        rows = []
        with square.selected_series(paths) as series:
            for step, path in paths.items():
                stamp = combined.file_stamp(path)
                frame = square.read_frame(series, step, config, save_maps=True)
                rows.append(measure(square.nitrogen_snapshot(path, step), frame, config))
                if combined.file_stamp(path) != stamp:
                    raise ValueError(f"Snapshot changed while being read: {path}")
        with radial.electrons.staged_results(destination) as stage:
            folder = stage / SUBFOLDER
            folder.mkdir()
            render(rows, folder / "density_selection_overlay.png")
            with (folder / "density_selection_charge.csv").open("w", newline="") as stream:
                records = [row[-1] for row in rows]
                writer = csv.DictWriter(stream, fieldnames=list(records[0]))
                writer.writeheader()
                writer.writerows(records)
    finally:
        os.close(fd)
    print(destination / SUBFOLDER)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=square.PROJECT)
    parser.add_argument("--iterations", type=int, nargs="+", default=STEPS)
    args = parser.parse_args()
    try:
        run(args.project.expanduser().resolve(), args.iterations)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
