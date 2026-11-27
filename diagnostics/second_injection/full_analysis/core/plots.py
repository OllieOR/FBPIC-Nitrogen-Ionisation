"""Plot the forward leading-bunch comparison and its wake diagnostics."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np

from .fields import XI_LABEL, profile, shared_xi_limits
from .measurements import edges

Z_LABEL = "Laboratory laser position (µm)"
BLUE = "#28688c"
ORANGE = "#af6650"
TEAL = "#197c73"
PURPLE = "#7e4f92"
CASE_STYLES = ((BLUE, "-"), (ORANGE, "--"), (TEAL, "-."), (PURPLE, ":"))


def finish(fig, path):
    fig.savefig(path, dpi=190)
    plt.close(fig)


def taper(ax, config, offset=0.0):
    if "nitrogen_full_end" not in config:
        return
    start = config["nitrogen_full_end"] * 1e6 - offset
    length = config["nitrogen_taper_length"] * 1e6
    ax.axvspan(start, start + length, color="#d29a32", alpha=0.18, lw=0)
    if "second_start" in config:
        ax.axvspan(
            config["second_start"] * 1e6 - offset,
            config["second_end"] * 1e6 - offset,
            color="#6b789d",
            alpha=0.13,
            lw=0,
        )


def map_panel(density_ax, field_ax, line_ax, frame, label, config, limits):
    xlim, density_limit, field_limit, axis_limit = limits
    grid = edges(frame.xi), edges(frame.r)
    density = density_ax.pcolormesh(
        *grid, frame.ne / 1e24, cmap="viridis", vmin=0, vmax=density_limit
    )
    field = field_ax.pcolormesh(*grid, frame.ez, cmap="RdBu_r", vmin=-field_limit, vmax=field_limit)
    distance = frame.laser_um - config["p_zmin"] * 1e6
    heading = f"{frame.title(label)}\nLaser distance from entrance = {distance:.1f} µm"
    if frame.laser_peak_at_edge:
        heading += " · optical peak at mesh edge"
    density_ax.set_title(heading)
    field_ax.set_title(heading)
    for axis in (density_ax, field_ax):
        axis.set(xlim=xlim, ylim=(-12, 12), ylabel="Transverse position (µm)", facecolor="#e9ecef")
        axis.grid(False)
    line_ax.plot(frame.xi, frame.ez_axis, color=BLUE)
    line_ax.axhline(0, lw=0.75, color=".55")
    line_ax.set(
        ylim=(-axis_limit, axis_limit), xlabel=XI_LABEL, xlim=xlim, ylabel="On-axis Eᶻ (GV/m)"
    )
    for axis in (density_ax, field_ax, line_ax):
        taper(axis, config, offset=frame.laser_um)
        axis.axvline(0, ls=":", color=".6", lw=0.8)
        if frame.bucket is not None:
            for boundary in frame.bucket:
                axis.axvline(boundary, ls="--", color=".57", lw=0.8)
    return density, field


def wake_frames(stages, folder):
    """Use shared physical axes and colour scales across the saved stages."""
    frames = [frame for _, rows in stages for frame, _, _ in rows]
    field_limit = max(1.0, *(np.percentile(np.abs(f.ez[np.abs(f.r) <= 12]), 99.5) for f in frames))
    axis_limit = max(1.0, *(np.max(np.abs(f.ez_axis)) for f in frames)) * 1.06
    xlim = shared_xi_limits(frames)
    reference = max(
        float(profile(cfg, cfg["p_zmin"] + 35e-6)) for _, rows in stages for _, _, cfg in rows
    )
    limits = xlim, 5 * reference / 1e24, field_limit, axis_limit
    for name, rows in stages:
        count = len(rows)
        density_fig, density_axes = plt.subplots(
            count,
            1,
            figsize=(9.5, 4.0 * count + 0.4),
            sharex=True,
            squeeze=False,
            layout="constrained",
        )
        field_fig, field_axes = plt.subplots(
            2,
            count,
            figsize=(9.5 if count == 1 else 6.1 * count, 6.5),
            sharex=True,
            squeeze=False,
            layout="constrained",
        )
        for density_ax, (field_ax, line_ax), (frame, label, config) in zip(
            density_axes[:, 0], field_axes.T, rows
        ):
            density, field = map_panel(density_ax, field_ax, line_ax, frame, label, config, limits)
        density_axes[-1, 0].set_xlabel(XI_LABEL)
        density_fig.colorbar(
            density, ax=list(density_axes[:, 0]), label="Electron density (10²⁴ m⁻³)", extend="max"
        )
        field_fig.colorbar(
            field, ax=list(field_axes.ravel()), label="Mode-0 Eᶻ (GV/m)", extend="both"
        )
        finish(density_fig, folder / f"density_{name}.png")
        finish(field_fig, folder / f"electric_field_{name}.png")


def summary_axes(labels, title, xlabel):
    fig, grid = plt.subplots(
        len(labels),
        1,
        figsize=(8.8, 4.9 + 2.2 * (len(labels) - 1)),
        sharex=True,
        squeeze=False,
        layout="constrained",
    )
    axes = grid[:, 0]
    for axis, label in zip(axes, labels, strict=True):
        axis.set_ylabel(label)
        axis.grid(False, axis="x")
        axis.grid(True, axis="y", alpha=0.16)
        axis.set_axisbelow(True)
    axes[0].set_title(title, fontsize=14, weight="normal")
    axes[-1].set_xlabel(xlabel)
    return fig, axes


def trace(folder, filename, title, ylabel, table, columns, config):
    fig, (ax,) = summary_axes([ylabel], title, Z_LABEL)
    for (column, scale, label), color in zip(columns, (BLUE, ORANGE, "#197c73")):
        ax.plot(table.laser_z_um, table[column] * scale, color=color, lw=1.8, label=label)
    taper(ax, config)
    if len(columns) > 1:
        ax.legend(frameon=False)
    finish(fig, folder / filename)


def series_figure(path, title, tables, panels, config, *, span=None, ylim=None, log_y=False):
    fig, axes = summary_axes(
        [label for label, _, _ in panels], title, "Distance from plasma entrance (µm)"
    )
    for ax, (_, column, scale) in zip(axes, panels, strict=True):
        for (label, table), (color, linestyle) in zip(
            tables.items(), CASE_STYLES[: len(tables)], strict=True
        ):
            ax.plot(
                table.distance_from_entrance_um,
                table[column] * scale,
                color=color,
                ls=linestyle,
                lw=1.8,
                label=label,
            )
        taper(ax, config, offset=config["p_zmin"] * 1e6)
        if span is not None:
            ax.set_xlim(*span)
        if ylim is not None:
            ax.set_ylim(*ylim)
        if log_y and any(table[column].gt(0).any() for table in tables.values()):
            ax.set_yscale("log")
    if len(tables) > 1:
        axes[0].legend(frameon=False)
    finish(fig, path)


def laser_summary(runs, folder, span=None):
    tables = {run.label: run.laser for run in runs}
    for name, title, column, ylabel, scale in (
        (
            "01_Laser_optical_energy.png",
            "Laser energy remaining",
            "energy_fraction_of_first_saved",
            "Optical energy (% of first saved value)",
            100,
        ),
        ("02_Laser_spot_radius.png", "Laser spot size", "spot_radius_um", "Spot radius (µm)", 1),
        ("03_Laser_peak_field.png", "Peak laser field", "a_E_input_frequency", "Peak field a_E", 1),
    ):
        series_figure(
            folder / name, title, tables, [(ylabel, column, scale)], runs[0].config, span=span
        )


def phase_histograms(panels, histograms, xe, ue, folder, *, ncols, all_radii=False):
    """Draw existing charge histograms with their original bin edges."""
    top = histograms.max(initial=0.0)
    norm = LogNorm(top * 1e-5, top) if top > 0 else LogNorm(1e-6, 1.0)
    paired = len({label for label, _ in panels}) > 1
    nrows = (len(panels) + ncols - 1) // ncols
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(4.25 * ncols + 0.45, 3.9 * nrows + 0.65),
        sharex=True,
        sharey=True,
        squeeze=False,
        layout="constrained",
    )
    axes = axes.ravel()
    for ax, (label, frame), hist in zip(axes[: len(panels)], panels, histograms, strict=True):
        image = ax.pcolormesh(xe, ue, np.ma.masked_less_equal(hist, 0), cmap="magma", norm=norm)
        if frame.bucket is not None:
            for boundary in frame.bucket:
                ax.axvline(boundary, ls=":", lw=0.9, color=".6")
        if frame.bunch.resolved:
            for boundary in (frame.bunch.low, frame.bunch.high):
                ax.axvline(boundary, ls="--", lw=1.1, color=BLUE)
        else:
            ax.text(
                0.5,
                0.45,
                "Bunch window unresolved",
                transform=ax.transAxes,
                ha="center",
                fontsize=9,
                color=".4",
            )
        heading = f"Iteration {frame.iteration} · {frame.time_ps:.3f} ps"
        ax.set_title(f"{label}\n{heading}" if paired else heading, fontsize=10)
        ax.grid(False)
    for ax in axes[len(panels) :]:
        ax.set_visible(False)
    fig.supxlabel(XI_LABEL)
    fig.supylabel(r"Longitudinal momentum $u_z$")
    fig.colorbar(image, ax=list(axes[: len(panels)]), label="Charge per bin (pC)")
    population = "All radii" if all_radii else "r ≤ 2 µm"
    fig.suptitle(
        f"Leading nitrogen bunch · $u_z \\geq 1$ · {population}\n"
        "Main-bunch cut (blue dashed)   ·   Wake-period cut (grey dotted)",
        fontsize=14,
    )
    filename = (
        "02b_Longitudinal_phase_space_all_radii.png"
        if all_radii
        else "02_Longitudinal_phase_space.png"
    )
    finish(fig, folder / filename)
