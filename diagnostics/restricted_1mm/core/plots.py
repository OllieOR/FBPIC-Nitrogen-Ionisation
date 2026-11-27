"""Shared four-way comparison styling."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE = "#28688c"
ORANGE = "#af6650"
TEAL = "#197c73"
PURPLE = "#7e4f92"
CASE_STYLES = ((BLUE, "-"), (ORANGE, "--"), (TEAL, "-."), (PURPLE, ":"))


def finish(fig, path):
    fig.savefig(path, dpi=190)
    plt.close(fig)


def taper(ax, config, offset=0.):
    if "nitrogen_full_end" not in config:
        return
    start = config["nitrogen_full_end"] * 1e6 - offset
    length = config["nitrogen_taper_length"] * 1e6
    ax.axvspan(start, start + length, color="#d29a32", alpha=.18, lw=0)


def summary_axes(labels, title, xlabel):
    fig, grid = plt.subplots(len(labels), 1, figsize=(8.8, 4.9 + 2.2*(len(labels)-1)),
                             sharex=True, squeeze=False, layout="constrained")
    axes = grid[:, 0]
    for axis, label in zip(axes, labels, strict=True):
        axis.set_ylabel(label)
        axis.grid(False, axis="x")
        axis.grid(True, axis="y", alpha=.16)
        axis.set_axisbelow(True)
    axes[0].set_title(title, fontsize=14, weight="normal")
    axes[-1].set_xlabel(xlabel)
    return fig, axes


def series_figure(path, title, tables, panels, config, *, span=None, ylim=None, log_y=False):
    fig, axes = summary_axes([label for label, _, _ in panels], title,
                             "Distance from plasma entrance (µm)")
    for ax, (_, column, scale) in zip(axes, panels, strict=True):
        for (label, table), (color, linestyle) in zip(tables.items(), CASE_STYLES[:len(tables)], strict=True):
            ax.plot(table.distance_from_entrance_um, table[column]*scale,
                    color=color, ls=linestyle, lw=1.8, label=label)
        taper(ax, config, offset=config["p_zmin"]*1e6)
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
        ("01_Laser_optical_energy.png", "Laser energy remaining",
         "energy_fraction_of_first_saved", "Optical energy (% of first saved value)", 100),
        ("02_Laser_spot_radius.png", "Laser spot size", "spot_radius_um", "Spot radius (µm)", 1),
        ("03_Laser_peak_field.png", "Peak laser field", "a_E_input_frequency", "Peak field a_E", 1),
    ):
        series_figure(folder / name, title, tables, [(ylabel, column, scale)], runs[0].config, span=span)
