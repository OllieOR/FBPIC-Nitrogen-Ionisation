"""Render the cleaned ionisation figures for a flat pre-K run."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, PowerNorm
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


def taper(ax, config, offset=0.):
    if "nitrogen_full_end" not in config:
        return
    start = config["nitrogen_full_end"] * 1e6 - offset
    length = config["nitrogen_taper_length"] * 1e6
    ax.axvspan(start, start + length, color="#d29a32", alpha=.18, lw=0)


def map_panel(density_ax, field_ax, line_ax, frame, label, config, limits):
    xlim, density_limit, field_limit, axis_limit = limits
    grid = edges(frame.xi), edges(frame.r)
    density = density_ax.pcolormesh(*grid, frame.ne/1e24, cmap="viridis", vmin=0, vmax=density_limit)
    field = field_ax.pcolormesh(*grid, frame.ez, cmap="RdBu_r", vmin=-field_limit, vmax=field_limit)
    distance = frame.laser_um - config["p_zmin"]*1e6
    heading = f"{frame.title(label)}\nLaser distance from entrance = {distance:.1f} µm"
    if frame.laser_peak_at_edge:
        heading += " · optical peak at mesh edge"
    density_ax.set_title(heading)
    field_ax.set_title(heading)
    for axis in (density_ax, field_ax):
        axis.set(xlim=xlim, ylim=(-12, 12), ylabel="Transverse position (µm)", facecolor="#e9ecef")
        axis.grid(False)
    line_ax.plot(frame.xi, frame.ez_axis, color=BLUE)
    line_ax.axhline(0, lw=.75, color=".55")
    line_ax.set(ylim=(-axis_limit, axis_limit), xlabel=XI_LABEL, xlim=xlim, ylabel="On-axis Eᶻ (GV/m)")
    for axis in (density_ax, field_ax, line_ax):
        taper(axis, config, offset=frame.laser_um)
        axis.axvline(0, ls=":", color=".6", lw=.8)
        if frame.bucket is not None:
            for boundary in frame.bucket:
                axis.axvline(boundary, ls="--", color=".57", lw=.8)
    return density, field


def highlight_electron(density_ax, field_ax, line_ax, position):
    """Project the particle onto the same x–z slice used by the wake maps."""
    if position is None or not np.isfinite(position["xi_um"]):
        note = "Tracked electron unavailable in this snapshot"
    else:
        xi, x = position["xi_um"], position["x_um"]
        left, right = field_ax.get_xlim()
        bottom, top = field_ax.get_ylim()
        in_xi = left <= xi <= right
        inside = in_xi and bottom <= x <= top
        if inside:
            for axis in (density_ax, field_ax):
                axis.scatter(xi, x, s=85, color="#f9ca33", edgecolor="#202020",
                             linewidth=1.15, zorder=8)
        if in_xi:
            line_ax.axvline(xi, color="#946200", lw=1.5, zorder=5)
        heading = "Tracked electron (projected)" if inside else "Tracked electron outside view"
        note = (f"{heading}\nξ = {xi:.2f} µm, x = {x:.2f} µm, r = {position['r_um']:.2f} µm"
                f"\nK = {position['energy_MeV']:.1f} MeV")
    for axis in (density_ax, field_ax):
        axis.text(.98, .96, note, transform=axis.transAxes, ha="right", va="top",
                  fontsize=9, zorder=9, bbox=dict(facecolor="white", edgecolor=".75", alpha=.92))


def wake_frames(stages, folder, *, tracked_positions=None):
    """Use shared physical axes and colour scales across the saved stages."""
    frames = [frame for _, rows in stages for frame, _, _ in rows]
    field_limit = max(1., *(np.percentile(np.abs(f.ez[np.abs(f.r) <= 12]), 99.5) for f in frames))
    axis_limit = max(1., *(np.max(np.abs(f.ez_axis)) for f in frames)) * 1.06
    xlim = shared_xi_limits(frames)
    reference = max(float(profile(cfg, cfg["p_zmin"])) for _, rows in stages for _, _, cfg in rows)
    limits = xlim, 5 * reference / 1e24, field_limit, axis_limit
    for name, rows in stages:
        count = len(rows)
        density_fig, density_axes = plt.subplots(count, 1, figsize=(9.5, 4.0*count + .4),
                                                sharex=True, squeeze=False, layout="constrained")
        field_fig, field_axes = plt.subplots(2, count, figsize=(9.5 if count == 1 else 6.1*count, 6.5),
                                             sharex=True, squeeze=False, layout="constrained")
        for density_ax, (field_ax, line_ax), (frame, label, config) in zip(density_axes[:, 0], field_axes.T, rows):
            density, field = map_panel(density_ax, field_ax, line_ax, frame, label, config, limits)
            if tracked_positions is not None:
                highlight_electron(density_ax, field_ax, line_ax, tracked_positions.get(frame.iteration))
        density_axes[-1, 0].set_xlabel(XI_LABEL)
        density_fig.colorbar(density, ax=list(density_axes[:, 0]), label="Electron density (10²⁴ m⁻³)", extend="max")
        field_fig.colorbar(field, ax=list(field_axes.ravel()), label="Mode-0 Eᶻ (GV/m)", extend="both")
        finish(density_fig, folder / f"density_{name}.png")
        finish(field_fig, folder / f"electric_field_{name}.png")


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


def trace(folder, filename, title, ylabel, table, columns, config):
    fig, (ax,) = summary_axes([ylabel], title, Z_LABEL)
    for (column, scale, label), color in zip(columns, (BLUE, ORANGE, "#197c73")):
        ax.plot(table.laser_z_um, table[column] * scale, color=color, lw=1.8, label=label)
    taper(ax, config)
    if len(columns) > 1:
        ax.legend(frameon=False)
    finish(fig, folder / filename)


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


def electron_figures(runs, folder, span=None):
    beam = {run.label: run.beam.loc[run.beam.selection.eq("beam")] for run in runs}
    quality = {}
    metrics = ("mean_K_MeV", "relative_rms_spread", "compact_fraction", "rms_divergence_x_mrad",
               "rms_divergence_y_mrad", "normalised_emittance_x_mm_mrad", "normalised_emittance_y_mm_mrad")
    for label, table in beam.items():
        clean = table.copy()
        clean.loc[~table.effective_macroparticles.ge(20), list(metrics)] = np.nan
        quality[label] = clean
    maximum = {run.label: run.maxima for run in runs}
    for name, title, tables, panels in (
        ("01_Main_accelerated_charge.png", "Main accelerated charge from nitrogen electrons (K ≥ 20 MeV)", beam,
         (("Total charge (pC)", "charge_pC", 1), ("Within 2 µm (pC)", "compact_charge_pC", 1))),
        ("03_Mean_kinetic_energy.png", "Main nitrogen bunch · mean kinetic energy (K ≥ 20 MeV)", quality,
         (("Mean energy (MeV)", "mean_K_MeV", 1),)),
        ("04_Relative_energy_spread.png", "Main nitrogen bunch · relative RMS energy spread (K ≥ 20 MeV)", quality,
         (("Relative RMS spread (%)", "relative_rms_spread", 100),)),
        ("05_Maximum_kinetic_energy.png", "Maximum kinetic energy", maximum,
         (("All saved forward electrons (MeV)", "maximum_saved_forward_K_MeV", 1),
          ("Main nitrogen bunch (MeV)", "bunch_maximum_K_MeV", 1))),
        ("06_Compact_fraction.png", "Main nitrogen bunch · near-axis charge fraction (K ≥ 20 MeV)", quality,
         (("Charge within 2 µm (%)", "compact_fraction", 100),)),
        ("07_RMS_divergence.png", "Main nitrogen bunch · RMS divergence (K ≥ 20 MeV)", quality,
         (("RMS angle x (mrad)", "rms_divergence_x_mrad", 1), ("RMS angle y (mrad)", "rms_divergence_y_mrad", 1))),
        ("08_Normalised_emittance.png", "Main nitrogen bunch · normalised emittance (K ≥ 20 MeV)", quality,
         (("Emittance x (mm·mrad)", "normalised_emittance_x_mm_mrad", 1),
          ("Emittance y (mm·mrad)", "normalised_emittance_y_mm_mrad", 1))),
    ):
        series_figure(folder / name, title, tables, panels, runs[0].config,
                      span=span, ylim=(-3., 105.) if name.startswith("06_") else None)
    series_figure(folder / "09_Figure_of_merit.png", "Main nitrogen bunch · figure of merit (K ≥ 20 MeV)", beam,
                  (("F (pC·MeV / mm·mrad)", "F_pC_MeV_per_mm_mrad", 1),),
                  runs[0].config, span=span, log_y=True)


def cut_comparison(runs, folder, span):
    fig, axes = summary_axes([f"{run.label}\nCharge (pC)" for run in runs],
                             "Sensitivity of nitrogen charge to the rear cut (K ≥ 20 MeV)",
                             "Distance from plasma entrance (µm)")
    for axis, run in zip(axes, runs, strict=True):
        current = run.beam.loc[run.beam.selection.eq("beam")]
        axis.plot(current.distance_from_entrance_um, current.charge_pC, color=BLUE, label="Main-bunch cut")
        if not run.sensitivity.empty:
            legacy = run.sensitivity.loc[run.sensitivity.selection.eq("wake period")]
            axis.plot(legacy.distance_from_entrance_um, legacy.charge_pC, color=ORANGE, ls="--",
                      label="Wake-period cut")
            offsets = run.sensitivity.pivot(index="iteration", columns="selection",
                                           values="charge_pC")
            distance = current.set_index("iteration").loc[offsets.index, "distance_from_entrance_um"]
            axis.fill_between(distance, offsets["rear cut +0.5 µm"], offsets["rear cut −0.5 µm"],
                              color=BLUE, alpha=.18, label="Rear cut ±0.5 µm")
        taper(axis, run.config, offset=run.entrance_um)
        if span is not None:
            axis.set_xlim(*span)
    axes[0].legend(frameon=False)
    finish(fig, folder / "10_Rear_cut_sensitivity.png")


def phase_space(groups, folder, *, all_radii=False):
    # Match the ionisation view and extend it when the long run requires it.
    panels = [(label, item) for label, row in groups.items() for item in row]
    points = [item.energetic_phase if all_radii else item.compact_phase for _, item in panels]
    left, upper = -28., 601.
    for (_, item), (_, uz, _) in zip(panels, points, strict=True):
        if item.frame.bucket is not None:
            left = min(left, item.frame.bucket[0] - 1.)
        if item.frame.bunch.resolved:
            left = min(left, item.frame.bunch.low - 1.)
        upper = max(upper, np.ceil(uz.max(initial=0.) / 50.) * 50. + 1.)
    xe, ue = np.linspace(left, 4., 181), np.linspace(1., upper, 201)
    histograms = []
    for xi, uz, q in points:
        histograms.append(np.histogram2d(xi, uz, (xe, ue), weights=q)[0].T)
    histograms = np.stack(histograms)
    ncols = len(next(iter(groups.values()))) if len(groups) > 1 else min(3, len(panels))
    phase_histograms([(label, item.frame) for label, item in panels], histograms, xe, ue, folder,
                     ncols=ncols, all_radii=all_radii)
    return dict(iterations=[item.frame.iteration for _, item in panels], case=[label for label, _ in panels],
                xi_edges_um=xe, uz_edges=ue, charge_pC=histograms)


def phase_histograms(panels, histograms, xe, ue, folder, *, ncols, all_radii=False):
    """Draw existing charge histograms with their original bin edges."""
    top = histograms.max(initial=0.)
    norm = LogNorm(top * 1e-5, top) if top > 0 else LogNorm(1e-6, 1.)
    paired = len({label for label, _ in panels}) > 1
    nrows = (len(panels) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.25*ncols + .45, 3.9*nrows + .65),
                             sharex=True, sharey=True, squeeze=False, layout="constrained")
    axes = axes.ravel()
    for ax, (label, frame), hist in zip(axes[:len(panels)], panels, histograms, strict=True):
        image = ax.pcolormesh(xe, ue, np.ma.masked_less_equal(hist, 0), cmap="magma", norm=norm)
        if frame.bucket is not None:
            for boundary in frame.bucket:
                ax.axvline(boundary, ls=":", lw=.9, color=".6")
        if frame.bunch.resolved:
            for boundary in (frame.bunch.low, frame.bunch.high):
                ax.axvline(boundary, ls="--", lw=1.1, color=BLUE)
        heading = f"Iteration {frame.iteration} · {frame.time_ps:.3f} ps"
        ax.set_title(f"{label}\n{heading}" if paired else heading, fontsize=10)
        ax.grid(False)
    for ax in axes[len(panels):]:
        ax.set_visible(False)
    fig.supxlabel(XI_LABEL)
    fig.supylabel(r"Longitudinal momentum $u_z$")
    fig.colorbar(image, ax=list(axes[:len(panels)]), label="Charge per bin (pC)")
    population = "All radii with K ≥ 20 MeV" if all_radii else "r ≤ 2 µm"
    fig.suptitle(f"Nitrogen longitudinal phase space · {population}\n"
                 "Main-bunch cut (blue dashed)   ·   Wake-period cut (grey dotted)", fontsize=14)
    filename = "02b_Longitudinal_phase_space_all_radii.png" if all_radii else "02_Longitudinal_phase_space.png"
    finish(fig, folder / filename)


def input_density(table, folder, config):
    fig, (ax,) = summary_axes(["Density (10²⁴ m⁻³)"], "Prescribed density profile",
                              "Laboratory position (µm)")
    for col, label, color, ls in (
        ("nitrogen_nuclei_m3", "Nitrogen nuclei", BLUE, "-"),
        ("pre_K_ne_m3", "Pre-K-shell reference", "#197c73", "-"),
        ("fully_stripped_ne_m3", "Fully stripped reference", ".45", "--"),
    ):
        ax.plot(table.z_um, table[col] / 1e24, label=label, color=color, ls=ls)
    taper(ax, config)
    ax.legend(frameon=False)
    finish(fig, folder / "03_Density_profile.png")


def cohort_figures(origins, history, seed, label, folder, config, suffix=""):
    trace(folder, f"02_Cohort_history{suffix}.png", f"{label} · nitrogen cohort selected at iteration {seed}",
          "Charge (pC)", history,
          [("Q_cumulative_observed_pC", 1, "Cumulative first observations"),
           ("Q_recorded_pC", 1, "Cohort charge recorded")], config)
    fig, (ax,) = summary_axes([f"Energy at iteration {seed} (MeV)"],
                              f"{label} · first observation and later energy",
                              "First observed laboratory z (µm)")
    valid = (origins.first_iteration >= 0) & ~origins.left_censored
    sample = origins[valid]
    if len(sample):
        z, k, q = sample.first_z_um, sample.K_at_selection_MeV, sample.charge_pC
        step = 5.
        lower = min(0., step * np.floor(z.min() / step))
        upper = max(165., step * np.ceil(z.max() / step))
        zedges = np.arange(lower, upper + step, step)
        kedges = np.linspace(0., k.max() * 1.01, 46)
        hist = np.histogram2d(z, k, (zedges, kedges), weights=q)[0]
        im = ax.pcolormesh(zedges, kedges, np.ma.masked_less_equal(hist.T, 0),
                           cmap="magma", norm=PowerNorm(.5), shading="flat")
        fig.colorbar(im, ax=ax, label="Charge per bin (pC)")
        profiles = np.full((3, len(zedges)-1), np.nan)
        for i, (lo, hi) in enumerate(zip(zedges[:-1], zedges[1:])):
            in_bin = (z >= lo) & ((z <= hi) if i == len(zedges)-2 else (z < hi))
            charge = q[in_bin].to_numpy()
            if charge.size and charge.sum()**2 / np.sum(charge**2) >= 20:
                energies = k[in_bin].to_numpy()
                order = np.argsort(energies)
                cdf = (np.cumsum(charge[order]) - .5*charge[order]) / charge.sum()
                profiles[:, i] = np.interp([.1, .5, .9], cdf, energies[order])
        centres = .5 * (zedges[:-1] + zedges[1:])
        ax.fill_between(centres, profiles[0], profiles[2], color="#e0f4ff", alpha=.25)
        ax.plot(centres, profiles[1], color="#e0f4ff", lw=2)
    else:
        ax.text(.5, .5, "No resolved first observations for this cohort",
                transform=ax.transAxes, ha="center")
    taper(ax, config)
    finish(fig, folder / f"01_Nitrogen_origins{suffix}.png")


def paired_input_density(runs, folder):
    profiles = {run.label: run.density.assign(distance_from_entrance_um=run.density.z_um-run.entrance_um)
                for run in runs}
    series_figure(folder / "03_Density_profile.png", "Prescribed density profiles", profiles,
                  (("Nitrogen nuclei (10²⁴ m⁻³)", "nitrogen_nuclei_m3", 1e-24),
                   ("Pre-K-shell reference (10²⁴ m⁻³)", "pre_K_ne_m3", 1e-24),
                   ("Fully stripped reference (10²⁴ m⁻³)", "fully_stripped_ne_m3", 1e-24)), runs[0].config)


def first_bucket_injected_charge(table, cuts, interval_steps, config, span, path):
    cut = cuts[0]
    selected = table[table.threshold_MeV.eq(cut)]
    columns = ("all_electrons_pC", "nitrogen_electrons_pC")
    first, last = max(0., span[0]), span[1]
    positive_distance = selected.laser_distance_um.loc[
        selected[list(columns)].gt(0.).any(axis=1) & selected.laser_distance_um.between(first, last)]
    if not positive_distance.empty:
        taper_end = (config["nitrogen_full_end"] + config["nitrogen_taper_length"] - config["p_zmin"]) * 1e6
        last = min(last, max(taper_end + 55., positive_distance.max() + 20.))
    fig, axes = plt.subplots(2, 1, figsize=(9.5, 6.7), sharex=True, layout="constrained")
    fig.suptitle(f"Newly observed first-bucket charge (K ≥ {cut:g} MeV)", fontsize=14)
    for axis, column, title in zip(axes, columns, ("All electrons", "Nitrogen K-shell electrons"), strict=True):
        for (name, rows), (color, marker) in zip(selected.groupby("case", sort=False),
                                                ((BLUE, "o"), (ORANGE, "s"), (TEAL, "^"), (PURPLE, "D"))):
            axis.plot(rows.laser_distance_um, rows[column], color=color, marker=marker,
                      label=name, lw=1.7, ms=3.4)
        axis.set_title(title, loc="left", fontsize=11, weight="semibold")
        axis.set(ylabel=f"Charge (pC / {interval_steps} steps)", xlim=(first, last), ylim=(0., None))
        axis.grid(True, axis="y", alpha=.16)
        axis.set_axisbelow(True)
        taper(axis, config, offset=config["p_zmin"]*1e6)
        if not selected[column].notna().any():
            axis.text(.5, .5, "No complete intervals with usable particle tracking",
                      transform=axis.transAxes, ha="center", fontsize=9)
    if not selected.empty:
        axes[0].legend(frameon=False)
    axes[-1].set_xlabel("Laser distance from plasma entrance at interval end (µm)")
    finish(fig, path)
