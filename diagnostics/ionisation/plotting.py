"""Plot the three figure sets from saved tables and selected snapshots."""

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, PowerNorm
import numpy as np
import pandas as pd

from diagnostics import SPECIES, XI_LABEL, profile, shared_xi_limits


plt.rcParams.update({
    "font.size": 12, "axes.titlesize": 13, "axes.labelsize": 13,
    "xtick.labelsize": 11, "ytick.labelsize": 11, "legend.fontsize": 11,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": .24, "figure.facecolor": "white",
    "axes.labelcolor": "#182433", "text.color": "#182433", "axes.edgecolor": "#6d7785",
})
POSITION = "laser_position_from_entrance_um"
ENTRANCE_LABEL = "Laser position from plasma entrance (µm)"
Z_LABEL = "Laboratory laser position (µm)"


def edges(x):
    return np.r_[x[0]-.5*(x[1]-x[0]), .5*(x[:-1]+x[1:]), x[-1]+.5*(x[-1]-x[-2])]


def shade_profile(ax, config, offset=0.):
    if "nitrogen_full_end" in config:
        start, length = config["nitrogen_full_end"], config["nitrogen_taper_length"]
    elif "downramp_start" in config:
        start, length = config["downramp_start"], config["downramp_length"]
    else:
        return
    start = start * 1e6 - offset
    ax.axvspan(start, start + length * 1e6, color="#d29a32", alpha=.18, lw=0)


def shade_restricted(axis):
    axis.axvspan(100, 110, color="#e3b255", alpha=.25, linewidth=0, zorder=0)


def input_profiles(configurations, path):
    fig, ax = plt.subplots(figsize=(10, 5.7), layout="constrained")
    ax.set_ylabel("Electron density (10²⁴ m⁻³)", fontsize=12)
    ax.set_xlabel("Laser position relative to plasma entrance (µm)", fontsize=12, labelpad=9)
    ax.tick_params(labelsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=.15)
    fig.suptitle("Prescribed plasma and input focus", fontsize=15)
    s = np.linspace(-25., 140., 1800)
    for case, color in (("Ionisation", "#28688c"), ("R8", "#c45435")):
        cfg = configurations[case]
        entrance = cfg.get("p_zmin", 0.) if case == "Ionisation" else cfg["ramp_start"]
        focus = cfg.get("z_foc", cfg.get("zf", 0.))
        f = np.clip(s / (cfg["ramp_length"] * 1e6), 0., 1.)
        if case == "Ionisation":
            density = cfg.get("helium_level_start", 1) * cfg["n_He"] + cfg["nitrogen_level_start"] * cfg["n_N"]
            f = np.sin(.5*np.pi*f)**2
            ax.plot(s, f*(2*cfg['n_He']+7*cfg['n_N'])/1.e24, color='.6', ls='--', lw=1.6, label='Fully stripped limit')
        else:
            density = cfg["n_e"]
            start = (cfg["downramp_start"] - entrance) * 1e6
            f *= 1-(1-cfg['lower_density_factor'])*np.clip((s-start)/(cfg['downramp_length']*1.e6), 0., 1.)
        ax.plot(s, f*density/1e24, color=color, lw=2.4, label=case+' initial')
        ax.axvline((focus-entrance)*1e6, color=color, ls=':', lw=1.5, label=case+' focus')
    ax.set(xlim=(-25., 140.), ylim=(0, None))
    ax.legend(frameon=False, fontsize=10)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def ion_bucket(root, case, first=None):
    table = pd.read_csv(root/"buckets.csv")
    loc = pd.read_csv(root/"laser.csv")[["iteration", "laser_z_um"]]
    table = table[table.population.eq("first_bucket") & table.species.eq("nitrogen_electrons")]
    result = table[table.selection.eq("beam")].merge(loc, on="iteration", validate="one_to_one")
    low = table.loc[table.selection.eq("energetic"), ["iteration", "charge_pC"]]
    result = result.merge(low.rename(columns={"charge_pC": "charge_above_5_pC"}),
                          on="iteration", validate="one_to_one")
    if case == "Uniform":
        counts = first[first.case.eq("Ionisation")]
    else:
        moments = pd.read_csv(root/"longitudinal.csv")
        counts = moments[moments.population.eq("first_bucket") & moments.species.eq("nitrogen_electrons")]
    result = result.merge(counts[["iteration", "charge_pC", "effective_macroparticles"]],
                          on="iteration", suffixes=("", "_validation"), validate="one_to_one")
    both = result.charge_pC.notna() & result.charge_pC_validation.notna()
    np.testing.assert_allclose(result.loc[both,"charge_pC"], result.loc[both,"charge_pC_validation"])
    result = result.drop(columns="charge_pC_validation")
    result["charge_5_to_20_pC"] = result.charge_above_5_pC - result.charge_pC
    if result.charge_5_to_20_pC.min() < -1e-10:
        raise ValueError(f"{case}: charge above 20 MeV exceeds the charge above 5 MeV.")
    result["case"] = case
    return result


def finish(fig, path):
    fig.savefig(path, dpi=190)
    plt.close(fig)


def wake_frames(rows, folder, *, split=False, name_by_iteration=True):
    """Render wake panels with common colour scales across cases and stages."""
    all_frames = [f for _, panels in rows for f, _, _ in panels]
    limit = max(1., *(np.percentile(np.abs(f.ez[np.abs(f.r) <= 12]), 99.5) for f in all_frames))
    axis_limit = max(1., *(np.max(np.abs(f.ez_axis)) for f in all_frames)) * 1.06
    default_xlim = min(f.xi[0] for f in all_frames), min(f.xi[-1] for f in all_frames)
    reference = max(float(profile(cfg, 0.)) for _, panels in rows for _, _, cfg in panels)
    for name, panels in rows:
        count = len(panels)
        xlim = default_xlim
        if split:
            xlim = shared_xi_limits(f for f, _, _ in panels)
            density_fig, density_axes = plt.subplots(count, 1, figsize=(9.5, 7),
                                                    sharex=True, squeeze=False, layout="constrained")
            density_axes = density_axes[:, 0]
            field_fig, field_axes = plt.subplots(2, count, figsize=(13, 6.5),
                                                sharex=True, squeeze=False, layout="constrained")
            density_fig.suptitle("Electron density")
            field_fig.suptitle("Longitudinal electric field")
        else:
            field_fig, axes = plt.subplots(3, count, figsize=(9.5 if count == 1 else 13, 8),
                                          sharex=True, squeeze=False, layout="constrained")
            density_fig, density_axes, field_axes = field_fig, axes[0], axes[1:]
        for density_ax, (field_ax, line_ax), (frame, label, config) in zip(
            density_axes, field_axes.T, panels
        ):
            grid = edges(frame.xi), edges(frame.r)
            density = density_ax.pcolormesh(*grid, frame.ne/1e24, cmap="viridis",
                                            vmin=0, vmax=5*reference/1e24)
            field = field_ax.pcolormesh(*grid, frame.ez, cmap="RdBu_r", vmin=-limit, vmax=limit)
            entrance = config.get("ramp_start", config.get("p_zmin", 0.)) * 1e6
            distance = frame.laser_um - entrance
            heading = f"{frame.title(label)}\nLaser distance from entrance = {distance:.1f} µm"
            density_ax.set_title(heading)
            if split:
                field_ax.set_title(heading)
                density_ax.set_ylabel("Transverse position (µm)")
            for axis in (density_ax, field_ax):
                axis.set(ylim=(-12, 12), facecolor="#e9ecef")
                axis.grid(False)
            line_ax.plot(frame.xi, frame.ez_axis, color="#28688c")
            line_ax.axhline(0, lw=.75, color=".55")
            line_ax.set(ylim=(-axis_limit, axis_limit), xlabel=XI_LABEL, xlim=xlim)
            for axis in (density_ax, field_ax, line_ax):
                shade_profile(axis, config, offset=frame.laser_um)
                axis.axvline(0, ls=":", color=".6", lw=.8)
                if frame.bucket is not None:
                    for boundary in frame.bucket:
                        axis.axvline(boundary, ls="--", color=".57", lw=.8)
        density_axes[0].set_ylabel("Transverse position (µm)")
        field_axes[0, 0].set_ylabel("Transverse position (µm)")
        field_axes[1, 0].set_ylabel("On-axis Eᶻ (GV/m)")
        density_fig.colorbar(density, ax=density_axes, label="Electron density (10²⁴ m⁻³)", extend="max")
        field_fig.colorbar(field, ax=field_axes[0], label="Mode-0 Eᶻ (GV/m)", extend="both")
        if split:
            density_axes[-1].set(xlim=xlim, xlabel=XI_LABEL)
            suffix = f"{panels[0][0].iteration:05}" if name_by_iteration else name
            finish(density_fig, folder / f"density_{suffix}.png")
            finish(field_fig, folder / f"electric_field_{suffix}.png")
        else:
            finish(field_fig, folder / f"wake_{name}.png")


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


def summary_plot(path, title, traces, *, x=POSITION, xlabel=ENTRANCE_LABEL,
                 xlim=(0, 535), ylim=None, shade_taper=False):
    """Use one figure per diagnostic, with paired components where appropriate."""
    fig, axes = summary_axes([label for _, _, label, _ in traces], title, xlabel)
    for axis, (table, column, _, scale) in zip(axes, traces, strict=True):
        for label, group in table.groupby("case", sort=False):
            baseline = label in ("Ionisation", "Uniform")
            name = "Uniform ionisation" if label == "Uniform" else label
            axis.plot(group[x], group[column]*scale, color="#1f77b4" if baseline else "#d55e00",
                      ls="-" if baseline else "--", lw=1.9, label=name)
        if shade_taper:
            shade_restricted(axis)
        if xlim is not None:
            axis.set_xlim(*xlim)
        if ylim is not None:
            axis.set_ylim(*ylim)
    if len(axes[0].lines) > 1:
        axes[0].legend(loc="best", frameon=False)
    finish(fig, path)


def laser_summary(table, label, folder):
    table = table.assign(case=label)
    for name, title, column, ylabel, scale in (
        ("01_Laser_optical_energy.png", "Laser energy remaining",
         "energy_fraction_of_first_saved", "Optical energy (% of first saved value)", 100),
        ("02_Laser_spot_radius.png", "Laser spot size", "spot_radius_um", "Spot radius (µm)", 1),
        ("03_Laser_peak_field.png", "Peak laser field", "a_E_input_frequency", "Peak field a_E", 1),
    ):
        summary_plot(folder / name, title, [(table, column, ylabel, scale)],
                     x="laser_z_um", xlabel=Z_LABEL, xlim=None)


def r8_scalar_figures(data, laser_dir, beam_dir, injection_dir, beam, configurations):
    """Plot distinct R8 comparison diagnostics as separate figures."""
    input_profiles(configurations, injection_dir / "01_Input_profiles.png")

    laser = pd.read_csv(data / "laser.csv")
    laser.loc[laser.boundary_flag, ["spot_radius_um", "energy_remaining_percent"]] = np.nan
    maximum = pd.read_csv(data / "maximum_energy.csv")
    quality = beam.loc[beam.population.eq("first_bucket")].copy()
    quality["rms_transverse_um"] = np.hypot(quality.rms_x_um, quality.rms_y_um)
    columns = ["mean_K_MeV", "relative_rms_spread", "compact_fraction",
               "rms_divergence_x_mrad", "rms_divergence_y_mrad", "rms_transverse_um"]
    quality.loc[(quality.effective_macroparticles < 20) | ~quality.coordinate_valid, columns] = np.nan

    summary_plot(laser_dir / "01_Laser_optical_energy.png", "Laser energy remaining",
                 [(laser, "energy_remaining_percent", "Optical energy (% of first saved value)", 1)])
    summary_plot(laser_dir / "02_Laser_spot_radius.png", "Laser spot size",
                 [(laser, "spot_radius_um", "Spot radius (µm)", 1)])
    summary_plot(beam_dir / "01_Main_accelerated_charge.png", "Main accelerated charge (K ≥ 20 MeV)",
                 [(beam.loc[beam.population.eq(population)], "charge_pC", label, 1)
                  for population, label in (("first_bucket", "Selected charge (pC)"),
                                            ("first_bucket_compact", "Within 2 µm (pC)"))])
    summary_plot(beam_dir / "03_Mean_kinetic_energy.png", "Main population · mean kinetic energy (K ≥ 20 MeV)",
                 [(quality, "mean_K_MeV", "Mean energy (MeV)", 1)])
    summary_plot(beam_dir / "04_Relative_energy_spread.png", "Main population · relative RMS energy spread (K ≥ 20 MeV)",
                 [(quality, "relative_rms_spread", "Relative RMS spread (%)", 100)])
    summary_plot(beam_dir / "05_Maximum_kinetic_energy.png", "Maximum kinetic energy of all saved forward electrons",
                 [(maximum, "maximum_K_MeV", "Maximum energy (MeV)", 1)])
    summary_plot(beam_dir / "06_Compact_fraction.png", "Main population · near-axis charge fraction (K ≥ 20 MeV)",
                 [(quality, "compact_fraction", "Within 2 µm (%)", 100)], ylim=(-3, 105))
    summary_plot(beam_dir / "07_RMS_divergence.png", "Main population · RMS divergence (K ≥ 20 MeV)",
                 [(quality, "rms_divergence_x_mrad", "RMS angle x (mrad)", 1),
                  (quality, "rms_divergence_y_mrad", "RMS angle y (mrad)", 1)])
    summary_plot(beam_dir / "08_RMS_beam_size.png", "Main population · RMS transverse size (K ≥ 20 MeV)",
                 [(quality, "rms_transverse_um", "RMS beam size (µm)", 1)], ylim=(0, None))


def restricted_injection(rest, folder):
    density = pd.read_csv(rest / "density.csv")
    release = pd.read_csv(rest / "release_history.csv")
    release = release.loc[~release.left_censored]
    fig, (ax,) = summary_axes(["Density (10²⁴ m⁻³)"], "Prescribed restricted density profile",
                              "Laboratory position (µm)")
    ax.plot(density.z_um, density.nN_m3/1e24, color="#1f77b4", label="Nitrogen nuclei")
    ax.plot(density.z_um, (2*density.nHe_m3 + 5*density.nN_m3)/1e24, color="#197c73",
            label="Pre-K-shell reference")
    ax.plot(density.z_um, density.full_ne_m3/1e24, color="#737b86", ls="--",
            label="Fully stripped reference")
    ax.set_xlim(0, 165)
    shade_restricted(ax)
    ax.legend(loc="best", frameon=False)
    finish(fig, folder / "01_Density_profile.png")

    fig, (ax,) = summary_axes(["Newly observed charge (pC per saved interval)"],
                              "Newly observed nitrogen charge", "Distance from plasma entrance (µm)")
    ax.plot(release.laser_z_um, release.Q_first_observed_pC, marker="o", ms=4, color="#d55e00")
    ax.set_xlim(0, 165)
    shade_restricted(ax)
    finish(fig, folder / "03_Nitrogen_release.png")


def restricted_scalar_figures(base, rest, laser_dir, beam_dir, injection_dir, first):
    restricted_injection(rest, injection_dir)
    runs = (("Uniform", base), ("Restricted", rest))
    laser = pd.concat([pd.read_csv(root / "laser.csv").assign(case=name)
                       for name, root in runs], ignore_index=True)
    laser.loc[laser.boundary_flag, ["spot_radius_um", "energy_fraction_of_first_saved"]] = np.nan
    for name, title, column, ylabel, scale in (
        ("01_Laser_optical_energy.png", "Laser energy remaining",
         "energy_fraction_of_first_saved", "Optical energy (% of first saved value)", 100),
        ("02_Laser_spot_radius.png", "Laser spot size", "spot_radius_um", "Spot radius (µm)", 1),
    ):
        summary_plot(laser_dir / name, title, [(laser, column, ylabel, scale)],
                     x="laser_z_um", xlabel=Z_LABEL, shade_taper=True)

    beam = pd.concat([ion_bucket(root, name, first) for name, root in runs],
                     ignore_index=True)
    quality = beam.copy()
    metrics = ["mean_K_MeV", "rms_spread_MeV", "relative_rms_spread", "rms_x_um", "rms_y_um",
               "normalised_emittance_x_mm_mrad", "normalised_emittance_y_mm_mrad",
               "rms_divergence_x_mrad", "rms_divergence_y_mrad"]
    quality.loc[~quality.effective_macroparticles.ge(20), metrics] = np.nan
    for name, title, table, column, ylabel, scale in (
        ("01_Main_accelerated_charge.png", "Main accelerated charge from nitrogen electrons (K ≥ 20 MeV)",
         beam, "charge_pC", "Charge (pC)", 1),
        ("03_Low_energy_tail.png", "Low-energy nitrogen tail in the selected window (5 ≤ K < 20 MeV)",
         beam, "charge_5_to_20_pC", "Charge (pC)", 1),
        ("04_Mean_kinetic_energy.png", "Main nitrogen population · mean kinetic energy (K ≥ 20 MeV)",
         quality, "mean_K_MeV", "Mean energy (MeV)", 1),
        ("05_Absolute_energy_spread.png", "Main nitrogen population · absolute RMS energy spread (K ≥ 20 MeV)",
         quality, "rms_spread_MeV", "RMS spread (MeV)", 1),
        ("06_Relative_energy_spread.png", "Main nitrogen population · relative RMS energy spread (K ≥ 20 MeV)",
         quality, "relative_rms_spread", "Relative RMS spread (%)", 100),
    ):
        summary_plot(beam_dir / name, title, [(table, column, ylabel, scale)],
                     x="laser_z_um", shade_taper=True)
    for name, title, columns, labels in (
        ("07_RMS_beam_size.png", "Main nitrogen population · RMS beam size (K ≥ 20 MeV)",
         ("rms_x_um", "rms_y_um"), ("RMS size x (µm)", "RMS size y (µm)")),
        ("08_Normalised_emittance.png", "Main nitrogen population · normalised emittance (K ≥ 20 MeV)",
         ("normalised_emittance_x_mm_mrad", "normalised_emittance_y_mm_mrad"),
         ("Emittance x (mm·mrad)", "Emittance y (mm·mrad)")),
        ("09_RMS_divergence.png", "Main nitrogen population · RMS divergence (K ≥ 20 MeV)",
         ("rms_divergence_x_mrad", "rms_divergence_y_mrad"), ("RMS angle x (mrad)", "RMS angle y (mrad)")),
    ):
        summary_plot(beam_dir / name, title, [(quality, col, label, 1)
                                             for col, label in zip(columns, labels, strict=True)],
                     x="laser_z_um", shade_taper=True)

    slices = pd.concat([pd.read_csv(root / "final_slices.csv")
                        .assign(case=name) for name, root in runs], ignore_index=True)
    slices.loc[~slices.curve_shown, "mean_K_MeV"] = np.nan
    for name, title, column, label in (
        ("10_Final_slice_charge_density.png", "Final main nitrogen population · longitudinal charge density (K ≥ 20 MeV)",
         "charge_density_pC_per_um", "Charge density (pC/µm)"),
        ("11_Final_slice_mean_energy.png", "Final main nitrogen population · slice mean energy (K ≥ 20 MeV)",
         "mean_K_MeV", "Mean energy (MeV)"),
    ):
        summary_plot(beam_dir / name, title, [(slices, column, label, 1)],
                     x="xi_centre_um", xlabel=XI_LABEL, xlim=(-18, -4))


def beam_summary(root, laser, label, folder, config):
    data = pd.read_csv(root / "buckets.csv")
    data = data[(data.population == "first_bucket") & (data.species == SPECIES[1])].copy()
    numeric = ("charge_pC", "mean_K_MeV", "rms_spread_MeV", "relative_rms_spread",
               "normalised_emittance_x_mm_mrad", "normalised_emittance_y_mm_mrad")
    data.loc[data.selection_status == "unresolved", list(numeric)] = np.nan
    data = data.merge(laser[["iteration", "laser_z_um"]], on="iteration", validate="many_to_one")
    beam = data[data.selection == "beam"]
    tail = data[data.selection == "energetic"]
    if beam.empty or tail.empty or set(beam.energy_cut_MeV) != {20.} or set(tail.energy_cut_MeV) != {5.}:
        raise ValueError(f"{label}: expected saved main-population nitrogen rows at the 5 and 20 MeV cuts.")
    fig, ax = plt.subplots(4, 1, figsize=(9.1, 9.2), sharex=True, layout="constrained")
    ax[0].plot(tail.laser_z_um, tail.charge_pC, color=".50", label="K ≥ 5 MeV")
    ax[0].plot(beam.laser_z_um, beam.charge_pC, color="#28688c", label="K ≥ 20 MeV")
    ax[0].legend()
    x = beam.laser_z_um.to_numpy()
    mean, rms = beam.mean_K_MeV.to_numpy(), beam.rms_spread_MeV.to_numpy()
    ax[1].plot(x, mean, color="#28688c", label="Mean")
    ax[1].fill_between(x, mean-rms, mean+rms, color="#28688c", alpha=.17, label="±1 RMS")
    ax[1].legend()
    ax[2].plot(x, beam.relative_rms_spread * 100, color="#28688c")
    ax[3].plot(x, beam.normalised_emittance_x_mm_mrad, color="#28688c", label="x")
    ax[3].plot(x, beam.normalised_emittance_y_mm_mrad, color="#af6650", label="y")
    ax[3].legend()
    for axis, ylabel in zip(ax, ("Charge (pC)", "Energy (MeV)", "RMS spread (%)", "Norm. ε (mm mrad)")):
        axis.set_ylabel(ylabel)
        shade_profile(axis, config)
    ax[-1].set_xlabel(Z_LABEL)
    fig.suptitle(f"{label} · main accelerated nitrogen population")
    ax[0].set_title("Main accelerated charge")
    finish(fig, folder / "01_Main_accelerated_beam.png")


def injection(root, label, folder):
    uniform_origins(root, folder / "01_Uniform_nitrogen_origins.png")
    table = pd.read_csv(root / "cohort_history.csv")
    table = table[table.iteration <= 6000]
    fig, ax = plt.subplots(figsize=(9, 4.4), layout="constrained")
    ax.plot(table.laser_z_um, table.Q_cumulative_observed_pC, color="#28688c", label="Cumulative first observations")
    ax.plot(table.laser_z_um, table.Q_recorded_pC, color="#af6650", label="Cohort charge recorded")
    ax.set(xlabel=Z_LABEL, ylabel="Charge (pC)", title=f"{label} · nitrogen cohort selected at iteration 6000")
    ax.legend()
    finish(fig, folder / "02_Cohort_history.png")


def phase_space(groups, folder, x_edges, u_edges):
    # One scale for every case and propagation stage in this figure.
    histograms = [(label, species, snapshot.frame, snapshot.histogram)
                  for label, species, snapshots in groups for snapshot in snapshots]
    top = max(item[3].max() for item in histograms)
    norm = LogNorm(top*1e-5, top) if top > 0 else LogNorm(1e-6, 1.)
    count = len(groups)
    fig, axes = plt.subplots(count, len(groups[0][2]), figsize=(12.8, 3.6*count + .9),
                             squeeze=False, sharex=True, sharey=True, layout="constrained")
    for axis, (label, species, frame, h) in zip(axes.flat, histograms):
        image = axis.pcolormesh(x_edges, u_edges, np.ma.masked_less_equal(h, 0), cmap="magma", norm=norm)
        if frame.bucket is not None:
            for boundary in frame.bucket:
                axis.axvline(boundary, ls="--", lw=.8, color=".6")
        population = "N electrons" if species == SPECIES[1] else "electrons"
        axis.set_title(f"{label} · {population}\nIteration {frame.iteration} · {frame.time_ps:.3f} ps", fontsize=10)
        axis.grid(False)
    fig.supxlabel(XI_LABEL)
    fig.supylabel(r"Longitudinal momentum $u_z$")
    fig.colorbar(image, ax=axes, label="Charge per bin (pC)")
    fig.suptitle("Longitudinal phase space · r ≤ 2 µm")
    finish(fig, folder / "02_Longitudinal_phase_space.png")


def uniform_origins(root, path):
    summary = pd.read_csv(root / "origin_quantiles.csv")
    with np.load(root / "origin_histogram.npz") as saved:
        z_edges, energy = saved["z_edges"], saved["energy_edges"]
        charge = saved["charge"]
    fig, ax = plt.subplots(figsize=(9.1, 5.2), layout="constrained")
    ax.set(title="Uniform ionisation · first observation and later energy",
           xlabel="First observed laboratory z (µm)", ylabel="Energy at iteration 6000 (MeV)")
    image = ax.pcolormesh(z_edges, energy, np.ma.masked_less_equal(charge.T, 0), cmap="magma",
                          norm=PowerNorm(.5), shading="flat")
    fig.colorbar(image, ax=ax, label="Charge per bin (pC)")
    columns = ["K_p10_MeV", "K_median_MeV", "K_p90_MeV"]
    summary.loc[~summary.curve_shown, columns] = np.nan
    col = "#e0f4ff"
    ax.fill_between(summary.z_center_um.to_numpy(), summary.K_p10_MeV.to_numpy(),
                    summary.K_p90_MeV.to_numpy(), color=col, alpha=.20, label="10–90% of charge")
    ax.plot(summary.z_center_um, summary.K_median_MeV, color=col, lw=2, label="Charge-weighted median")
    ax.legend()
    fig.savefig(path, dpi=210)
    plt.close(fig)
