"""Render the four-way diagnostic families on three matched panels."""

from dataclasses import dataclass

from core import plots, separatrix
from core.bunch import MIN_EFFECTIVE_COUNT
from core.fields import XI_LABEL, shared_xi_limits
from core.injection import density_table
from core.measurements import edges
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import pandas as pd

METRICS = (
    ("01_Main_accelerated_charge", "Accelerated nitrogen charge",
     (("Total charge (pC)", "charge_pC", 1), ("Within 2 µm (pC)", "compact_charge_pC", 1))),
    ("03_Mean_kinetic_energy", "Mean kinetic energy", (("Mean energy (MeV)", "mean_K_MeV", 1),)),
    ("04_Relative_energy_spread", "RMS energy spread",
     (("Relative spread (%)", "relative_rms_spread", 100), ("Absolute spread (MeV)", "rms_spread_MeV", 1))),
    ("05_Maximum_kinetic_energy", "Maximum kinetic energy", (("Maximum energy (MeV)", "maximum_K_MeV", 1),)),
    ("06_Compact_fraction", "Near-axis charge fraction", (("Charge within 2 µm (%)", "compact_fraction", 100),)),
    ("07_RMS_divergence", "RMS divergence",
     (("x (mrad)", "rms_divergence_x_mrad", 1), ("y (mrad)", "rms_divergence_y_mrad", 1))),
    ("08_Normalised_emittance", "Normalised emittance",
     (("x (mm·mrad)", "normalised_emittance_x_mm_mrad", 1),
      ("y (mm·mrad)", "normalised_emittance_y_mm_mrad", 1))),
    ("09_Figure_of_merit", "Mean-energy figure of merit",
     (("F (pC·MeV / mm·mrad)", "F_mean_pC_MeV_per_mm_mrad", 1),)),
)
XI_COLOUR = "#00775b"
EXCLUDED_COLOUR = "#b64b21"


@dataclass
class Panel:
    frame: object
    row: dict
    histogram: dict
    spectrum: tuple
    model: dict
    status: str
    markers: list


def histogram(x, y, charge, x_edges, y_edges):
    return x_edges, y_edges, np.histogram2d(x, y, (x_edges, y_edges), weights=charge)[0].T


def make_panel(frame, data, before, after, radius, row):
    xi, uz, q = data["z"] - frame.laser_um, data["uz"], data["q"]
    rear, front = frame.bunch.low, frame.bunch.high
    xe = .2 * np.arange(np.floor(min(-28., rear - 1) / .2), np.ceil(max(4., front + 1) / .2) + 1)
    shown = (uz >= 1.) & (xi >= xe[0]) & (xi <= xe[-1])
    ue = 1. + 3 * np.arange(2 + int(uz[shown].max(initial=1.) / 3))
    re = .25 * np.arange(2 + int(radius[before].max(initial=2.) / .25))
    energy = data["K"]
    ke = np.arange(20., np.floor(energy[before].max(initial=22.) / 2) * 2 + 4, 2)
    spectrum = (ke, np.histogram(energy[before], ke, weights=q[before])[0],
                np.histogram(energy[after], ke, weights=q[after])[0])
    maps = {
        "phase_all": histogram(xi[after], uz[after], q[after], xe, ue),
        "phase_near": histogram(xi[after & (radius <= 2)], uz[after & (radius <= 2)],
                                q[after & (radius <= 2)], xe, ue),
        "radial_momentum": histogram(radius[before], uz[before], q[before], re, ue),
        "radial_selection": histogram(xi[after], radius[after], q[after], xe, re),
        "radial_rejected": histogram(xi[before & ~after], radius[before & ~after], q[before & ~after], xe, re),
    }
    for axis in "xy":
        position, momentum = data[axis][after], data["u" + axis][after]
        px = max(.5, np.abs(position).max(initial=0))
        pu = max(.5, np.abs(momentum).max(initial=0))
        x_edges, u_edges = np.linspace(-px, px, 121), np.linspace(-pu, pu, 121)
        x, u, grid = histogram(position, momentum, q[after], x_edges, u_edges)
        maps[f"transverse_{axis}"] = (x, u, grid / ((x[1] - x[0]) * (u[1] - u[0])))

    model, status = separatrix.contours(frame)
    chosen = np.flatnonzero(after & (radius <= 2))
    chosen = chosen[np.lexsort((chosen, -uz[chosen], -xi[chosen]))[:5]]
    ids = data["id"]
    markers = [(int(ids[i]) if ids is not None else None, xi[i], uz[i], int(i)) for i in chosen]
    return Panel(frame, row, maps, spectrum, model, status, markers)


def grid(title, xlabel, ylabel):
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.7), sharex=True, sharey=True, layout="constrained")
    fig.suptitle(title, fontsize=15)
    fig.supxlabel(xlabel)
    fig.supylabel(ylabel)
    return fig, axes


def heading(panel):
    return f'{panel.row["case"]} · {panel.row["distance_from_entrance_um"]:.1f} µm'


def wake_maps(folder, panels, iteration, stage, limits):
    xlim, density_max, field_max, trace_max = limits
    files = (
        ("density", "Electron density", "Electron density (10²⁴ m⁻³)"),
        ("electric_field", "Longitudinal electric field", "Mode-0 E_z (GV/m)"),
        ("on_axis_field", "On-axis longitudinal field", "On-axis E_z (GV/m)"),
    )
    for key, title, unit in files:
        trace = key == "on_axis_field"
        density = key == "density"
        fig, axes = grid(f"{title} · {iteration:,} · {stage}", XI_LABEL,
                         unit if trace else "Transverse position (µm)")
        for ax, panel in zip(axes, panels, strict=True):
            f = panel.frame
            if trace:
                ax.plot(f.xi, f.ez_axis, color=plots.BLUE, lw=1.25)
                ax.axhline(0, color=".65", lw=.7)
                ax.set_ylim(-trace_max, trace_max)
            else:
                image = ax.pcolormesh(edges(f.xi), edges(f.r), f.ne / 1e24 if density else f.ez,
                                      vmin=0 if density else -field_max,
                                      vmax=density_max if density else field_max,
                                      cmap="viridis" if density else "RdBu_r", shading="flat")
                ax.set_ylim(-12, 12)
            if f.bunch.resolved:
                ax.axvspan(f.bunch.low, f.bunch.high, color=XI_COLOUR, alpha=.09, linewidth=0)
            ax.axvline(0, ls=":", color=".52", lw=.8)
            ax.set(title=heading(panel), xlim=xlim)
        if not trace:
            fig.colorbar(image, ax=list(axes), label=unit, extend="max" if density else "both")
        plots.finish(fig, folder / f"{key}_{iteration:05d}.png")


def log_norm(maximum):
    return LogNorm(maximum * 1e-5, maximum) if maximum > 0 else LogNorm(1e-6, 1.)


def phase_map(path, panels, key, title, xlabel, ylabel, *, limit=None):
    fig, axes = grid(title, xlabel, ylabel)
    data = [p.histogram[key] for p in panels]
    top = max(section[2].max(initial=0) for section in data)
    norm = log_norm(top)
    x_bounds = min(cell[0][0] for cell in data), max(cell[0][-1] for cell in data)
    y_bounds = min(cell[1][0] for cell in data), max(cell[1][-1] for cell in data)
    for ax, panel, (xe, ye, density) in zip(axes, panels, data, strict=True):
        image = ax.pcolormesh(xe, ye, np.ma.masked_less_equal(density, 0), cmap="magma_r", norm=norm)
        value = panel.row["radial_cut_um"]
        if limit == "vertical" and np.isfinite(value):
            ax.axvline(value, color=XI_COLOUR, lw=1.5, ls="--")
        if limit == "horizontal":
            _, _, excluded = panel.histogram["radial_rejected"]
            cols, rows = np.where(excluded.T > 0)
            ax.scatter((xe[cols] + xe[cols + 1]) / 2, (ye[rows] + ye[rows + 1]) / 2,
                       s=7, marker="s", color=EXCLUDED_COLOUR, linewidths=0, label="Excluded")
            if np.isfinite(value):
                ax.axhline(value, color=XI_COLOUR, lw=1.35, ls="--")
            if cols.size:
                ax.legend(frameon=False, loc="upper right", fontsize=8)
        if key.startswith("phase_") and panel.frame.bunch.resolved:
            for edge in (panel.frame.bunch.low, panel.frame.bunch.high):
                ax.axvline(edge, color=XI_COLOUR, lw=1, ls="--")
        if not panel.frame.bunch.resolved:
            ax.text(.5, .5, "Longitudinal window unresolved", transform=ax.transAxes, ha="center", fontsize=9)
        ax.set(title=heading(panel), xlim=x_bounds, ylim=y_bounds)
    if top > 0:
        unit = "Charge density (pC per µm per unit momentum)" if key.startswith("transverse") else "Charge per bin (pC)"
        fig.colorbar(image, ax=list(axes), label=unit)
    plots.finish(fig, path)


def plot_spectrum(panels, iteration, path, *, minimum=20.):
    fig, ax = plt.subplots(figsize=(8.8, 4.9), layout="constrained")
    records = []
    for panel, (colour, style) in zip(panels, plots.CASE_STYLES, strict=False):
        bins, before, after = panel.spectrum
        width = np.diff(bins)
        available = panel.frame.bunch.resolved
        ax.stairs(after / width if available else np.full_like(after, np.nan), bins, color=colour, linestyle=style,
                  label=panel.row["case"], lw=1.6)
        records.extend(dict(
            case=panel.row["case"], iteration=iteration, energy_low_MeV=lo, energy_high_MeV=hi,
            before_dQ_dK_pC_per_MeV=bf if available else np.nan,
            after_dQ_dK_pC_per_MeV=af if available else np.nan,
        ) for lo, hi, bf, af in zip(bins[:-1], bins[1:], before / width, after / width, strict=True))
    ax.set(title=f"Nitrogen bunch spectra · {iteration:,} · 0.1% radial gap", xlabel="Kinetic energy (MeV)",
           ylabel="dQ/dK (pC/MeV)")
    ax.set_xlim(minimum, max(minimum + 20., *(p.spectrum[0][-1] for p in panels)))
    ax.grid(axis="y", alpha=.18)
    ax.legend(frameon=False)
    plots.finish(fig, path)
    return records


def plot_evolution(folder, audit, tables, config):
    quality = {}
    for label, table in tables.items():
        good = table.copy()
        columns = [c for c in good if c.startswith(("rms_", "normalised_", "mean_K", "relative_rms", "compact_fraction"))]
        good.loc[~good.effective_macroparticles.ge(MIN_EFFECTIVE_COUNT), columns] = np.nan
        quality[label] = good
    for name, title, panels in METRICS:
        plots.series_figure(folder / f"{name}.png", f"{title} · forward nitrogen, K ≥ 20 MeV · 0.1% radial gap",
                            quality, panels, config, ylim=(-3, 105) if name.startswith("06_") else None,
                            log_y=name.startswith("09_"))
    quality = {}
    for label, table in tables.items():
        quality[label] = table.assign(
            charge_removed_pC=table.before_charge_pC - table.charge_pC,
            rms_change_MeV=table.rms_spread_MeV - table.before_rms_spread_MeV,
        )
    plots.series_figure(audit / "01_Radial_cut_effect.png", "Effect of the radial cut", quality,
                        (("Radial cut (µm)", "radial_cut_um", 1), ("Charge removed (pC)", "charge_removed_pC", 1),
                         ("Change in RMS spread (MeV)", "rms_change_MeV", 1)), config)
    plots.series_figure(audit / "02_Longitudinal_boundaries.png", "Leading-bunch window", tables,
                        (("Rear boundary ξ (µm)", "xi_rear_um", 1),
                         ("Front boundary ξ (µm)", "xi_front_um", 1)), config)
    offsets = {}
    for label, table in tables.items():
        offsets[label] = table.assign(rear_difference=table.charge_rear_plus_0p5_pC - table.charge_rear_minus_0p5_pC,
                                      front_difference=table.charge_front_plus_0p5_pC - table.charge_front_minus_0p5_pC)
    plots.series_figure(audit / "10_Longitudinal_cut_sensitivity.png", "Longitudinal cut sensitivity (±0.5 µm)",
                        offsets, (("Rear-edge charge change (pC)", "rear_difference", 1),
                                  ("Front-edge charge change (pC)", "front_difference", 1)), config)


def plot_injection(dest, runs, results):
    config = runs[0].config
    profiles = {
        run.label: pd.DataFrame(density_table(run.config)).assign(
            case=run.label, distance_from_entrance_um=lambda d: d.z_um - run.config["p_zmin"] * 1e6)
        for run in runs
    }
    pd.concat(profiles.values(), ignore_index=True).to_csv(dest / "prescribed_density_profiles.csv", index=False)
    plots.series_figure(dest / "03_Density_profile.png", "Prescribed electron density",
                        profiles, (("Pre-K density (10²⁴ m⁻³)", "pre_K_ne_m3", 1e-24),
                                   ("Fully stripped density (10²⁴ m⁻³)", "fully_stripped_ne_m3", 1e-24)), config)
    entries = {result[0].case.iloc[0]: result[2].rename(columns={"laser_distance_um": "distance_from_entrance_um"})
               for result in results}
    pd.concat(entries.values(), ignore_index=True).to_csv(dest / "first_qualified_nitrogen.csv", index=False)
    plots.series_figure(dest / "04_First_bunch_entry_charge.png", "First saved observations in the selected bunch",
                        entries, (("Newly observed charge (pC)", "newly_qualified_pC", 1),), config)

    origins = [result[3] for result in results if isinstance(result[3], pd.DataFrame)]
    histories = [result[4] for result in results if isinstance(result[4], pd.DataFrame)]
    notes = pd.DataFrame({"case": [run.label for run in runs], "cohort_status": [result[5] for result in results]})
    notes.to_csv(dest / "cohort_status.csv", index=False)
    if origins:
        pd.concat(origins, ignore_index=True).to_csv(dest / "cohort6000_first_recorded.csv", index=False)
        fig, axes = grid("Iteration 6,000 cohort · first saved positions", "First saved z (µm)",
                         "Charge per 2 µm bin (pC)")
        origin_tables = {table.case.iloc[0]: table for table in origins}
        for ax, run, (colour, _) in zip(axes, runs, plots.CASE_STYLES, strict=False):
            if run.label in origin_tables:
                source = origin_tables[run.label]
                keep = source.first_z_um.notna() & ~source.left_censored
                ax.hist(source.first_z_um[keep], bins=np.arange(0, 132, 2),
                        weights=source.charge_pC[keep], color=colour)
            else:
                ax.text(.5, .5, "History unavailable", transform=ax.transAxes, ha="center", fontsize=9)
            ax.set_title(run.label)
        plots.finish(fig, dest / "01_Nitrogen_origins.png")
        table = pd.concat(histories, ignore_index=True)
        table.to_csv(dest / "cohort6000_history.csv", index=False)
        tables = {label: group.assign(distance_from_entrance_um=group.laser_z_um - config["p_zmin"] * 1e6)
                  for label, group in table.groupby("case", sort=False)}
        plots.series_figure(dest / "02_Cohort_history.png", "Iteration 6,000 cohort · sampled history",
                            tables, (("Cumulative observed charge (pC)", "Q_cumulative_observed_pC", 1),), config)


def render(root, runs, results, stages):
    folders = {name: root / name for name in ("00_selection_check", "01_wake", "02_laser", "03_electrons",
                                               "04_injection", "05_separatrix", "06_energy_bands")}
    for path in folders.values():
        path.mkdir()
    audit, wake, optical, beam, injection, sep, bands = folders.values()
    subfolders = {
        key: beam / key for key in ("02_Longitudinal_phase_space", "10_Radial_selection",
                                    "11_Transverse_phase_space", "12_Spectra")
    }
    for path in subfolders.values():
        path.mkdir()

    config = runs[0].config
    tables = {run.label: result[0] for run, result in zip(runs, results, strict=True)}
    all_metrics = pd.concat(tables.values(), ignore_index=True)
    all_metrics.to_csv(beam / "radial_cut_beam_metrics.csv", index=False)
    all_metrics.loc[all_metrics.iteration.eq(max(stages))].to_csv(
        beam / "final_beam_summary_19950.csv", index=False)
    all_metrics.loc[all_metrics.iteration.isin(stages)].assign(stage=lambda d: d.iteration.map(stages)).to_csv(
        root / "matched_snapshots.csv", index=False)
    selection_fields = ["case", "iteration", "distance_from_entrance_um", "source_segment"]
    selection_fields.extend(c for c in all_metrics if c.startswith(
        ("xi_", "radial_", "max_gap_", "gap_charge_", "charge_rear_", "charge_front_")))
    all_metrics[selection_fields].to_csv(audit / "selection_history.csv", index=False)
    plot_evolution(beam, audit, tables, config)
    plots.laser_summary(runs, optical)
    pd.concat([run.laser for run in runs], ignore_index=True).to_csv(optical / "laser_evolution.csv", index=False)
    plot_injection(injection, runs, results)
    band_fields = [c for c in all_metrics if c.startswith(("F_band", "Q_K", "Q_fixed"))]
    all_metrics[["case", "iteration", "distance_from_entrance_um", *band_fields]].to_csv(
        bands / "band_metrics.csv", index=False)
    plots.series_figure(bands / "11_Band_limited_charge.png", "Charge in the best 20 MeV band", tables,
                        (("Above 100 MeV (pC)", "F_band_pC", 1), ("Above 150 MeV (pC)", "F_band_150_pC", 1)),
                        config)
    plots.series_figure(bands / "12_Fixed_band_thresholds.png", "Charge above fixed thresholds", tables,
                        (("K ≥ 100 MeV (pC)", "Q_K100_pC", 1), ("K ≥ 150 MeV (pC)", "Q_K150_pC", 1)), config)

    frames = [panel.frame for result in results for panel in result[1].values()]
    left, right = shared_xi_limits(frames)
    limits = ((max(-28., left), min(10., right)), 55.,
              max(1., *(np.percentile(np.abs(f.ez[abs(f.r) <= 12]), 99.5) for f in frames)),
              max(1., *(np.abs(f.ez_axis).max() for f in frames)) * 1.06)
    spectra, status = [], []
    for iteration, label in stages.items():
        panels = [result[1][iteration] for result in results]
        print(f"Rendering {iteration:,} · {label}", flush=True)
        wake_maps(wake, panels, iteration, label, limits)
        for key, title in (("phase_near", "Near-axis longitudinal phase space (r ≤ 2 µm)"),
                           ("phase_all", "Radially selected longitudinal phase space")):
            phase_map(subfolders["02_Longitudinal_phase_space"] / f"{key}_{iteration:05d}.png",
                      panels, key, f"{title} · {iteration:,}", XI_LABEL, "Normalised longitudinal momentum, u_z")
        phase_map(subfolders["10_Radial_selection"] / f"radius_momentum_{iteration:05d}.png",
                  panels, "radial_momentum", f"Radial-gap selection · {iteration:,}", "Radius (µm)",
                  "Normalised longitudinal momentum, u_z", limit="vertical")
        phase_map(subfolders["10_Radial_selection"] / f"xi_radius_{iteration:05d}.png",
                  panels, "radial_selection", f"Radial selection in the leading window · {iteration:,}",
                  XI_LABEL, "Radius (µm)", limit="horizontal")
        for axis in "xy":
            phase_map(subfolders["11_Transverse_phase_space"] / f"phase_{axis}_{iteration:05d}.png", panels,
                      f"transverse_{axis}", f"Transverse phase space · {iteration:,}", f"{axis} (µm)",
                      f"Normalised momentum, u_{axis}")
        spectra.extend(plot_spectrum(panels, iteration, subfolders["12_Spectra"] / f"spectra_{iteration:05d}.png"))
        separatrix.draw([(p.frame, p.model, p.status, p.markers, p.row["case"]) for p in panels],
                        sep / f"separatrix_{iteration:05d}.png", title=f"Frozen-wake separatrix · {iteration:,}",
                        common_range=True)
        status.extend(dict(iteration=iteration, case=p.row["case"], status=p.status) for p in panels)
    final = max(stages)
    plot_spectrum([result[1][final] for result in results], final,
                  bands / "13_Final_high_energy_spectra.png", minimum=100.)
    pd.DataFrame(spectra).to_csv(subfolders["12_Spectra"] / "spectral_histograms.csv", index=False)
    pd.DataFrame(status).to_csv(sep / "separatrix_status.csv", index=False)
    pd.DataFrame(spectra).loc[lambda d: d.iteration.eq(max(stages))].to_csv(
        subfolders["12_Spectra"] / "final_spectra_19950.csv", index=False)
