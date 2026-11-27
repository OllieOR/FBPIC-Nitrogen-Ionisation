"""Figures for the double-injection radial-gap sweep."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import pandas as pd

METRICS = (
    ("01_Main_accelerated_charge", "Accelerated nitrogen charge",
     (("charge_pC", "Charge (pC)", 1), ("compact_charge_pC", "Charge within 2 µm (pC)", 1))),
    ("03_Mean_kinetic_energy", "Mean kinetic energy", (("mean_K_MeV", "Energy (MeV)", 1),)),
    ("04_Relative_energy_spread", "RMS energy spread",
     (("relative_rms_spread", "Relative spread (%)", 100),
      ("rms_spread_MeV", "Absolute spread (MeV)", 1))),
    ("05_Maximum_kinetic_energy", "Maximum kinetic energy",
     (("maximum_K_MeV", "Energy (MeV)", 1),)),
    ("06_Compact_fraction", "Near-axis charge fraction", (("compact_fraction", "Within 2 µm (%)", 100),)),
    ("07_RMS_divergence", "RMS divergence",
     (("rms_divergence_x_mrad", "x (mrad)", 1), ("rms_divergence_y_mrad", "y (mrad)", 1))),
    ("08_Normalised_emittance", "Normalised emittance",
     (("normalised_emittance_x_mm_mrad", "x (mm·mrad)", 1),
      ("normalised_emittance_y_mm_mrad", "y (mm·mrad)", 1))),
    ("09_Figure_of_merit", "Figure of merit",
     (("F_improved_pC_per_mm_mrad", "F (pC / mm·mrad)", 1),)),
)
COLOURS = {"N1": "#215a9a", "N2": "#ae4929"}
LINE_STYLES = ("-", "--")


def save(fig, path):
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def draw_evolution(folder, table, minimum_energy, percent, config):
    series = [
        (case, origin, style, group.sort_values("iteration"))
        for case, style in zip(table.case.unique(), LINE_STYLES, strict=True)
        for origin in COLOURS
        for group in [table.loc[table.case.eq(case) & table.origin.eq(origin)]]
    ]
    entrance = config["p_zmin"]
    regions = (
        (config["nitrogen_full_end"], config["nitrogen_full_end"] + config["nitrogen_taper_length"]),
        (config["second_start"], config["second_end"]),
    )
    diagnostics = (
        *METRICS,
        ("radial_cut_full_window", "Change from the full longitudinal window",
         (("charge_pC", "Δ charge (pC)", 1), ("rms_spread_MeV", "Δ RMS spread (MeV)", 1),
          ("normalised_emittance_x_mm_mrad", "Δ εₙ,x (mm·mrad)", 1),
          ("normalised_emittance_y_mm_mrad", "Δ εₙ,y (mm·mrad)", 1))),
    )
    for filename, title, metrics in diagnostics:
        fig, axes = plt.subplots(len(metrics), 1, figsize=(10.5, 2.5 + len(metrics) * 2.1),
                                 sharex=True, layout="constrained", squeeze=False)
        for ax, (column, ylabel, scale) in zip(axes.flat, metrics, strict=True):
            for low, high in regions:
                ax.axvspan((low - entrance) * 1e6, (high - entrance) * 1e6,
                           color="#d5ad60", alpha=.16, linewidth=0)
            for case, origin, style, group in series:
                y = group[column]
                if filename == "radial_cut_full_window":
                    y = y - group[f"before_{column}"]
                ax.plot(group.distance_from_entrance_um, y * scale, style, color=COLOURS[origin],
                        lw=1.5, label=f"{origin} · {case}")
            ax.set_ylabel(ylabel)
            if column == "compact_fraction":
                ax.set_ylim(0, 100)
            if "F_improved" in column and table[column].gt(0).any():
                ax.set_yscale("log")
            ax.grid(axis="y", alpha=.22)
        axes[0, 0].legend(ncols=2, frameon=False, fontsize=9)
        axes[-1, 0].set_xlabel("Laser position from plasma entrance (µm)")
        fig.suptitle(f"{title} · K ≥ {minimum_energy:g} MeV · gap charge ≤ {percent:g}%")
        save(fig, folder / f"{filename}.png")


def retained(sample, percent):
    limit = sample["limits"][percent]
    return sample["radius"] <= limit if np.isfinite(limit) else np.ones(len(sample["q"]), dtype=bool)


def maximum(samples, field, minimum):
    return max(float(s[field].max(initial=minimum)) for s in samples)


def draw_maps(path, histograms, x_edges, u_edges, xlabel, title, overlays=None):
    fig, axes = plt.subplots(1, len(histograms), figsize=(5.4 * len(histograms), 4.4),
                             sharex=True, sharey=True, layout="constrained", squeeze=False)
    maximum_charge = max(float(h[0].max(initial=0)) for h in histograms)
    scale = max(maximum_charge, 1e-15)
    norm = LogNorm(vmin=scale * 1e-5, vmax=scale)
    for index, (ax, (hist, sample, scope)) in enumerate(zip(axes.flat, histograms, strict=True)):
        image = ax.pcolormesh(x_edges, u_edges, np.ma.masked_less_equal(hist.T, 0),
                              cmap="magma", norm=norm)
        ax.set_title(f'{sample["case"]} · {scope}' if scope else sample["case"], fontsize=10)
        if not sample["resolved"]:
            ax.text(.5, .5, "Longitudinal window unresolved", transform=ax.transAxes, ha="center")
        if overlays is not None:
            for edge in overlays[index]:
                ax.axvline(edge, color="#00775b", lw=1.3)
    axes[0, 0].set_ylabel("Normalised longitudinal momentum, u_z")
    fig.supxlabel(xlabel)
    fig.suptitle(title)
    if maximum_charge > 0:
        fig.colorbar(image, ax=list(axes.flat), label="Charge per bin (pC)")
    save(fig, path)


def draw_phase(folder, iteration, samples, minimum_energy, percent):
    left = min(-14.0, *(float(s["xi"].min(initial=0)) for s in samples))
    x_edges = np.linspace(left - .2, 0.0, 151)
    u_edges = np.linspace(1.0, maximum(samples, "uz", 2.0) + 2, 161)
    for near in (False, True):
        histograms = []
        for sample in samples:
            if near:
                selections = [(sample["radius"] <= 2.0, "")]
            else:
                selections = [(np.ones(len(sample["q"]), dtype=bool), "full window"),
                              (retained(sample, percent), "after radial cut")]
            for selected, scope in selections:
                hist, _, _ = np.histogram2d(sample["xi"][selected], sample["uz"][selected],
                                            bins=(x_edges, u_edges), weights=sample["q"][selected])
                histograms.append((hist, sample, scope))
        tag = "r_le_2um" if near else "all_radii"
        subtitle = " · r ≤ 2 µm" if near else ""
        draw_maps(folder / f"phase_space_{iteration:05d}_{tag}.png", histograms,
                  x_edges, u_edges, "Position relative to the optical peak, ξ (µm)",
                  f"Longitudinal phase space · {iteration} · K ≥ {minimum_energy:g} MeV{subtitle} "
                  f"· gap charge ≤ {percent:g}%")


def draw_radial_map(folder, iteration, samples, minimum_energy, percent):
    r_high = maximum(samples, "radius", 2.0)
    r_edges = .25 * np.arange(2 + int(r_high / .25))
    mirrored_edges = np.r_[-r_edges[:0:-1], r_edges]
    u_edges = 1 + 3 * np.arange(2 + int((maximum(samples, "uz", 1.0) - 1) / 3))
    histograms = []
    limits = []
    for sample in samples:
        hist, _, _ = np.histogram2d(sample["radius"], sample["uz"], bins=(r_edges, u_edges),
                                    weights=sample["q"])
        histograms.append((np.concatenate((hist[::-1], hist), axis=0), sample, ""))
        limit = sample["limits"][percent]
        limits.append((-limit, limit) if np.isfinite(limit) else ())
    draw_maps(folder / f"radius_momentum_{iteration:05d}.png", histograms, mirrored_edges,
              u_edges, "Mirrored radius, ±r (µm)",
              f"Radius and momentum · {iteration} · K ≥ {minimum_energy:g} MeV · gap charge ≤ {percent:g}%",
              overlays=limits)


def draw_spectra(folder, iteration, samples, minimum_energy, percent):
    high = maximum(samples, "K", minimum_energy + 2)
    edges = np.arange(minimum_energy, high + 2, 2)
    if edges[-1] <= high:
        edges = np.r_[edges, edges[-1] + 2]
    fig, axes = plt.subplots(1, len(samples), figsize=(11, 4), sharex=True, sharey=True,
                             layout="constrained", squeeze=False)
    records = []
    for ax, sample in zip(axes.flat, samples, strict=True):
        after = retained(sample, percent)
        before = np.ones(len(sample["q"]), dtype=bool)
        for stage, keep, style in (("Full window", before, "--"), ("After radial cut", after, "-")):
            for origin, component in (("N_total", before), ("N1", sample["is_n1"]), ("N2", ~sample["is_n1"])):
                select = keep & component
                hist = np.histogram(sample["K"][select], bins=edges, weights=sample["q"][select])[0] / 2
                if origin == "N_total":
                    ax.stairs(hist, edges, color="#142f46" if stage == "Full window" else "#b05225",
                              linestyle=style, label=stage)
                records.extend(dict(case=sample["case"], iteration=iteration, selection=stage,
                                    origin=origin, energy_low_MeV=lo, energy_high_MeV=hi,
                                    dQ_dK_pC_per_MeV=q)
                               for lo, hi, q in zip(edges[:-1], edges[1:], hist, strict=True))
        ax.set_title(sample["case"])
        ax.legend(frameon=False)
        ax.set_xlabel("Kinetic energy (MeV)")
        ax.grid(axis="y", alpha=.2)
    axes[0, 0].set_ylabel("dQ/dK (pC/MeV)")
    fig.suptitle(f"Summed N1 + N2 spectra · {iteration} · gap charge ≤ {percent:g}%")
    save(fig, folder / "final_spectra.png")
    pd.DataFrame(records).to_csv(folder / "final_spectra.csv", index=False)
