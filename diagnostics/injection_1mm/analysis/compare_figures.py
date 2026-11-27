"""Two 1-mm double-injection comparisons, preserving the complete-leading folder aesthetics.

Electron properties are ONLY particle-defined leading bunch, K>=20 MeV;
wake/separatrix plots are physical context and never define beam membership.
"""

from pathlib import Path
import importlib.util
import h5py
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from scipy.ndimage import gaussian_filter1d
from scipy.constants import e
from .reader import STAGES, PLOT_STAGES, selected, SOURCE_NAMES, read_population
from .core import measurements, particles, separatrix
from .core.fields import XI_LABEL, shared_xi_limits
from .figures import save

STYLE = {
    "20% N1": ("#28688c", "-"),
    "20% N2": ("#197c73", "--"),
    "20% total": ("#508f90", ":"),
    "5% N1": ("#cb7733", "-"),
    "5% N2": ("#9254a6", "--"),
    "5% total": ("#c89a56", ":"),
}


def shade(ax):
    ax.axvspan(100, 110, color="#d29a32", alpha=0.12, lw=0)
    ax.axvspan(175, 205, color="#7e4f92", alpha=0.09, lw=0)
    ax.set_xlim(0, 1000)
    ax.grid(axis="y", alpha=0.17)
    ax.set_axisbelow(True)


def cases(runs, include_double_total=False):
    if len(runs) != 2 or not all(r.is_double for r in runs):
        raise ValueError("Expected 20% and 5% double injection runs with N1 and N2")
    specs = [
        ("20% N1", runs[0], "N1"),
        ("20% N2", runs[0], "N2"),
        ("5% N1", runs[1], "N1"),
        ("5% N2", runs[1], "N2"),
    ]
    if include_double_total:
        specs.insert(2, ("20% total", runs[0], "N_total"))
        specs.append(("5% total", runs[1], "N_total"))
    return specs


def curves(runs, dest):
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    spec = [
        (
            "01_Leading_charge.png",
            "Selected energetic leading-bunch charge",
            [("Q (pC)", "charge_pC", 1), ("Q at r ≤ 2 µm (pC)", "compact_charge_pC", 1)],
        ),
        (
            "02_Energy.png",
            "Energy of the selected leading population",
            [("Mean K (MeV)", "mean_K_MeV", 1), ("Maximum K (MeV)", "maximum_K_MeV", 1)],
        ),
        (
            "03_Energy_spread.png",
            "Leading-bunch energy spread",
            [
                ("Relative RMS (%)", "relative_rms_spread", 100),
                ("Absolute RMS (MeV)", "rms_spread_MeV", 1),
            ],
        ),
        (
            "04_RMS_transverse_size.png",
            "Selected bunch RMS transverse size",
            [("σx (µm)", "rms_x_um", 1), ("σy (µm)", "rms_y_um", 1)],
        ),
        (
            "05_Normalised_emittance.png",
            "Selected bunch normalised emittance",
            [
                ("εn,x (mm mrad)", "normalised_emittance_x_mm_mrad", 1),
                ("εn,y (mm mrad)", "normalised_emittance_y_mm_mrad", 1),
            ],
        ),
        (
            "06_Divergence.png",
            "RMS angular spread",
            [
                ("σx′ (mrad)", "rms_divergence_x_mrad", 1),
                ("σy′ (mrad)", "rms_divergence_y_mrad", 1),
            ],
        ),
        (
            "07_Compact_fraction.png",
            "Selected charge contained near the axis",
            [("Within r ≤ 2 µm (%)", "compact_fraction", 100)],
        ),
    ]
    names = cases(runs)
    for filename, title, panels in spec:
        fig, axs = plt.subplots(
            len(panels),
            1,
            figsize=(10, 3.3 * len(panels) + 1),
            sharex=True,
            squeeze=False,
            layout="constrained",
        )
        for ax, (ylabel, col, scale) in zip(axs[:, 0], panels):
            for name, run, origin in names:
                tab = run.scope(origin, threshold=20.0)
                y = tab[col] * scale
                if col not in ("charge_pC", "compact_charge_pC", "maximum_K_MeV"):
                    y = y.where(tab.effective_macroparticles >= 20)
                ax.plot(
                    tab.distance_from_entrance_um,
                    y,
                    label=name,
                    color=STYLE[name][0],
                    ls=STYLE[name][1],
                    lw=1.7,
                )
            ax.set_ylabel(ylabel)
            shade(ax)
        axs[0, 0].legend(frameon=False, fontsize=9, ncol=2)
        axs[-1, 0].set_xlabel("Laser propagation from plasma entrance (µm)")
        fig.suptitle(title + " · particle-selected leading bunch, K ≥ 20 MeV", fontsize=12)
        save(fig, dest / filename)
    from .energy import plot_high_energy

    series = [(label, run, origin, STYLE[label]) for label, run, origin in names]
    plot_high_energy(series, dest, shade)


def laser(runs, dest):
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    metrics = [
        (
            "01_Laser_optical_energy.png",
            "Optical energy (% of first saved)",
            "energy_fraction_of_first_saved",
            100,
        ),
        ("02_Laser_spot_radius.png", "Laser spot radius (µm)", "spot_radius_um", 1),
        ("03_Laser_peak_field.png", "Peak a_E", "a_E_input_frequency", 1),
    ]
    for filename, ylabel, col, scale in metrics:
        fig, ax = plt.subplots(figsize=(9.8, 5.2), layout="constrained")
        for run, name in zip(runs, ("20% N1", "5% N1")):
            t = run.laser_full
            ax.plot(
                t.distance_from_entrance_um,
                t[col] * scale,
                label=run.label,
                color=STYLE[name][0],
                ls=STYLE[name][1],
                lw=1.8,
            )
        ax.set(
            xlabel="Laser propagation from entrance (µm)",
            ylabel=ylabel,
            title=ylabel + " · 20% vs 5% N1 double-injection runs",
        )
        shade(ax)
        ax.legend(frameon=False)
        save(fig, dest / filename)
    pd.concat([r.laser_full.assign(case=r.label) for r in runs]).to_csv(
        dest / "laser_two_runs.csv", index=False
    )


def wake(runs, dest, *, do_separatrix=True):
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    items = []
    fields = []
    rows = []
    for it in STAGES:
        if not all(it in r.panels for r in runs):
            continue
        frames = [r.panels[it].frame for r in runs]
        for f in frames:
            if f.ne is None or f.ez is None:
                raise ValueError("Wake figures require the context field scan")
        items.extend(frames)
        fields.append((it, frames))
        for r, f in zip(runs, frames):
            rows.append(
                dict(
                    case=r.label,
                    iteration=it,
                    laser_z_um=f.laser_um,
                    leading_status=f.bunch.status,
                    rear_xi_um=f.bunch.low,
                    front_xi_um=f.bunch.high,
                )
            )
    if not fields:
        raise ValueError("No common wake snapshots to compare")
    density_vmax = max(float(np.percentile(f.ne[np.abs(f.r) <= 12], 99.5)) / 1e24 for f in items)
    ez_vmax = max(float(np.percentile(np.abs(f.ez[np.abs(f.r) <= 12]), 99.5)) for f in items)
    axis_max = max(float(np.max(np.abs(f.ez_axis))) for f in items) * 1.06
    xlim = shared_xi_limits(items)
    from .core.measurements import edges

    for it, frames in fields:
        fig, axs = plt.subplots(3, 2, figsize=(12.7, 10.3), sharex=True, layout="constrained")
        for j, (r, f) in enumerate(zip(runs, frames)):
            x = edges(f.xi)
            rr = edges(f.r)
            im1 = axs[0, j].pcolormesh(
                x, rr, f.ne / 1e24, cmap="viridis", vmin=0, vmax=density_vmax
            )
            im2 = axs[1, j].pcolormesh(x, rr, f.ez, cmap="RdBu_r", vmin=-ez_vmax, vmax=ez_vmax)
            axs[2, j].plot(f.xi, f.ez_axis, color=STYLE[("20% N1", "5% N1")[j]][0], lw=1.7)
            axs[2, j].axhline(0, color=".55", lw=0.7)
            axs[2, j].set_ylim(-axis_max, axis_max)
            for ax in axs[:, j]:
                ax.set_xlim(xlim)
                if f.bunch.resolved:
                    for cut in (f.bunch.low, f.bunch.high):
                        ax.axvline(cut, color="#a97437", ls=":", lw=1.15)
            for ax in axs[:2, j]:
                ax.set_ylim(-12, 12)
            axs[0, j].set_title(f"{r.label}\nlaser {f.laser_um-r.entrance_um:.1f} µm", fontsize=11)
            axs[2, j].set_xlabel(XI_LABEL)
        axs[0, 0].set_ylabel("Transverse position (µm)")
        axs[1, 0].set_ylabel("Transverse position (µm)")
        axs[2, 0].set_ylabel("On-axis Ez (GV/m)")
        fig.colorbar(im1, ax=list(axs[0, :]), label="Free-electron density (10²⁴ m⁻³)", shrink=0.88)
        fig.colorbar(im2, ax=list(axs[1, :]), label="Mode-0 Ez (GV/m)", shrink=0.88)
        fig.suptitle(
            f"20% vs 5% N1 wake comparison · iteration {it} · leading cuts dotted", fontsize=14
        )
        save(fig, dest / f"01_Density_Ez_{it:05d}.png")
    pd.DataFrame(rows).to_csv(dest / "wake_stage_status.csv", index=False)


def spectra_phase(runs, dest):
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    specs = cases(runs)
    its = [it for it in PLOT_STAGES if all(it in run.panels for run in runs)]
    maxK = 20.0
    for it in its:
        for _, r, o in specs:
            p = r.panels[it].populations[o]
            m = selected(p, r.panels[it].frame, threshold=20.0)
            maxK = max(maxK, float(p["K"][m].max(initial=0)))
    edge = np.arange(0, np.ceil(maxK / 2) * 2 + 2.01, 2)
    rows = []
    fig, axs = plt.subplots(
        len(its),
        1,
        figsize=(10.4, max(4, len(its) * 3.1)),
        sharex=True,
        squeeze=False,
        layout="constrained",
    )
    for ax, it in zip(axs[:, 0], its):
        for name, r, o in specs:
            p = r.panels[it].populations[o]
            f = r.panels[it].frame
            m = selected(p, f, threshold=20.0)
            q = np.histogram(p["K"][m], bins=edge, weights=p["q"][m])[0]
            ax.stairs(
                q / np.diff(edge), edge, label=name, color=STYLE[name][0], ls=STYLE[name][1], lw=1.5
            )
            rows.extend(
                dict(
                    case=r.label,
                    origin=o,
                    iteration=it,
                    energy_low_MeV=float(a),
                    energy_high_MeV=float(b),
                    dQ_dK_pC_per_MeV=float(c / (b - a)),
                )
                for a, b, c in zip(edge[:-1], edge[1:], q)
            )
        ax.set_title(f"Iteration {it}", loc="left", fontsize=10)
        ax.set_ylabel("dQ/dK (pC/MeV)")
        ax.grid(axis="y", alpha=0.15)
    axs[0, 0].legend(frameon=False, ncol=2, fontsize=9)
    axs[-1, 0].set_xlabel("Kinetic energy (MeV)")
    fig.suptitle("Selected leading-bunch spectra · two double-injection compositions", fontsize=13)
    save(fig, dest / "01_Spectra_K20_20_vs_5.png")
    pd.DataFrame(rows).to_csv(dest / "spectral_histograms.csv", index=False)
    # All axes are common so collimation or energy changes remain directly comparable.
    for it in its:
        data = []
        uxmax = 0.0
        xlo = 0.0
        xhi = -30.0
        for name, r, o in specs:
            p = r.panels[it].populations[o]
            f = r.panels[it].frame
            m = selected(p, f, threshold=20.0)
            xi = p["z"][m] - f.laser_um
            u = p["uz"][m]
            q = p["q"][m]
            data.append((name, xi, u, q))
            if len(xi):
                xlo = min(xlo, float(xi.min()))
                xhi = max(xhi, float(xi.max()))
                uxmax = max(uxmax, float(u.max()))
        xedge = np.linspace(xlo - 1, xhi + 1, 160)
        uedge = np.linspace(0, max(50, np.ceil(uxmax / 50) * 50 + 5), 195)
        hist = [np.histogram2d(x, u, bins=(xedge, uedge), weights=q)[0].T for _, x, u, q in data]
        vmax = max(1e-9, *(h.max(initial=0) for h in hist))
        fig, axs = plt.subplots(
            2, 2, figsize=(11.7, 8.2), sharex=True, sharey=True, layout="constrained"
        )
        for ax, (name, x, u, q), h in zip(axs.ravel(), data, hist):
            img = ax.pcolormesh(
                xedge,
                uedge,
                np.ma.masked_less_equal(h, 0),
                cmap="magma",
                norm=LogNorm(vmin=max(1e-12, vmax * 1e-5), vmax=vmax * 1.01),
            )
            ax.set_title(name, fontsize=11)
        fig.colorbar(img, ax=list(axs.ravel()), label="Charge per bin (pC)", shrink=0.7)
        fig.supxlabel("Position relative to optical peak, ξ (µm)")
        fig.supylabel("Normalised longitudinal momentum, uz")
        fig.suptitle(f"Leading phase space · iteration {it} · K ≥ 20 MeV")
        save(fig, dest / f"02_Phase_{it:05d}.png")


def selection_audit(runs, dest):
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    fig, axs = plt.subplots(2, 1, figsize=(10.2, 7.1), sharex=True, layout="constrained")
    rows = []
    for r, name in zip(runs, ("20% N1", "5% N1")):
        s = r.snapshots
        for col, label, lstyle in [
            ("bunch_rear_xi_um", "rear", ":"),
            ("bunch_peak_xi_um", "peak", "-"),
            ("bunch_front_xi_um", "front", "--"),
        ]:
            axs[0].plot(
                s.distance_from_entrance_um,
                s[col],
                color=STYLE[name][0],
                ls=lstyle,
                lw=1.4,
                label=f"{r.label} {label}",
            )
        axs[1].plot(
            s.distance_from_entrance_um,
            s.bunch_status.eq("resolved").astype(int),
            color=STYLE[name][0],
            ls=STYLE[name][1],
            label=r.label,
            lw=1.25,
        )
        rows.append(s)
    axs[0].set_ylabel("Leading boundaries and peak, ξ (µm)")
    axs[1].set_ylabel("Resolved selection (0/1)")
    axs[1].set_ylim(-0.05, 1.15)
    axs[0].legend(frameon=False, ncol=3, fontsize=8)
    axs[1].legend(frameon=False, ncol=3, fontsize=9)
    for ax in axs:
        shade(ax)
    axs[-1].set_xlabel("Laser propagation from entrance (µm)")
    fig.suptitle("Particle-defined leading-bunch detection · both compositions")
    save(fig, dest / "01_Boundary_history_20_vs_5.png")
    pd.concat(rows).to_csv(dest / "boundary_history.csv", index=False)
    from .core.bunch import charge_profile

    for it in PLOT_STAGES:
        if not all(it in r.panels for r in runs):
            continue
        fig, axs = plt.subplots(2, 1, figsize=(9.5, 7.6), sharex=True, layout="constrained")
        for ax, r in zip(axs, runs):
            panel = r.panels[it]
            f = panel.frame
            cut = f.bunch
            p = panel.populations["N_total"]
            xi = p["z"] - f.laser_um
            core = particles.forward_inside(p, f) & (p["K"] >= 20) & (np.hypot(p["x"], p["y"]) <= 2)
            edge, h, sm = charge_profile(
                xi[core], p["q"][core], float(f.xi[0]), min(0.0, float(f.xi[-1]))
            )
            ax.stairs(h, edge, color=".65", label="Raw N near-axis, K ≥ 20 MeV")
            ax.plot(
                (edge[1:] + edge[:-1]) / 2,
                sm,
                color=STYLE[("20% N1" if r is runs[0] else "5% N1")][0],
                label="Smoothed charge",
            )
            if cut.resolved:
                ax.axvspan(
                    cut.low, cut.high, color="#197c73", alpha=0.1, label="Selected leading interval"
                )
                for v in (cut.low, cut.high):
                    ax.axvline(v, color="#197c73", lw=0.9, ls="--")
            ax.set_ylabel("dQ/dξ (pC/µm)")
            ax.set_title(f"{r.label} · {cut.status}", loc="left", fontsize=10)
            ax.grid(axis="y", alpha=0.15)
            ax.legend(frameon=False, fontsize=8)
        axs[-1].set_xlabel("Position relative to laser, ξ (µm)")
        fig.suptitle(f"Leading charge-gap comparison · iteration {it}")
        save(fig, dest / f"02_Charge_gap_{it:05d}.png")
    pd.concat([r.sensitivity for r in runs]).to_csv(dest / "cut_shift_sensitivity.csv", index=False)


def fband(runs, dest):
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    specs = cases(runs)
    metrics = [
        ("01_Best_band_charge.png", "Optimal 20 MeV band charge (pC)", "F_band_pC", 1),
        ("02_Best_band_centre.png", "Optimal 20 MeV band centre (MeV)", "F_band_center_MeV", 1),
        ("03_Band_above_150.png", "Band charge, lower edge ≥ 150 MeV (pC)", "F_band_150_pC", 1),
        (
            "04_Band_fraction.png",
            "Fraction of leading charge in best band (%)",
            "F_band_fraction_of_leading",
            100,
        ),
    ]
    for filename, ylabel, col, scale in metrics:
        fig, ax = plt.subplots(figsize=(10, 5.3), layout="constrained")
        for name, r, o in specs:
            t = r.band[r.band.origin == o]
            ax.plot(
                t.distance_from_entrance_um,
                t[col] * scale,
                color=STYLE[name][0],
                ls=STYLE[name][1],
                lw=1.7,
                label=name,
            )
        shade(ax)
        ax.set(
            xlabel="Laser propagation from entrance (µm)",
            ylabel=ylabel,
            title=ylabel + " · selected leading bunch",
        )
        ax.legend(frameon=False, ncol=2, fontsize=9)
        save(fig, dest / filename)
    pd.concat([r.band for r in runs]).to_csv(dest / "all_leading_band_metrics.csv", index=False)


def field_charge(runs, dest):
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    rows = []
    for it in PLOT_STAGES:
        if not all(it in r.panels for r in runs):
            continue
        fig, axs = plt.subplots(
            2, 2, figsize=(12.6, 7.4), sharex="col", sharey="row", layout="constrained"
        )
        for j, r in enumerate(runs):
            p = r.panels[it].populations["N_total"]
            f = r.panels[it].frame
            if not f.bunch.resolved:
                axs[0, j].text(
                    0.5,
                    0.5,
                    "Leading charge gap unresolved",
                    ha="center",
                    va="center",
                    transform=axs[0, j].transAxes,
                )
                rows.append(dict(case=r.label, iteration=it, status="unresolved"))
                continue
            low, high = f.bunch.low, f.bunch.high
            spacing = np.median(np.diff(f.xi))
            sm = gaussian_filter1d(f.ez_axis, 0.2 / spacing, mode="nearest")
            edge = np.arange(
                np.floor((low - 1) / 0.2) * 0.2, np.ceil((high + 1) / 0.2) * 0.2 + 0.21, 0.2
            )
            m = selected(p, f, threshold=20.0)
            xi = p["z"][m] - f.laser_um
            q = p["q"][m]
            dens = np.histogram(xi, bins=edge, weights=q)[0] / np.diff(edge)
            col = STYLE[("20% N1", "5% N1")[j]][0]
            axs[0, j].plot(f.xi, sm, color=col, lw=1.6)
            axs[1, j].stairs(dens, edge, color=col, lw=1.6)
            ee = np.interp(xi, f.xi, sm) if len(xi) else np.array([])
            neff = float(q.sum() ** 2 / (q * q).sum()) if len(q) and (q * q).sum() > 0 else 0
            mean = float(np.average(ee, weights=q)) if q.sum() > 0 else np.nan
            sigma = (
                float(np.sqrt(np.average((ee - mean) ** 2, weights=q)))
                if q.sum() > 0 and neff >= 20
                else np.nan
            )
            axs[0, j].set_title(r.label + f" · Q={q.sum():.1f} pC", fontsize=11)
            axs[1, j].text(
                0.03,
                0.95,
                f"Q = {q.sum():.2f} pC\nσ(Ez,axis) = {sigma:.1f} GV/m",
                va="top",
                transform=axs[1, j].transAxes,
                fontsize=9,
            )
            axs[0, j].axhline(0, color=".55", lw=0.6)
            for ax in axs[:, j]:
                ax.axvspan(low, high, color="#197c73", alpha=0.09)
                for bound in (low, high):
                    ax.axvline(bound, color="#197c73", lw=1.0, ls=":")
                ax.set_xlim(min(f.xi[0], -20), min(2, float(f.xi[-1])))
            rows.append(
                dict(
                    case=r.label,
                    iteration=it,
                    status="resolved",
                    charge_pC=float(q.sum()),
                    mean_axis_Ez_GVm=mean,
                    sigma_axis_Ez_GVm=sigma,
                    effective_macroparticles=neff,
                    rear_xi_um=low,
                    front_xi_um=high,
                )
            )
        axs[0, 0].set_ylabel("Smoothed on-axis Ez (GV/m)")
        axs[1, 0].set_ylabel("dQ/dξ (pC/µm)")
        for ax in axs[-1, :]:
            ax.set_xlabel("Position relative to laser, ξ (µm)")
        fig.suptitle(
            f"20% vs 5% N1 leading-bunch field and charge · iteration {it}\n"
            "N1+N2 in both cases; on-axis field proxy, not gathered electron field",
            fontsize=13,
        )
        save(fig, dest / f"01_Field_and_charge_{it:05d}.png")
        # Each simulation has its own N1 and N2; don't overlay them in one source panel.
        for case_index, d in enumerate(runs):
            f = d.panels[it].frame
            if not f.bunch.resolved:
                continue
            fig, axs = plt.subplots(
                2, 2, figsize=(11.8, 7), sharex=True, sharey="row", layout="constrained"
            )
            for j, o in enumerate(("N1", "N2")):
                p = d.panels[it].populations[o]
                m = selected(p, f, threshold=20.0)
                xi = p["z"][m] - f.laser_um
                q = p["q"][m]
                edge = np.arange(f.bunch.low - 0.8, f.bunch.high + 1.01, 0.2)
                sm = gaussian_filter1d(f.ez_axis, 0.2 / np.median(np.diff(f.xi)))
                color = STYLE[f'{"20%" if case_index==0 else "5%"} {o}'][0]
                axs[0, j].plot(f.xi, sm, color=color)
                axs[1, j].stairs(
                    np.histogram(xi, bins=edge, weights=q)[0] / np.diff(edge), edge, color=color
                )
                axs[0, j].set_title(f"{d.label} {o} · Q={q.sum():.2f} pC")
                for ax in axs[:, j]:
                    ax.axvspan(f.bunch.low, f.bunch.high, color="#197c73", alpha=0.1)
                    ax.set_xlim(f.bunch.low - 2, f.bunch.high + 2)
            axs[0, 0].set_ylabel("Smoothed on-axis Ez (GV/m)")
            axs[1, 0].set_ylabel("dQ/dξ (pC/µm)")
            for ax in axs[-1, :]:
                ax.set_xlabel("ξ (µm)")
            fig.suptitle(f"{d.label} · N1 versus N2 leading bunch · iteration {it}")
            tag = "20pct" if case_index == 0 else "5pct"
            save(fig, dest / f"02_{tag}_N1_N2_{it:05d}.png")
    pd.DataFrame(rows).to_csv(dest / "field_charge_metrics.csv", index=False)


def injection(runs, dest, *, with_history=True, with_cohort=True):
    """Executed source-profile functions and first-recorded nitrogen-electron IDs.

    First appearance in sampled history is not an actual ionisation time.
    """
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    all_rows = []
    fig, axs = plt.subplots(2, 1, figsize=(10.2, 8.0), sharex=True, layout="constrained")
    for ax, r in zip(axs, runs):
        source = (getattr(r, "original", None) or r.path) / "run_input.py"
        if not source.is_file():
            raise ValueError(f"Archived executed input missing: {source}")
        spec = importlib.util.spec_from_file_location(f"archived_input_{len(all_rows)}", source)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        original_cfg = (r.original if hasattr(r, "original") else r.path) / "run_config.json"
        import json

        record = json.loads(original_cfg.read_text())
        if mod.parameters() != record["parameters"]:
            raise ValueError(f"Archived input parameters do not match saved original: {source}")
        if mod.code_fingerprint() != record.get("input_fingerprint"):
            raise ValueError(f"Archived source fingerprint does not match executed run: {source}")
        z = np.linspace(0, 270e-6, 541)
        arr = mod.density_columns(z)
        if arr.shape[1] not in (6, 7):
            raise ValueError("Unexpected prescribed density_columns layout")
        if arr.shape[1] == 7:
            heads = [
                "z_um",
                "helium_nuclei_m3",
                "first_N_nuclei_m3",
                "second_N_nuclei_m3",
                "initial_free_electrons_m3",
                "preK_reference_electrons_m3",
                "fully_stripped_reference_electrons_m3",
            ]
        else:
            heads = [
                "z_um",
                "helium_nuclei_m3",
                "first_N_nuclei_m3",
                "initial_free_electrons_m3",
                "preK_reference_electrons_m3",
                "fully_stripped_reference_electrons_m3",
            ]
        t = pd.DataFrame(arr, columns=heads)
        t["case"] = r.label
        all_rows.append(t)
        for col, label, color, ls in [
            ("helium_nuclei_m3", "Helium", "#28688c", "-"),
            ("first_N_nuclei_m3", "N1", "#b86645", "--"),
            ("second_N_nuclei_m3", "N2", "#197c73", "--"),
            ("preK_reference_electrons_m3", "Pre-K electron density", "#7e4f92", ":"),
        ]:
            if col in t:
                ax.plot(t.z_um, t[col] / 1e24, color=color, ls=ls, lw=1.65, label=label)
        ax.set_title(r.label, loc="left", fontsize=11)
        ax.set_ylabel("Prescribed density\n(10²⁴ m⁻³)")
        ax.legend(frameon=False, ncol=4, fontsize=8)
        ax.grid(axis="y", alpha=0.14)
    axs[-1].set_xlabel("Laboratory position z (µm)")
    fig.suptitle("Archived input density profiles · two executed N1 concentrations")
    save(fig, dest / "01_Prescribed_density_profiles.png")
    pd.concat(all_rows, ignore_index=True).to_csv(
        dest / "prescribed_density_profiles.csv", index=False
    )
    if not with_history:
        return
    rows = []
    for r in runs:
        seen = {o: set() for o in (("N1", "N2") if r.is_double else ("N1",))}
        for it, (path, t) in sorted(r.history_index.items()):
            with h5py.File(path) as h:
                for o in seen:
                    species = SOURCE_NAMES[0 if o == "N1" else 1]
                    g = h.get(f"data/{it}/particles/{species}")
                    if g is None or "id" not in g or "weighting" not in g:
                        raise ValueError(
                            f"{r.label} lacks unfiltered ID/weighting for {species} at {it}: {path}"
                        )
                    ids = np.asarray(g["id"][()])
                    weights = measurements.component(g["weighting"], len(ids)) * e * 1e12
                    if len(np.unique(ids)) != len(ids):
                        raise ValueError(f"Duplicate {r.label} IDs at {it} for {species}")
                    new = np.fromiter(
                        (int(x) not in seen[o] for x in ids), dtype=bool, count=len(ids)
                    )
                    seen[o].update(int(x) for x in ids[new])
                    rows.append(
                        dict(
                            case=r.label,
                            origin=o,
                            iteration=it,
                            first_recorded_charge_pC=float(weights[new].sum()),
                            total_saved_charge_pC=float(weights.sum()),
                            distance_from_entrance_um=float(
                                it * r.config["dt"] * r.config["v_window"] * 1e6
                            ),
                        )
                    )
    table = pd.DataFrame(rows)
    table.to_csv(dest / "first_recorded_histories.csv", index=False)
    fig, axs = plt.subplots(2, 1, figsize=(10, 7.2), sharex=True, layout="constrained")
    for name, r, o in cases(runs):
        t = table[table.case.eq(r.label) & table.origin.eq(o)]
        for ax, col in zip(axs, ("first_recorded_charge_pC", "total_saved_charge_pC")):
            ax.plot(
                t.distance_from_entrance_um,
                t[col],
                color=STYLE[name][0],
                ls=STYLE[name][1],
                lw=1.5,
                label=name,
            )
    axs[0].set_ylabel("Newly first recorded charge (pC)")
    axs[1].set_ylabel("All recorded charge in history (pC)")
    axs[0].legend(frameon=False, fontsize=9, ncol=2)
    for ax in axs:
        shade(ax)
    axs[-1].set_xlabel("Nominal moving-window travel (µm)")
    fig.suptitle("Nitrogen-electron first observations · not exact ionisation times")
    save(fig, dest / "02_First_recorded_nitrogen.png")
    if with_cohort:
        from .cohort import cohort_6000

        cohort_6000(runs, dest)
    # Fair, readily measured iteration-6000 near-axis leading-cohort comparison.
    it = 6000
    if all(it in r.panels for r in runs):
        fig, axs = plt.subplots(2, 1, figsize=(10, 7.4), layout="constrained")
        energy_bins = np.arange(0, 351, 5)
        xi_bins = np.linspace(-25, 0, 140)
        for name, r, o in cases(runs):
            f = r.panels[it].frame
            p = r.panels[it].populations[o]
            m = selected(p, f, threshold=20.0)
            axs[0].stairs(
                np.histogram(p["K"][m], bins=energy_bins, weights=p["q"][m])[0] / 5,
                energy_bins,
                color=STYLE[name][0],
                ls=STYLE[name][1],
                label=name,
            )
            axs[1].stairs(
                np.histogram(p["z"][m] - f.laser_um, bins=xi_bins, weights=p["q"][m])[0]
                / np.diff(xi_bins),
                xi_bins,
                color=STYLE[name][0],
                ls=STYLE[name][1],
                label=name,
            )
        axs[0].set(xlabel="Kinetic energy (MeV)", ylabel="dQ/dK (pC/MeV)")
        axs[1].set(xlabel="ξ (µm)", ylabel="dQ/dξ (pC/µm)")
        axs[0].legend(frameon=False, ncol=2, fontsize=9)
        fig.suptitle(
            "Injection populations present in selected leading region · iteration 6000\n"
            "Instantaneous snapshot, not a fixed 6000-step Lagrangian cohort"
        )
        save(fig, dest / "03_Iteration_6000_snapshot.png")


def frozen_separatrices(runs, dest):
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    rows = []
    for it in STAGES:
        if not all(it in r.panels for r in runs):
            continue
        group = []
        for r in runs:
            f = r.panels[it].frame
            try:
                f.bucket = measurements.first_bucket(
                    f.xi, f.ez_axis, float(f.xi[0]), float(f.xi[-1]), f.density
                )
                f.bucket_status = "resolved"
            except ValueError as err:
                f.bucket = None
                f.bucket_status = str(err)
            model, status = separatrix.contours(f)
            # Leading-particle markers, but contour itself does not define selection.
            markers = []
            for o in (("N1", "N2") if r.is_double else ("N1",)):
                p = r.panels[it].populations[o]
                m = selected(p, f, threshold=20.0, compact=True)
                for j in np.flatnonzero(m)[:5]:
                    markers.append(
                        (
                            f'{o}:{int(p["id"][j])}',
                            float(p["z"][j] - f.laser_um),
                            float(p["uz"][j]),
                            int(j),
                        )
                    )
            markers.sort(key=lambda a: (-a[1], -a[2]))
            group.append((f, model, status, markers[:5], r.label))
            rows.append(
                dict(
                    case=r.label,
                    iteration=it,
                    first_period=f.bucket_status,
                    separatrix_status=status,
                    closed=bool(model.get("closed")),
                )
            )
        separatrix.draw(
            group,
            dest / f"{it:05d}_Frozen_separatrix.png",
            title=f"Frozen wake Hamiltonian model · iteration {it}",
            common_range=True,
        )
    pd.DataFrame(rows).to_csv(dest / "separatrix_status.csv", index=False)


def fixed_id(runs, dest, *, sample_step=200):
    """Each species uses its own ID namespace; IDs do not change with the selected interval."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    picked = []
    for name, r, o in cases(runs):
        for it in (10750, 19950):
            f = r.panels[it].frame
            p = r.panels[it].populations[o]
            m = selected(p, f, threshold=20.0, compact=True)
            if p.get("id") is None:
                raise ValueError(f"{r.label}/{o}: no particle IDs")
            inds = np.flatnonzero(m)
            inds = inds[np.argsort(-p["K"][inds], kind="stable")]
            chosen = []
            for j in inds:
                if all(abs(float(p["z"][j] - p["z"][k])) >= 0.15 for k in chosen):
                    chosen.append(j)
                if len(chosen) == 3:
                    break
            for j in chosen:
                key = (r.label, o, int(p["id"][j]))
                if any((x["case"], x["origin"], x["id"]) == key for x in picked):
                    continue
                picked.append(
                    dict(
                        case=r.label,
                        origin=o,
                        id=int(p["id"][j]),
                        anchor_iteration=it,
                        anchor_K_MeV=float(p["K"][j]),
                        weight_pC=float(p["q"][j]),
                    )
                )
    ids = pd.DataFrame(
        picked, columns=["case", "origin", "id", "anchor_iteration", "anchor_K_MeV", "weight_pC"]
    )
    ids.to_csv(dest / "fixed_particle_ids.csv", index=False)
    if ids.empty:
        return
    rows = []
    for r in runs:
        origins = ("N1", "N2") if r.is_double else ("N1",)
        for it in sorted(set([i for i in r.chosen if i % sample_step == 0] + [10750, 19950])):
            frow = r.snapshots.loc[r.snapshots.iteration.eq(it)].iloc[0]
            path = r.index[it][0]
            with h5py.File(path) as h:
                for o in origins:
                    anchors = ids[ids.case.eq(r.label) & ids.origin.eq(o)]
                    g = h[f'data/{it}/particles/{SOURCE_NAMES[0 if o=="N1" else 1]}']
                    p = particles.load(g, with_ids=True)
                    lookup = {
                        int(pid): j for j, pid in enumerate(p["id"]) if int(pid) in set(anchors.id)
                    }
                    E = measurements.component(g["E/z"], len(p["id"])) / 1e9 if "E/z" in g else None
                    for a in anchors.itertuples():
                        j = lookup.get(a.id)
                        rows.append(
                            dict(
                                case=r.label,
                                origin=o,
                                id=a.id,
                                iteration=it,
                                distance_from_entrance_um=float(frow.distance_from_entrance_um),
                                K_MeV=float(p["K"][j]) if j is not None else np.nan,
                                xi_um=(
                                    float(p["z"][j] - frow.laser_z_um) if j is not None else np.nan
                                ),
                                r_um=(
                                    float(np.hypot(p["x"][j], p["y"][j]))
                                    if j is not None
                                    else np.nan
                                ),
                                gathered_Ez_GVm=(
                                    float(E[j]) if j is not None and E is not None else np.nan
                                ),
                            )
                        )
    tracks = pd.DataFrame(rows)
    tracks.to_csv(dest / "fixed_ID_trajectories.csv", index=False)
    for field, ylabel, out in [
        ("K_MeV", "Kinetic energy (MeV)", "01_Fixed_ID_energy.png"),
        ("xi_um", "Position ξ (µm)", "02_Fixed_ID_longitudinal.png"),
        ("gathered_Ez_GVm", "Particle-gathered Ez (GV/m)", "03_Gathered_Ez.png"),
    ]:
        fig, axs = plt.subplots(2, 2, figsize=(12.2, 8.1), sharex=True, layout="constrained")
        for ax, (name, r, o) in zip(axs.ravel(), cases(runs)):
            sub = tracks[tracks.case.eq(r.label) & tracks.origin.eq(o)]
            for pid, g in sub.groupby("id"):
                ax.plot(g.distance_from_entrance_um, g[field], lw=1.05, label=f"ID {pid}")
            ax.set_title(name, fontsize=11)
            ax.set_ylabel(ylabel)
            shade(ax)
            ax.legend(frameon=False, fontsize=7, ncol=2)
        for ax in axs[-1]:
            ax.set_xlabel("Laser propagation (µm)")
        fig.suptitle("Fixed leading-particle IDs · absent snapshot records remain gaps")
        save(fig, dest / out)


def overlap(runs, dest):
    """Compare original versus restarted snapshots independently for both continued cases."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    from openpmd_viewer import OpenPMDTimeSeries
    from .core.fields import read_frame

    rows = []
    fields = []
    cache = {}
    for r in runs[:1]:
        for it in (10000, 10050, 10200, 10400, 10600, 10750):
            fr = []
            for branch, idx in [("Original", r.original_index), ("Extension", r.extension_index)]:
                path = idx[it][0]
                folder = path.parent
                if folder not in cache:
                    cache[folder] = OpenPMDTimeSeries(
                        str(folder), check_all_files=False, backend="h5py"
                    )
                f = read_frame(cache[folder], it, r.config, save_maps=False)
                n1 = read_population(path, it, SOURCE_NAMES[0])
                n2 = read_population(path, it, SOURCE_NAMES[1]) if r.is_double else None
                from .reader import combine, stats_record

                p = combine(n1, n2) if n2 is not None else n1
                f.bunch = particles.detect_bunch(p, f)
                fr.append(f)
                for o, group in ([("N1", n1), ("N2", n2)] if n2 is not None else [("N1", n1)]):
                    rows.append(dict(branch=branch, **stats_record(group, f, r.label, o, 20.0)))
            a, b = fr
            x = a.xi + a.laser_um
            y = b.xi + b.laser_um
            mask = (x >= y[0]) & (x <= y[-1])
            ref = a.ez_axis[mask]
            new = np.interp(x[mask], y, b.ez_axis)
            denom = float(np.sqrt(np.mean(ref**2))) if len(ref) else np.nan
            fields.append(
                dict(
                    case=r.label,
                    iteration=it,
                    laser_delta_um=float(b.laser_um - a.laser_um),
                    normalised_Ez_axis_RMS_difference=(
                        float(np.sqrt(np.mean((ref - new) ** 2)) / denom) if denom > 0 else np.nan
                    ),
                    original_selection=a.bunch.status,
                    extension_selection=b.bunch.status,
                )
            )
    table = pd.DataFrame(rows)
    table.to_csv(dest / "overlap_beam.csv", index=False)
    pd.DataFrame(fields).to_csv(dest / "overlap_fields.csv", index=False)
    metrics = [
        "charge_pC",
        "mean_K_MeV",
        "relative_rms_spread",
        "rms_spread_MeV",
        "normalised_emittance_x_mm_mrad",
        "normalised_emittance_y_mm_mrad",
    ]
    old = table[table.branch.eq("Original")].set_index(["case", "iteration", "origin"])[metrics]
    new = table[table.branch.eq("Extension")].set_index(["case", "iteration", "origin"])[metrics]
    (new - old).add_suffix("_extension_minus_original").reset_index().to_csv(
        dest / "overlap_differences.csv", index=False
    )
