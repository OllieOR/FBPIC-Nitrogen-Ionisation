"""Compact, N1-versus-N2 leading-bunch figures. No wake-bucket or separatrix panels."""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

from .reader import PLOT_STAGES, selected
from .core import particles, bunch

BLUE = "#28688c"
ORANGE = "#b86645"
TEAL = "#197c73"
GRAY = "#70777f"
STYLES = {"N1": (BLUE, "-"), "N2": (ORANGE, "--")}


def save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=185, bbox_inches="tight")
    plt.close(fig)


def shade(ax, cfg):
    ax.axvspan(100, 110, color="#d29a32", alpha=0.12, lw=0)
    ax.axvspan(
        cfg["second_start"] * 1e6, cfg["second_end"] * 1e6, color="#7e4f92", alpha=0.10, lw=0
    )
    ax.set_xlim(0, 1000)
    ax.grid(axis="y", color=".5", alpha=0.16)
    ax.set_axisbelow(True)


def lineplot(path, run, title, panels, tables, *, show_legend=True):
    fig, axarr = plt.subplots(
        len(panels),
        1,
        figsize=(9.6, 3.15 * len(panels) + 1.1),
        sharex=True,
        squeeze=False,
        layout="constrained",
    )
    for a, (title_y, col, scale) in zip(axarr[:, 0], panels):
        for origin in ("N1", "N2"):
            t = tables[origin]
            color, ls = STYLES[origin]
            values = t[col] * scale
            if (
                col not in ("charge_pC", "compact_charge_pC", "maximum_K_MeV", "F_band_pC")
                and "effective_macroparticles" in t
            ):
                values = values.where(t.effective_macroparticles >= 20)
            a.plot(t.distance_from_entrance_um, values, color=color, ls=ls, lw=1.8, label=origin)
        shade(a, run.config)
        a.set_ylabel(title_y)
    if show_legend:
        axarr[0, 0].legend(frameon=False, ncol=2)
    axarr[-1, 0].set_xlabel("Laser propagation from plasma entrance (µm)")
    fig.suptitle(title + " · leading bunch, K ≥ 20 MeV", fontsize=13)
    save(fig, path)


def evolution(run, dest):
    dest.mkdir(parents=True, exist_ok=True)
    tables = {o: run.scope(o, "leading", 20.0) for o in ("N1", "N2")}
    specs = [
        (
            "01_Charge.png",
            "Charge retained in leading bunch",
            [
                ("Charge (pC)", "charge_pC", 1),
                ("Charge inside r ≤ 2 µm (pC)", "compact_charge_pC", 1),
            ],
        ),
        (
            "02_Energy.png",
            "Energy evolution",
            [("Mean energy (MeV)", "mean_K_MeV", 1), ("Maximum energy (MeV)", "maximum_K_MeV", 1)],
        ),
        (
            "03_Energy_spread.png",
            "Energy spread",
            [
                ("Relative RMS spread (%)", "relative_rms_spread", 100),
                ("Absolute RMS spread (MeV)", "rms_spread_MeV", 1),
            ],
        ),
        (
            "04_RMS_transverse_size.png",
            "Transverse beam size",
            [("RMS x (µm)", "rms_x_um", 1), ("RMS y (µm)", "rms_y_um", 1)],
        ),
        (
            "05_Normalised_emittance.png",
            "Normalised transverse emittance",
            [
                ("εₙ,x (mm·mrad)", "normalised_emittance_x_mm_mrad", 1),
                ("εₙ,y (mm·mrad)", "normalised_emittance_y_mm_mrad", 1),
            ],
        ),
        (
            "06_Divergence.png",
            "RMS transverse angular spread",
            [
                ("RMS x′ (mrad)", "rms_divergence_x_mrad", 1),
                ("RMS y′ (mrad)", "rms_divergence_y_mrad", 1),
            ],
        ),
        (
            "07_Compact_fraction.png",
            "Transverse confinement",
            [("Charge within r ≤ 2 µm (%)", "compact_fraction", 100)],
        ),
    ]
    for fname, title, panels in specs:
        lineplot(dest / fname, run, title, panels, tables)
    pd.concat(tables.values(), ignore_index=True).to_csv(
        dest / "N1_N2_leading_K20.csv", index=False
    )
    bandrows = {
        o: run.band.loc[(run.band.origin == o) & (run.band.scope == "leading")]
        for o in ("N1", "N2")
    }
    lineplot(
        dest / "08_Spectral_band.png",
        run,
        "Peak charge in any 20 MeV energy interval",
        [
            ("Best-band charge (pC)", "F_band_pC", 1),
            ("Best-band centre (MeV)", "F_band_center_MeV", 1),
        ],
        bandrows,
    )
    lineplot(
        dest / "09_Band_above_150.png",
        run,
        "20 MeV band with lower edge ≥ 150 MeV",
        [
            ("Best-band charge (pC)", "F_band_150_pC", 1),
            ("Best-band centre (MeV)", "F_band_150_center_MeV", 1),
        ],
        bandrows,
    )
    pd.concat(bandrows.values(), ignore_index=True).to_csv(dest / "N1_N2_F_band.csv", index=False)

    from .energy import plot_high_energy

    series = [(origin, run, origin, STYLES[origin]) for origin in ("N1", "N2")]
    plot_high_energy(series, dest, lambda ax: shade(ax, run.config))


def plot_spectra(run, dest):
    dest.mkdir(parents=True, exist_ok=True)
    its = [i for i in PLOT_STAGES if i in run.panels]
    energy_max = max(
        [100.0]
        + [
            float(p["K"][selected(p, run.panels[it].frame, threshold=20.0)].max(initial=0))
            for it in its
            for origin, p in run.panels[it].populations.items()
            if origin in ("N1", "N2")
        ]
    )
    edge = np.arange(0.0, np.ceil(energy_max / 2) * 2 + 2.01, 2.0)
    rows = []
    fig, axes = plt.subplots(
        len(its),
        1,
        figsize=(9.5, max(3.3 * len(its), 5)),
        sharex=True,
        squeeze=False,
        layout="constrained",
    )
    for ax, it in zip(axes[:, 0], its):
        for origin in ("N1", "N2"):
            p = run.panels[it].populations[origin]
            frame = run.panels[it].frame
            m = selected(p, frame, threshold=20.0)
            counts = np.histogram(p["K"][m], bins=edge, weights=p["q"][m])[0]
            ax.stairs(
                counts / np.diff(edge),
                edge,
                color=STYLES[origin][0],
                ls=STYLES[origin][1],
                label=origin,
                lw=1.75,
            )
            rows.extend(
                dict(
                    iteration=it,
                    origin=origin,
                    bin_low_MeV=float(low),
                    bin_high_MeV=float(hi),
                    dQ_dE_pC_per_MeV=float(c / d),
                )
                for low, hi, c, d in zip(edge[:-1], edge[1:], counts, np.diff(edge))
            )
        ax.set_title(
            f"Iteration {it} · {frame.laser_um-run.entrance_um:.1f} µm", fontsize=10, loc="left"
        )
        ax.set_ylabel("dQ/dK (pC/MeV)")
        ax.grid(axis="y", alpha=0.15)
    axes[0, 0].legend(frameon=False, ncol=2)
    axes[-1, 0].set_xlabel("Kinetic energy (MeV)")
    fig.suptitle("N1 vs N2 · particle-selected leading bunch · K ≥ 20 MeV", fontsize=13)
    save(fig, dest / "01_Spectra_K20.png")
    pd.DataFrame(rows).to_csv(dest / "spectral_histograms.csv", index=False)


def plot_phase(run, dest):
    its = [it for it in PLOT_STAGES if it in run.panels]
    raw = {}
    maximum = 100.0
    for it in its:
        frame = run.panels[it].frame
        for o in ("N1", "N2"):
            p = run.panels[it].populations[o]
            m = selected(p, frame, threshold=20.0)
            raw[(it, o)] = (p["z"][m] - frame.laser_um, p["uz"][m], p["q"][m])
            maximum = max(maximum, float(p["uz"][m].max(initial=0.0)))
    uedge = np.linspace(0, np.ceil(maximum / 50) * 50 + 5, 221)
    # Common longitudinal limits across the entire six-stage comparison.
    low = min([-20.0] + [float(r[0].min()) for r in raw.values() if len(r[0])])
    hi = max([0.0] + [float(r[0].max()) for r in raw.values() if len(r[0])])
    xedge = np.linspace(low - 1, hi + 1, 181)
    hist = {
        key: np.histogram2d(data[0], data[1], bins=(xedge, uedge), weights=data[2])[0].T
        for key, data in raw.items()
    }
    vmax = max([1e-9] + [float(h.max(initial=0)) for h in hist.values()])
    norm = LogNorm(vmin=max(vmax * 1e-5, 1e-12), vmax=vmax * 1.01)
    for it in its:
        fig, axs = plt.subplots(
            1, 2, figsize=(11.6, 4.5), sharex=True, sharey=True, layout="constrained"
        )
        for ax, o in zip(axs, ("N1", "N2")):
            h = hist[(it, o)]
            masked = np.ma.masked_less_equal(h, 0)
            img = ax.pcolormesh(xedge, uedge, masked, norm=norm, cmap="magma", shading="auto")
            frame = run.panels[it].frame
            if frame.bunch.resolved:
                for x in (frame.bunch.low, frame.bunch.high):
                    ax.axvline(x, color="#70b9d3", ls="--", lw=1.1)
            ax.set_title(o + " · leading bunch only")
        fig.supxlabel("Position relative to the optical peak, ξ (µm)")
        fig.supylabel(r"$u_z=p_z/(m_e c)$")
        fig.colorbar(img, ax=axs, label="Macroparticle charge per bin (pC)")
        fig.suptitle(f"Iteration {it} · {frame.laser_um-run.entrance_um:.1f} µm · K ≥ 20 MeV")
        save(fig, dest / f"02_Phase_{it:05d}.png")
    np.savez_compressed(
        dest / "phase_histograms_K20.npz",
        iterations=np.array(its),
        origins=np.array(["N1", "N2"]),
        xi_edges_um=xedge,
        uz_edges=uedge,
        charge_pC=np.array([[hist[(it, o)] for o in ("N1", "N2")] for it in its]),
    )


def audit(run, dest):
    dest.mkdir(parents=True, exist_ok=True)
    s = run.snapshots.copy()
    s.to_csv(dest / "boundary_history.csv", index=False)
    flagged = s[s.bunch_status.ne("resolved") | s.review_peak_jump | s.gap_relative_level.gt(0.025)]
    flagged.to_csv(dest / "review_snapshots.csv", index=False)
    fig, axs = plt.subplots(2, 1, figsize=(9.5, 7.2), sharex=True, layout="constrained")
    for col, label, color, ls in [
        ("bunch_rear_xi_um", "Rear cut", BLUE, "--"),
        ("bunch_front_xi_um", "Front cut", ORANGE, "--"),
        ("bunch_peak_xi_um", "Leading density peak", TEAL, "-"),
    ]:
        axs[0].plot(s.distance_from_entrance_um, s[col], label=label, color=color, ls=ls, lw=1.5)
    jumps = s.review_peak_jump
    axs[0].scatter(
        s.loc[jumps, "distance_from_entrance_um"],
        s.loc[jumps, "bunch_peak_xi_um"],
        color="#b33438",
        marker="x",
        label="Peak jump > 1.5 µm",
    )
    axs[0].set_ylabel("Position relative to laser, ξ (µm)")
    axs[0].legend(frameon=False)
    axs[1].plot(
        s.distance_from_entrance_um, 100 * s.gap_relative_level, color=BLUE, label="Gap threshold"
    )
    unresolved = s.bunch_status.ne("resolved")
    axs[1].scatter(
        s.loc[unresolved, "distance_from_entrance_um"],
        np.zeros(unresolved.sum()),
        color=ORANGE,
        marker="x",
        label="No leading cut",
    )
    axs[1].legend(frameon=False)
    axs[1].set_ylabel("Gap threshold (% of peak)")
    axs[1].set_xlabel("Laser propagation from entrance (µm)")
    for ax in axs:
        shade(ax, run.config)
    fig.suptitle("Leading-bunch cut stability · no wakefield boundaries")
    save(fig, dest / "01_Boundary_history.png")
    rows = []
    # Six decisive stages rather than every saved wake snapshot.
    for it in PLOT_STAGES:
        if it not in run.panels:
            continue
        panel = run.panels[it]
        f = panel.frame
        cut = f.bunch
        fig, axs = plt.subplots(2, 1, figsize=(9.6, 7.3), sharex=True, layout="constrained")
        p = panel.populations["N_total"]
        xi = p["z"] - f.laser_um
        xleft = float(f.xi[0])
        right = min(0.0, float(f.xi[-1]))
        m = particles.forward_inside(p, f) & (p["K"] >= 20) & (np.hypot(p["x"], p["y"]) <= 2)
        edges, raw, smoothed = bunch.charge_profile(xi[m], p["q"][m], xleft, right)
        xc = (edges[:-1] + edges[1:]) / 2
        axs[0].stairs(raw, edges, color=".65", label="Combined N1 + N2 · raw K20 r ≤ 2 µm")
        axs[0].plot(xc, smoothed, color=BLUE, label="Smoothed detector charge")
        if cut.resolved:
            for aa, bb in [(cut.gap_low, cut.gap_high), (cut.front_gap_low, cut.front_gap_high)]:
                axs[0].axvspan(aa, bb, color=ORANGE, alpha=0.1)
            axs[0].axhline(
                cut.gap_level * np.interp(cut.peak, xc, smoothed),
                color=ORANGE,
                ls=":",
                label="Gap threshold",
            )
        wide = np.linspace(
            xleft, float(f.xi[-1]), max(2, int(np.ceil((f.xi[-1] - xleft) / 0.15)) + 1)
        )
        for o in ("N1", "N2"):
            p = panel.populations[o]
            m = particles.forward_inside(p, f) & (p["K"] >= 20)
            x = p["z"] - f.laser_um
            h = np.histogram(x[m], bins=wide, weights=p["q"][m])[0] / np.diff(wide)
            axs[1].stairs(h, wide, color=STYLES[o][0], ls=STYLES[o][1], label=f"{o} · K ≥ 20 MeV")
        for ax in axs:
            if cut.resolved:
                ax.axvspan(cut.low, cut.high, color=TEAL, alpha=0.1, label="Selected leading bunch")
                for bound in (cut.low, cut.high):
                    ax.axvline(bound, color=TEAL, ls="--", lw=1.2)
            ax.axvline(0, color=".5", lw=0.7)
            ax.set_xlim(xleft, min(float(f.xi[-1]), 3.0))
            ax.set_ylabel("dQ/dξ (pC/µm)")
            ax.legend(frameon=False, fontsize=8)
        axs[1].set_xlabel("Position relative to laser, ξ (µm)")
        fig.suptitle(f"Iteration {it} · {cut.status} · leading-bunch charge-gap audit")
        save(fig, dest / f"02_Charge_gap_{it:05d}.png")
        rows.extend(
            dict(iteration=it, xi_um=float(x), raw_pC_per_um=float(r), smoothed_pC_per_um=float(v))
            for x, r, v in zip(xc, raw, smoothed)
        )
    pd.DataFrame(rows).to_csv(dest / "charge_gap_profiles.csv", index=False)


def field_vs_charge(run, dest):
    dest.mkdir(parents=True, exist_ok=True)
    rows = []
    skipped = []
    for it in PLOT_STAGES:
        if it not in run.panels:
            continue
        panel = run.panels[it]
        f = panel.frame
        if not f.bunch.resolved:
            skipped.append(dict(iteration=it, reason=f.bunch.status))
            continue
        # 0.2 µm on-axis smoothing, as in the original field-and-charge diagnostic.
        smooth = gaussian_filter1d(f.ez_axis, 0.2 / float(np.median(np.diff(f.xi))), mode="nearest")
        low, high = f.bunch.low, f.bunch.high
        binwidth = 0.2
        edge = np.arange(
            np.floor(low / binwidth) * binwidth - 0.4,
            np.ceil(high / binwidth) * binwidth + 0.61,
            binwidth,
        )
        fig, axs = plt.subplots(
            2, 2, figsize=(12, 7.2), sharex=True, sharey="row", layout="constrained"
        )
        profs = {}
        for j, o in enumerate(("N1", "N2")):
            p = panel.populations[o]
            m = selected(p, f, threshold=20.0)
            x = p["z"][m] - f.laser_um
            q = p["q"][m]
            weight = np.histogram(x, bins=edge, weights=q)[0] / np.diff(edge)
            profs[o] = weight
            keep = (f.xi >= edge[0]) & (f.xi <= edge[-1])
            color = STYLES[o][0]
            axs[0, j].plot(f.xi[keep], smooth[keep], color=color, lw=1.7)
            axs[0, j].axhline(0, color=".5", lw=0.8)
            axs[0, j].set_title(o + f" · Q(K ≥ 20 MeV) = {float(q.sum()):.2f} pC")
            axs[1, j].stairs(weight, edge, color=color, lw=1.7)
            ee = np.interp(x, f.xi, smooth) if len(x) else np.array([])
            if len(q) and float(np.sum(q * q)) > 0:
                mean = np.average(ee, weights=q)
                sigma = np.sqrt(np.average((ee - mean) ** 2, weights=q))
                neff = q.sum() ** 2 / np.sum(q * q)
            else:
                mean = sigma = neff = np.nan
            if not (np.isfinite(neff) and neff >= 20):
                mean = sigma = np.nan
            axs[1, j].text(
                0.03,
                0.96,
                f"Q = {float(q.sum()):.2f} pC\nσ(Ez, axis) = {sigma:.1f} GV/m",
                transform=axs[1, j].transAxes,
                va="top",
                fontsize=10,
            )
            for ax in axs[:, j]:
                ax.axvspan(low, high, color=TEAL, alpha=0.08)
                for bound in (low, high):
                    ax.axvline(bound, color=TEAL, ls=":", lw=1.1)
                ax.set_xlim(edge[0], edge[-1])
            rows.append(
                dict(
                    iteration=it,
                    origin=o,
                    charge_pC=float(q.sum()),
                    mean_Ez_axis_GVm=float(mean),
                    sigma_Ez_axis_GVm=float(sigma),
                    effective_macroparticles=float(neff),
                    rear_xi_um=low,
                    front_xi_um=high,
                )
            )
        axs[0, 0].set_ylabel("On-axis Ez (GV/m)")
        axs[1, 0].set_ylabel("dQ/dξ (pC/µm)")
        for ax in axs[1, :]:
            ax.set_xlabel("Position relative to laser, ξ (µm)")
        fig.suptitle(
            f"N1 vs N2 · same on-axis wakefield · iteration {it}\nParticle-selected leading bunch (K ≥ 20 MeV); fields are on-axis proxies"
        )
        save(fig, dest / f"Field_and_charge_{it:05d}.png")
    pd.DataFrame(rows).to_csv(dest / "field_charge_metrics.csv", index=False)
    pd.DataFrame(skipped, columns=["iteration", "reason"]).to_csv(
        dest / "unresolved_snapshots.csv", index=False
    )


def cut_sensitivity(run, dest):
    s = run.sensitivity.copy()
    s.to_csv(dest / "boundary_sensitivity.csv", index=False)
    from numpy import errstate

    fig, axs = plt.subplots(2, 1, figsize=(9.4, 7), sharex=True, layout="constrained")
    for o in ("N1", "N2"):
        t = s[s.origin == o]
        ref = t[t.cut == "default"][
            ["iteration", "charge_pC", "mean_K_MeV", "relative_rms_spread"]
        ].set_index("iteration")
        variations = t[t.cut != "default"]
        wide = []
        for col in ("charge_pC", "relative_rms_spread"):
            p = variations.pivot(index="iteration", columns="cut", values=col)
            nominal = ref[col].reindex(p.index)
            change = p.sub(nominal, axis=0).abs().max(axis=1)
            if col == "charge_pC":
                with errstate(divide="ignore", invalid="ignore"):
                    change = 100 * change / nominal.replace(0, np.nan)
            wide.append(change)
        x = wide[0].index.map(run.snapshots.set_index("iteration").laser_z_um) - run.entrance_um
        for ax, y in zip(axs, wide):
            ax.plot(x, y, color=STYLES[o][0], ls=STYLES[o][1], label=o, lw=1.6)
    axs[0].set_ylabel("Max |ΔQ| / Q (%)")
    axs[1].set_ylabel("Max |Δ(relative spread)|")
    axs[0].legend(frameon=False)
    for ax in axs:
        shade(ax, run.config)
    axs[-1].set_xlabel("Laser propagation from entrance (µm)")
    fig.suptitle("Sensitivity to ±0.5 µm leading-cut boundaries (K ≥ 20 MeV)")
    save(fig, dest / "03_Boundary_sensitivity.png")
