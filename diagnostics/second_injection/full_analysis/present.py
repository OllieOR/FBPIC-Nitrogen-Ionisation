"""Wake, laser and species-resolved beam plots for the short double-injection run."""

from dataclasses import dataclass
import json
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import pandas as pd
from scipy.constants import e

from .core import plots, separatrix, measurements, particles
from .reader import STAGES, PLOT_STAGES, SOURCE_NAMES

PARTS = ("01_wake", "02_laser", "03_electrons", "04_injection", "05_separatrix")
COLORS = {"N1": plots.BLUE, "N2": plots.ORANGE, "N_total": plots.TEAL}


@dataclass
class PlotView:
    label: str
    config: dict
    entrance_um: float
    laser: pd.DataFrame
    beam: pd.DataFrame
    sensitivity: pd.DataFrame


def case_views(runs, area="leading", threshold=0.0):
    return [
        PlotView(
            r.label,
            r.config,
            r.entrance_um,
            r.laser,
            r.scope(area=area, threshold=threshold),
            r.sensitivity,
        )
        for r in runs
    ]


def draw_metric_set(runs, folder, area, threshold):
    views = case_views(runs, area=area, threshold=threshold)
    labels = {v.label: v.beam for v in views}
    quality = {}
    features = (
        "mean_K_MeV",
        "relative_rms_spread",
        "rms_spread_MeV",
        "compact_fraction",
        "rms_x_um",
        "rms_y_um",
        "rms_divergence_x_mrad",
        "rms_divergence_y_mrad",
        "normalised_emittance_x_mm_mrad",
        "normalised_emittance_y_mm_mrad",
    )
    for label, table in labels.items():
        filtered = table.copy()
        filtered.loc[~filtered.effective_macroparticles.ge(20), list(features)] = np.nan
        quality[label] = filtered
    caption = f"{area.replace('_', ' ')} selection · K ≥ {threshold:g} MeV"
    metrics = (
        (
            "01_Charge.png",
            [("Charge (pC)", "charge_pC", 1), ("Within 2 µm (pC)", "compact_charge_pC", 1)],
            labels,
        ),
        ("02_Mean_energy.png", [("Mean K (MeV)", "mean_K_MeV", 1)], quality),
        (
            "03_Relative_spread.png",
            [
                ("Relative RMS spread (%)", "relative_rms_spread", 100),
                ("Absolute RMS spread (MeV)", "rms_spread_MeV", 1),
            ],
            quality,
        ),
        ("04_Maximum_energy.png", [("Maximum K (MeV)", "maximum_K_MeV", 1)], labels),
        ("05_Compact_fraction.png", [("Charge within 2 µm (%)", "compact_fraction", 100)], quality),
        (
            "06_RMS_beam_size.png",
            [("RMS x (µm)", "rms_x_um", 1), ("RMS y (µm)", "rms_y_um", 1)],
            quality,
        ),
        (
            "07_RMS_divergence.png",
            [
                ("RMS divergence x (mrad)", "rms_divergence_x_mrad", 1),
                ("RMS divergence y (mrad)", "rms_divergence_y_mrad", 1),
            ],
            quality,
        ),
        (
            "08_Normalised_emittance.png",
            [
                ("Emittance x (mm·mrad)", "normalised_emittance_x_mm_mrad", 1),
                ("Emittance y (mm·mrad)", "normalised_emittance_y_mm_mrad", 1),
            ],
            quality,
        ),
        (
            "09_Figure_of_merit.png",
            [("F (pC·MeV / mm·mrad)", "F_mean_pC_MeV_per_mm_mrad", 1)],
            labels,
        ),
    )
    for name, panels, tables in metrics:
        plots.series_figure(
            folder / name, caption, tables, panels, runs[0].config, log_y=name.startswith("09_")
        )


def plot_origin_curves(run, folder, area="leading", threshold=20):
    keys = ("N1", "N2", "N_total")
    tables = {origin: run.scope(origin, area, threshold) for origin in keys}
    for name, metric, title, scale in (
        (
            "01_First_vs_second_charge.png",
            "charge_pC",
            "First and second nitrogen injector charge",
            1,
        ),
        (
            "02_First_vs_second_mean_energy.png",
            "mean_K_MeV",
            "First and second injector mean energy",
            1,
        ),
        (
            "03_First_vs_second_spread.png",
            "relative_rms_spread",
            "First and second injector relative RMS energy spread",
            100,
        ),
        (
            "04_First_vs_second_compact_charge.png",
            "compact_charge_pC",
            "First and second injector near-axis charge",
            1,
        ),
        (
            "05_First_vs_second_emittance_x.png",
            "normalised_emittance_x_mm_mrad",
            "First and second injector normalised x-emittance",
            1,
        ),
    ):
        plots.series_figure(
            folder / (area + "_" + name),
            title + f" · {area} · K ≥ {threshold} MeV",
            tables,
            [(metric.replace("_", " ") + (" (%)" if scale == 100 else ""), metric, scale)],
            run.config,
        )


def wake_and_separatrix(runs, wake, sep):
    paired = []
    wake_stages = []
    all_contours, all_markers = [], []
    for it in STAGES:
        if any(it not in r.panels for r in runs):
            continue
        stage = f"{it:05d}"
        maps, sep_panels = [], []
        for r in runs:
            p = r.panels[it]
            frame = p.frame
            maps.append((frame, r.label, r.config))
            np.savez_compressed(
                wake / "data" / f"{r.label.replace(' ', '_')}_{stage}.npz",
                xi_um=frame.xi,
                r_um=frame.r,
                electron_density_m3=frame.ne,
                Ez_mode0_GVm=frame.ez,
                Ez_axis_GVm=frame.ez_axis,
            )
            paired.append(
                dict(
                    case=r.label,
                    iteration=it,
                    laser_position_um=frame.laser_um,
                    distance_from_entrance_um=frame.laser_um - r.entrance_um,
                    bucket_status=frame.bucket_status,
                    bunch_status=frame.bunch.status,
                    bunch_rear_um=frame.bunch.low,
                    bunch_front_um=frame.bunch.high,
                )
            )
            model, status = separatrix.contours(frame)
            sep_panels.append((frame, model, status, p.markers, r.label))
            all_contours.append(
                dict(
                    case=r.label,
                    iteration=it,
                    status=status,
                    beta_reference=frame.beta,
                    model_rear=model.get("rear", np.nan),
                    model_front=model.get("front", np.nan),
                )
            )
            for tag, xi, uz, _row in p.markers:
                all_markers.append(
                    dict(case=r.label, iteration=it, species_and_id=tag, xi_um=xi, uz=uz)
                )
        wake_stages.append((stage, maps))
        separatrix.draw(sep_panels, sep / f"{stage}_Frozen_separatrix.png", common_range=True)
    if not wake_stages:
        raise RuntimeError("No common map snapshots")
    plots.wake_frames(wake_stages, wake)
    pairs = pd.DataFrame(paired)
    pairs["offset_from_double_um"] = pairs.distance_from_entrance_um - pairs.groupby(
        "iteration"
    ).distance_from_entrance_um.transform("first")
    pairs.to_csv(wake / "matched_snapshots.csv", index=False)
    pd.DataFrame(all_contours).to_csv(sep / "data" / "contour_status.csv", index=False)
    pd.DataFrame(
        all_markers, columns=["case", "iteration", "species_and_id", "xi_um", "uz"]
    ).to_csv(sep / "data" / "particle_markers.csv", index=False)


def plot_double_phase(run, dest):
    its = [it for it in PLOT_STAGES if it in run.panels]
    if not its:
        return
    all_energy = []
    raw = {}
    for it in its:
        p = run.panels[it]
        for origin in ("N1", "N2"):
            data = p.populations[origin]
            chosen = particles.bunch_selection(data, p.frame) & (data["K"] >= 20)
            raw[(it, origin)] = (
                data["z"][chosen] - p.frame.laser_um,
                data["uz"][chosen],
                data["q"][chosen],
            )
            if np.any(chosen):
                all_energy.append(float(data["uz"][chosen].max()))
    maxi = max(all_energy + [50])
    edges_x = np.linspace(-32, 4, 201)
    edges_u = np.linspace(1, np.ceil((maxi + 1) / 50) * 50 + 1, 221)
    plot_data = []
    for it in its:
        for origin in ("N1", "N2"):
            xi, uz, q = raw[(it, origin)]
            H = np.histogram2d(xi, uz, bins=(edges_x, edges_u), weights=q)[0].T
            plot_data.append(H)
    ymax = max((h.max(initial=0) for h in plot_data), default=0)
    norm = LogNorm(max(1e-10, ymax * 1e-5), max(1e-9, ymax))
    fig, axarr = plt.subplots(
        2,
        len(its),
        figsize=(4.2 * len(its), 7.8),
        sharex=True,
        sharey=True,
        squeeze=False,
        layout="constrained",
    )
    for j, it in enumerate(its):
        for i, origin in enumerate(("N1", "N2")):
            ax = axarr[i, j]
            H = plot_data[2 * j + i]
            img = ax.pcolormesh(
                edges_x, edges_u, np.ma.masked_less_equal(H, 0), cmap="magma", norm=norm
            )
            p = run.panels[it]
            if p.frame.bucket is not None:
                for bound in p.frame.bucket:
                    ax.axvline(bound, ls=":", color=".7")
            if p.frame.bunch.resolved:
                for bound in (p.frame.bunch.low, p.frame.bunch.high):
                    ax.axvline(bound, ls="--", color="#28688c", lw=1.1)
            ax.set_title(f"{origin} · iteration {it}", fontsize=10)
            ax.grid(False)
    fig.supxlabel("Position relative to laser, ξ (µm)")
    fig.supylabel(r"$u_z = p_z/(m_e c)$")
    fig.colorbar(img, ax=axarr.ravel().tolist(), label="Charge per bin (pC)")
    fig.suptitle(
        "N1 and N2 in the leading window · K ≥ 20 MeV\nGrey: first bucket, blue: leading window",
        fontsize=13,
    )
    plots.finish(fig, dest)
    np.savez_compressed(
        dest.with_suffix(".npz"),
        iteration=np.array(its),
        origins=np.array(["N1", "N2"]),
        xi_edges_um=edges_x,
        uz_edges=edges_u,
        hist_charge_pC=np.array(plot_data).reshape(len(its), 2, len(edges_u) - 1, len(edges_x) - 1),
    )


def plot_spectra(run, out):
    its = [it for it in PLOT_STAGES if it in run.panels]
    last = run.latest
    if last not in its and last in run.panels:
        its.append(last)
    rows = []
    fig, axs = plt.subplots(
        len(its), 1, figsize=(9.5, 3.0 * len(its)), sharex=True, squeeze=False, layout="constrained"
    )
    hi = 100.0
    for it in its:
        for origin in ("N1", "N2"):
            p = run.panels[it].populations[origin]
            mask = particles.bunch_selection(p, run.panels[it].frame) & (p["K"] >= 20)
            hi = max(hi, float(p["K"][mask].max(initial=0)))
    bins = np.linspace(0, np.ceil(hi / 10) * 10 + 10, 80)
    for ax, it in zip(axs[:, 0], its):
        for origin in ("N1", "N2"):
            p = run.panels[it].populations[origin]
            m = particles.bunch_selection(p, run.panels[it].frame) & (p["K"] >= 20)
            hist, _ = np.histogram(p["K"][m], bins=bins, weights=p["q"][m])
            ax.step(
                bins[:-1],
                hist / np.diff(bins),
                where="post",
                lw=1.7,
                color=COLORS[origin],
                label=origin,
            )
            for low, high, charge in zip(bins[:-1], bins[1:], hist):
                if charge > 0:
                    rows.append(
                        dict(
                            iteration=it,
                            origin=origin,
                            bin_lower_MeV=low,
                            bin_upper_MeV=high,
                            charge_pC=charge,
                        )
                    )
        ax.set_title(f"Iteration {it}", loc="left")
        ax.set_ylabel("dQ/dK (pC/MeV)")
        ax.grid(axis="y", alpha=0.15)
    axs[0, 0].legend(frameon=False)
    axs[-1, 0].set_xlabel("Kinetic energy (MeV)")
    fig.suptitle("N1 and N2 leading-window spectra · K ≥ 20 MeV", fontsize=13)
    plots.finish(fig, out / "07_N1_N2_leading_spectra.png")
    pd.DataFrame(
        rows, columns=["iteration", "origin", "bin_lower_MeV", "bin_upper_MeV", "charge_pC"]
    ).to_csv(out / "data/leading_spectra.csv", index=False)


def release_history(run, out):
    history = measurements.file_index(run.path / "particle_history/hdf5")
    if not history:
        (out / "NO_HISTORY.txt").write_text(
            "Unfiltered particle histories missing: release-history plot omitted.\n"
        )
        return
    seen = {s: set() for s in SOURCE_NAMES}
    rows = []
    for it, (file, time) in sorted(history.items()):
        for species in SOURCE_NAMES:
            with h5py.File(file, "r") as f:
                group = f.get(f"data/{it}/particles/{species}")
                if group is None or "id" not in group or "weighting" not in group:
                    rows.append(
                        dict(
                            iteration=it,
                            time_ps=time * 1e12,
                            origin=species,
                            new_first_recorded_charge_pC=np.nan,
                            total_saved_charge_pC=np.nan,
                            status="missing species or IDs",
                        )
                    )
                    continue
                ids = np.asarray(group["id"][()])
                if ids.dtype.kind not in "ui" or len(np.unique(ids)) != len(ids):
                    raise ValueError(f"Duplicate/non-integer IDs in {species} iteration {it}")
                q = measurements.component(group["weighting"], len(ids)) * e * 1e12
                new = np.fromiter(
                    (int(key) not in seen[species] for key in ids), dtype=bool, count=len(ids)
                )
                seen[species].update(map(int, ids[new]))
                rows.append(
                    dict(
                        iteration=it,
                        time_ps=time * 1e12,
                        origin=species,
                        new_first_recorded_charge_pC=float(q[new].sum()),
                        total_saved_charge_pC=float(q.sum()),
                        status="first recorded in saved unfiltered history",
                    )
                )
    table = pd.DataFrame(rows)
    table.to_csv(out / "data/first_recorded_nitrogen_release.csv", index=False)
    fig, axs = plt.subplots(2, 1, figsize=(9.5, 7.3), sharex=True, layout="constrained")
    for origin, color in ((SOURCE_NAMES[0], COLORS["N1"]), (SOURCE_NAMES[1], COLORS["N2"])):
        d = table.loc[table.origin.eq(origin)]
        for ax, col in zip(axs, ("new_first_recorded_charge_pC", "total_saved_charge_pC")):
            ax.plot(d.iteration, d[col], lw=1.8, label=origin, color=color)
    axs[0].set_ylabel("First recorded charge (pC)")
    axs[1].set_ylabel("Total saved charge (pC)")
    axs[-1].set_xlabel("Simulation iteration")
    for ax in axs:
        ax.axvspan(3500, 4500, color="#6b789d", alpha=0.12, label="Approx. second N region")
        ax.grid(axis="y", alpha=0.16)
    axs[0].legend(frameon=False)
    fig.suptitle("Nitrogen electron first observations · not exact birth or trapping times")
    plots.finish(fig, out / "02_First_recorded_N1_N2.png")


def density_profile(run, out):
    profile_file = run.path / "prescribed_density_profile.csv"
    if not profile_file.is_file():
        raise ValueError(f"Missing archived prescribed density profile: {profile_file}")
    values = pd.read_csv(profile_file)
    values.columns = [column.strip().replace("_m-3", "_m3") for column in values.columns]
    needed = (
        "z_um",
        "helium_nuclei_m3",
        "first_N_nuclei_m3",
        "second_N_nuclei_m3",
        "preK_reference_electrons_m3",
        "fully_stripped_reference_electrons_m3",
    )
    if any(s not in values.columns for s in needed):
        raise ValueError(
            f"Prescribed density CSV missing columns {set(needed)-set(values.columns)}"
        )
    values.to_csv(out / "data/prescribed_density_profile.csv", index=False)
    fig, axs = plt.subplots(2, 1, figsize=(10, 7.6), sharex=True, layout="constrained")
    for label, col, color in (
        ("Helium", "helium_nuclei_m3", plots.BLUE),
        ("First nitrogen", "first_N_nuclei_m3", plots.ORANGE),
        ("Second nitrogen", "second_N_nuclei_m3", plots.TEAL),
    ):
        axs[0].plot(values.z_um, values[col] / 1e24, label=label, color=color, lw=1.8)
    for label, col, style in (
        ("Pre-K reference", "preK_reference_electrons_m3", "-"),
        ("Fully stripped reference", "fully_stripped_reference_electrons_m3", "--"),
        ("Initially loaded electrons", "initial_free_electrons_m3", ":"),
    ):
        if col in values:
            axs[1].plot(values.z_um, values[col] / 1e24, label=label, ls=style, lw=1.8)
    for ax in axs:
        ax.axvspan(100, 110, color="#d29a32", alpha=0.15)
        ax.axvspan(175, 205, color="#6b789d", alpha=0.13)
        ax.grid(axis="y", alpha=0.15)
        ax.set_xlim(0, 265)
        ax.legend(frameon=False)
        ax.set_ylabel(r"Density ($10^{24}$ m$^{-3}$)")
    axs[-1].set_xlabel("Laboratory z (µm)")
    fig.suptitle("Double-injection prescribed gas and electron-reference densities")
    plots.finish(fig, out / "01_Density_profile.png")


def render(runs, output):
    output = Path(output)
    for folder in PARTS:
        (output / folder / "data").mkdir(parents=True, exist_ok=True)
    wake, las, ele, inj, sep = (output / name for name in PARTS)
    d = next(run for run in runs if run.is_double)
    wake_and_separatrix(runs, wake, sep)
    pd.concat([r.laser.assign(case=r.label) for r in runs], ignore_index=True).to_csv(
        las / "data/laser_evolution.csv", index=False
    )
    pd.concat([r.beam for r in runs], ignore_index=True).to_csv(
        ele / "data/selected_beam_metrics.csv", index=False
    )
    pd.concat([r.snapshots for r in runs], ignore_index=True).to_csv(
        wake / "data/boundaries.csv", index=False
    )
    pd.concat([r.first_bucket_entry for r in runs], ignore_index=True).to_csv(
        inj / "data/newly_qualifying_nitrogen.csv", index=False
    )
    plots.laser_summary(case_views(runs), las)
    selection_dir = output / "00_selection_check"
    (selection_dir / "data").mkdir(parents=True, exist_ok=True)
    pd.concat([r.sensitivity for r in runs], ignore_index=True).to_csv(
        selection_dir / "data/rear_cut_sensitivity.csv", index=False
    )
    for floor, folder_name in ((20, "01_leading_20mev"), (100, "02_leading_100mev")):
        dest = ele / folder_name
        dest.mkdir()
        draw_metric_set(runs, dest, "leading", floor)
    source = ele / "05_injector_populations"
    source.mkdir()
    plot_origin_curves(d, source, "leading", 20)
    plot_double_phase(d, ele / "06_N1_N2_leading_phase.png")
    plot_spectra(d, ele)
    density_profile(d, inj)
    release_history(d, inj)
    new = d.first_bucket_entry
    for target in ("bucket", "leading"):
        segment = new.loc[new.scope.eq(target)]
        if segment.empty:
            continue
        fig, ax = plt.subplots(figsize=(9.3, 4.8), layout="constrained")
        for species, color in ((SOURCE_NAMES[0], plots.BLUE), (SOURCE_NAMES[1], plots.ORANGE)):
            part = segment.loc[segment.origin.eq(species)]
            ax.plot(
                part.distance_from_entrance_um,
                part.observed_new_qualifying_pC,
                color=color,
                lw=1.7,
                label=species,
            )
        plots.taper(ax, d.config, offset=d.entrance_um)
        ax.set(
            xlabel="Laser distance from plasma entrance (µm)",
            ylabel="First observed qualifying charge (pC)",
            title=f"Newly qualified K ≥ 20 MeV nitrogen electrons · {target}",
        )
        ax.grid(axis="y", alpha=0.15)
        ax.legend(frameon=False)
        plots.finish(fig, inj / f"03_First_qualified_{target}.png")
    from datetime import datetime, timezone

    (output / "source.json").write_text(
        json.dumps(
            {
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "runs": [run.source() for run in runs],
            },
            indent=2,
            default=str,
        )
    )
