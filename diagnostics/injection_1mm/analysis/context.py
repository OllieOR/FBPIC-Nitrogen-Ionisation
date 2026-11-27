"""Original run-level diagnostics restored around the focused leading-bunch suite.

The wake, laser and ionisation sections use the same science and plotting
functions as the original double_1mm analysis. Electron-beam metrics are
NEVER selected using the optional first-wake-period model in this module.
"""

from pathlib import Path
from types import SimpleNamespace
import h5py
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.constants import e

from .reader import STAGES, SOURCE_NAMES
from .core import plots, separatrix, measurements, particles
from .figures import STYLES


def restore_wake_and_separatrix(run, wake_dir, sep_dir, *, with_separatrix=True):
    wake_dir = Path(wake_dir)
    sep_dir = Path(sep_dir)
    (wake_dir / "data").mkdir(parents=True, exist_ok=True)
    if with_separatrix:
        (sep_dir / "data").mkdir(parents=True, exist_ok=True)
    frames = []
    rows = []
    model_rows = []
    marker_rows = []
    for it in STAGES:
        if it not in run.panels:
            continue
        panel = run.panels[it]
        f = panel.frame
        if f.ez is None or f.ne is None:
            raise ValueError(
                f"Wake maps were not retained for iteration {it}; scan must use collect_context=True"
            )
        # Reintroduce the old first-period model ONLY for wake/separatrix physics.
        # Never use it to choose the leading-bunch populations.
        try:
            f.bucket = measurements.first_bucket(f.xi, f.ez_axis, f.xi[0], f.xi[-1], f.density)
            f.bucket_status = "resolved"
        except ValueError as err:
            f.bucket = None
            f.bucket_status = str(err)
        frames.append((f"{it:05d}", [(f, run.label, run.config)]))
        np.savez_compressed(
            wake_dir / "data" / f"Wake_{it:05d}.npz",
            xi_um=f.xi,
            r_um=f.r,
            electron_density_m3=f.ne,
            Ez_mode0_GVm=f.ez,
            Ez_axis_GVm=f.ez_axis,
        )
        rows.append(
            dict(
                iteration=it,
                laser_z_um=f.laser_um,
                distance_from_entrance_um=f.laser_um - run.entrance_um,
                bucket_status=f.bucket_status,
                leading_status=f.bunch.status,
                leading_rear_xi_um=f.bunch.low,
                leading_front_xi_um=f.bunch.high,
            )
        )
        if not with_separatrix:
            continue
        model, status = separatrix.contours(f)
        # Markers are selected ONLY from the particle-defined leading bunch.
        markers = []
        for origin in ("N1", "N2"):
            p = panel.populations[origin]
            if p.get("id") is None:
                continue
            eligible = (
                particles.bunch_selection(p, f)
                & (p["K"] >= 20.0)
                & (np.hypot(p["x"], p["y"]) <= 2.0)
            )
            for j in np.flatnonzero(eligible):
                markers.append(
                    (
                        f'{origin}:{int(p["id"][j])}',
                        float(p["z"][j] - f.laser_um),
                        float(p["uz"][j]),
                        int(j),
                    )
                )
        markers.sort(key=lambda x: (-x[1], -x[2]))
        markers = markers[:5]
        for ident, xi, uz, j in markers:
            marker_rows.append(dict(iteration=it, species_id=ident, xi_um=xi, uz=uz))
        model_rows.append(
            dict(
                iteration=it,
                status=status,
                closed=bool(model.get("closed")),
                beta_reference=f.beta,
                first_bucket_resolved=f.bucket is not None,
            )
        )
        separatrix.draw(
            [(f, model, status, markers, run.label)],
            sep_dir / f"{it:05d}_Frozen_separatrix.png",
            common_range=True,
        )
    if not frames:
        raise ValueError("No wake snapshots available")
    plots.wake_frames(frames, wake_dir)
    pd.DataFrame(rows).to_csv(wake_dir / "data" / "wake_stage_status.csv", index=False)
    if with_separatrix:
        pd.DataFrame(model_rows).to_csv(sep_dir / "data" / "model_status.csv", index=False)
        pd.DataFrame(marker_rows, columns=["iteration", "species_id", "xi_um", "uz"]).to_csv(
            sep_dir / "data" / "leading_markers.csv", index=False
        )


def restore_laser(run, dest):
    dest = Path(dest)
    (dest / "data").mkdir(parents=True, exist_ok=True)
    if run.laser_full is None or run.laser_full.empty:
        raise ValueError("No original-style laser metrics; scan must use collect_context=True")
    run.laser_full.to_csv(dest / "data" / "laser_evolution.csv", index=False)
    source = SimpleNamespace(label=run.label, laser=run.laser_full, config=run.config)
    plots.laser_summary([source], dest, span=(0.0, 1000.0))


def density_profile(run, out):
    """Exactly the original prescribed-profile CSV; no parameter reconstruction."""
    out = Path(out)
    (out / "data").mkdir(parents=True, exist_ok=True)
    source = run.path / "prescribed_density_profile.csv"
    if not source.is_file() and hasattr(run, "original"):
        source = run.original / "prescribed_density_profile.csv"
    if not source.is_file():
        raise FileNotFoundError(source)
    values = pd.read_csv(source)
    values.columns = [c.strip().replace("_m-3", "_m3") for c in values.columns]
    needed = (
        "z_um",
        "helium_nuclei_m3",
        "first_N_nuclei_m3",
        "second_N_nuclei_m3",
        "preK_reference_electrons_m3",
        "fully_stripped_reference_electrons_m3",
    )
    if any(c not in values.columns for c in needed):
        raise ValueError(f"Archived gas profile lacks {sorted(set(needed)-set(values.columns))}")
    values.to_csv(out / "data" / "prescribed_density_profile.csv", index=False)
    fig, axs = plt.subplots(2, 1, figsize=(10, 7.6), sharex=True, layout="constrained")
    for label, col, color in [
        ("Helium", "helium_nuclei_m3", plots.BLUE),
        ("First nitrogen", "first_N_nuclei_m3", plots.ORANGE),
        ("Second nitrogen", "second_N_nuclei_m3", plots.TEAL),
    ]:
        axs[0].plot(values.z_um, values[col] / 1e24, label=label, color=color, lw=1.8)
    for label, col, style in [
        ("Pre-K reference", "preK_reference_electrons_m3", "-"),
        ("Fully stripped reference", "fully_stripped_reference_electrons_m3", "--"),
        ("Initially loaded electrons", "initial_free_electrons_m3", ":"),
    ]:
        if col in values:
            axs[1].plot(values.z_um, values[col] / 1e24, label=label, ls=style, lw=1.8)
    for ax in axs:
        ax.axvspan(100, 110, color="#d29a32", alpha=0.15)
        ax.axvspan(175, 205, color="#6b789d", alpha=0.13)
        ax.set_xlim(0, 265)
        ax.grid(axis="y", alpha=0.15)
        ax.legend(frameon=False)
        ax.set_ylabel(r"Density ($10^{24}$ m$^{-3}$)")
    axs[-1].set_xlabel("Laboratory z (µm)")
    fig.suptitle("Double-injection prescribed gas and electron-reference densities")
    plots.finish(fig, out / "01_Density_profile.png")


def release_history(run, out):
    """First recorded in saved unfiltered history; NOT an exact birth time."""
    out = Path(out)
    (out / "data").mkdir(parents=True, exist_ok=True)
    if not run.history_index:
        raise ValueError("Unfiltered nitrogen histories missing")
    seen = {s: set() for s in SOURCE_NAMES}
    rows = []
    for it, (file, time) in sorted(run.history_index.items()):
        with h5py.File(file, "r") as h:
            for origin, sp in [("N1", SOURCE_NAMES[0]), ("N2", SOURCE_NAMES[1])]:
                g = h.get(f"data/{it}/particles/{sp}")
                if g is None or "id" not in g or "weighting" not in g:
                    rows.append(
                        dict(
                            iteration=it,
                            time_ps=time * 1e12,
                            origin=origin,
                            new_first_recorded_charge_pC=np.nan,
                            total_saved_charge_pC=np.nan,
                            status="missing species or IDs",
                        )
                    )
                    continue
                ids = np.asarray(g["id"][()])
                q = measurements.component(g["weighting"], len(ids)) * e * 1e12
                if ids.dtype.kind not in "ui" or len(ids) != len(np.unique(ids)):
                    raise ValueError(f"Duplicate or noninteger IDs in {file} at {it}: {sp}")
                unseen = np.fromiter(
                    (int(j) not in seen[sp] for j in ids), dtype=bool, count=len(ids)
                )
                seen[sp].update(map(int, ids[unseen]))
                rows.append(
                    dict(
                        iteration=it,
                        time_ps=time * 1e12,
                        origin=origin,
                        new_first_recorded_charge_pC=float(q[unseen].sum()),
                        total_saved_charge_pC=float(q.sum()),
                        status="first recorded in saved unfiltered history",
                    )
                )
    table = pd.DataFrame(rows)
    table["distance_from_entrance_um"] = table.iteration.map(
        run.snapshots.set_index("iteration").distance_from_entrance_um
    )
    table.to_csv(out / "data" / "first_recorded_nitrogen_release.csv", index=False)
    fig, axs = plt.subplots(2, 1, figsize=(9.5, 7.3), sharex=True, layout="constrained")
    for origin in ("N1", "N2"):
        t = table.loc[table.origin.eq(origin)]
        for ax, col in zip(axs, ("new_first_recorded_charge_pC", "total_saved_charge_pC")):
            ax.plot(
                t.iteration,
                t[col],
                lw=1.8,
                label=origin,
                color=STYLES[origin][0],
                linestyle=STYLES[origin][1],
            )
    axs[0].set_ylabel("First recorded charge (pC)")
    axs[1].set_ylabel("Total saved charge (pC)")
    axs[-1].set_xlabel("Simulation iteration")
    for ax in axs:
        ax.axvspan(3500, 4500, color="#6b789d", alpha=0.12)
        ax.grid(axis="y", alpha=0.16)
    axs[0].legend(frameon=False)
    fig.suptitle("Nitrogen electron first observations · not exact birth or trapping times")
    plots.finish(fig, out / "02_First_recorded_N1_N2.png")
    return table


def seed_cohort(run, dest):
    """Original iteration-6000 fixed cohort, diagnosed using unfiltered histories."""
    dest = Path(dest)
    (dest / "data").mkdir(parents=True, exist_ok=True)
    if 6000 not in run.panels:
        raise ValueError("Iteration 6000 missing from selected wake stages")
    panel = run.panels[6000]
    f = panel.frame
    cols = (
        "case",
        "origin",
        "id",
        "charge_pC",
        "K_at_selection_MeV",
        "first_iteration",
        "first_z_um",
        "left_censored",
    )
    histories = []
    cohorts = []
    for origin in ("N1", "N2"):
        p = panel.populations[origin]
        m = particles.forward_inside(p, f) & (p["z"] < f.laser_um) & (p["K"] >= 5.0)
        if p["id"] is None:
            continue
        order = np.argsort(p["id"][m])
        ids = p["id"][m][order].astype(np.uint64)
        q = p["q"][m][order]
        K = p["K"][m][order]
        if len(ids) != len(np.unique(ids)):
            raise ValueError(f"Duplicate {origin} seed cohort IDs")
        first = np.full(len(ids), -1, int)
        z0 = np.full(len(ids), np.nan)
        for it, (file, t) in sorted(run.history_index.items()):
            if it > 6000:
                break
            with h5py.File(file, "r") as h:
                group = h.get(f'data/{it}/particles/{SOURCE_NAMES[0 if origin=="N1" else 1]}')
                if group is None or "id" not in group:
                    histories.append(
                        dict(
                            case=run.label,
                            origin=origin,
                            iteration=it,
                            recorded_pC=np.nan,
                            first_observed_pC=np.nan,
                            cumulative_pC=np.nan,
                        )
                    )
                    continue
                raw = np.asarray(group["id"][()])
                where = np.searchsorted(ids, raw)
                match = where < len(ids)
                match[match] &= ids[where[match]] == raw[match]
                at = where[match]
                if len(at) != len(np.unique(at)):
                    raise ValueError(f"Duplicate cohort ID in {file}")
                data = particles.load(group, with_ids=False, positions_only=True)
                if not np.allclose(data["q"][match], q[at], rtol=1e-7, atol=1e-12):
                    raise ValueError(f"{origin} cohort weights changed at {it}")
                newly = first[at] < 0
                first[at[newly]] = it
                z0[at[newly]] = data["z"][match][newly]
                histories.append(
                    dict(
                        case=run.label,
                        origin=origin,
                        iteration=it,
                        recorded_pC=float(q[at].sum()),
                        first_observed_pC=float(q[at[newly]].sum()),
                        cumulative_pC=float(q[first >= 0].sum()),
                    )
                )
        cohorts.extend(
            dict(zip(cols, row))
            for row in zip(
                [run.label] * len(ids),
                [origin] * len(ids),
                map(str, ids),
                q,
                K,
                first,
                z0,
                first == 0,
            )
        )
    samples = pd.DataFrame(cohorts, columns=cols)
    history = pd.DataFrame(histories)
    samples.to_csv(dest / "data" / "cohort_6000_first_positions.csv", index=False)
    history.to_csv(dest / "data" / "cohort_6000_history.csv", index=False)
    if samples.empty or history.empty:
        return
    fig, axs = plt.subplots(2, 1, figsize=(9.5, 7.3), layout="constrained")
    valid = samples[(samples.first_iteration > 0) & np.isfinite(samples.first_z_um)]
    bound = (
        min(-30.0, float(valid.first_z_um.min())) if len(valid) else -30.0,
        max(310.0, float(valid.first_z_um.max()) + 2) if len(valid) else 310.0,
    )
    bins = np.arange(np.floor(bound[0] / 2) * 2, np.ceil(bound[1] / 2) * 2 + 2.01, 2.0)
    for origin in ("N1", "N2"):
        t = samples[samples.origin == origin]
        s = t[(t.first_iteration > 0) & np.isfinite(t.first_z_um)]
        if len(s):
            axs[0].stairs(
                np.histogram(s.first_z_um, bins=bins, weights=s.charge_pC)[0],
                bins,
                color=STYLES[origin][0],
                ls=STYLES[origin][1],
                label=origin,
                lw=1.7,
            )
        h = history[history.origin == origin]
        axs[1].plot(
            h.iteration,
            h.cumulative_pC,
            color=STYLES[origin][0],
            ls=STYLES[origin][1],
            label=origin,
            lw=1.7,
        )
    axs[0].set(
        xlabel="First recorded laboratory z (µm)",
        ylabel="Charge per bin (pC)",
        title="First saved positions · iteration-6000 cohort",
    )
    axs[1].set(xlabel="Iteration", ylabel="Cumulative observed charge (pC)")
    axs[1].legend(frameon=False, fontsize=9)
    fig.suptitle(
        "Forward nitrogen behind laser · K ≥ 5 MeV at iteration 6000\n"
        "Not exact ionisation or trapping coordinates; left-censored records excluded from histogram"
    )
    plots.finish(fig, dest / "06_Seed_6000_origin_history.png")


def band_figures(run, dest):
    """The existing particle-level 20 MeV best-band metric, leading bunch only."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    run.band.to_csv(dest / "all_leading_band_metrics.csv", index=False)
    tables = {origin: run.band[run.band.origin == origin] for origin in ("N1", "N2")}
    for name, col, scale, title in [
        ("01_Best_band_charge.png", "F_band_pC", 1, "Charge in optimal 20 MeV band"),
        ("02_Best_band_centre.png", "F_band_center_MeV", 1, "Optimal 20 MeV band centre"),
        (
            "03_Best_band_above_150.png",
            "F_band_150_pC",
            1,
            "Optimal band with lower edge ≥ 150 MeV",
        ),
        (
            "04_Band_fraction.png",
            "F_band_fraction_of_leading",
            100,
            "Leading charge in optimal 20 MeV band",
        ),
    ]:
        fig, ax = plt.subplots(figsize=(9.4, 5.3), layout="constrained")
        for origin, t in tables.items():
            ax.plot(
                t.distance_from_entrance_um,
                t[col] * scale,
                color=STYLES[origin][0],
                ls=STYLES[origin][1],
                label=origin,
                lw=1.8,
            )
        ax.axvspan(100, 110, color="#d29a32", alpha=0.12)
        ax.axvspan(
            run.config["second_start"] * 1e6,
            run.config["second_end"] * 1e6,
            color="#7e4f92",
            alpha=0.1,
        )
        ax.set(
            xlim=(0, 1000),
            xlabel="Laser propagation from entrance (µm)",
            ylabel=(
                "Charge (pC)"
                if "charge" in name or "above" in name
                else "Energy (MeV)" if "centre" in name else "Charge fraction (%)"
            ),
            title=title + " · particle-defined leading bunch",
        )
        ax.legend(frameon=False)
        ax.grid(axis="y", alpha=0.15)
        fig.savefig(dest / name, dpi=185, bbox_inches="tight")
        plt.close(fig)
