"""Fixed, species-local particle ID trajectories within the selected leading bunch."""

import h5py
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .reader import SOURCE_NAMES, read_population, selected
from .figures import save, shade
from .core.measurements import component


def anchors(run):
    seeds = []
    for anchor in (10750, run.latest):
        if anchor not in run.panels:
            raise ValueError(f"Anchor iteration {anchor} missing")
        panel = run.panels[anchor]
        for o in ("N1", "N2"):
            p = panel.populations[o]
            m = selected(p, panel.frame, threshold=20.0, compact=True)
            if p["id"] is None:
                raise ValueError(f"{o} has no particle IDs at {anchor}")
            inds = np.flatnonzero(m)
            inds = inds[np.argsort(-p["K"][inds], kind="stable")]
            found = []
            for j in inds:
                if all(abs(p["z"][j] - p["z"][k]) > 0.15 for k in found):
                    found.append(int(j))
                if len(found) == 3:
                    break
            for j in found:
                seeds.append(
                    dict(
                        origin=o,
                        id=int(p["id"][j]),
                        anchor_iteration=anchor,
                        anchor_K_MeV=float(p["K"][j]),
                        anchor_weight_pC=float(p["q"][j]),
                    )
                )
    return seeds


def track(run, dest):
    dest.mkdir(parents=True, exist_ok=True)
    ids = anchors(run)
    pd.DataFrame(
        ids, columns=["origin", "id", "anchor_iteration", "anchor_K_MeV", "anchor_weight_pC"]
    ).to_csv(dest / "selected_ids.csv", index=False)
    if not ids:
        return
    rows = []
    by_species = {
        o: {s["id"]: s["anchor_weight_pC"] for s in ids if s["origin"] == o} for o in ("N1", "N2")
    }
    for n, it in enumerate(run.chosen, 1):
        if n == 1 or n % 100 == 0 or n == len(run.chosen):
            print(f"  Fixed-ID tracking: {n}/{len(run.chosen)}", flush=True)
        path = run.index[it][0]
        snap = run.snapshots.set_index("iteration").loc[it]
        for o, species in zip(("N1", "N2"), SOURCE_NAMES):
            with h5py.File(path, "r") as h:
                g = h[f"data/{it}/particles/{species}"]
                p_ids = np.asarray(g["id"][()]) if "id" in g else np.empty(0, np.uint64)
                p = read_population(path, it, species)
                if len(np.unique(p_ids)) != len(p_ids):
                    raise ValueError(f"Duplicate {o} IDs at {it}")
                positions = {int(v): j for j, v in enumerate(p_ids) if int(v) in by_species[o]}
                for pid, q_ref in by_species[o].items():
                    j = positions.get(pid)
                    result = dict(
                        origin=o,
                        id=pid,
                        iteration=it,
                        laser_distance_um=float(snap.laser_z_um - run.entrance_um),
                        observed=j is not None,
                        K_MeV=np.nan,
                        xi_um=np.nan,
                        r_um=np.nan,
                        x_um=np.nan,
                        y_um=np.nan,
                        gathered_Ez_GVm=np.nan,
                        inside_leading_at_snapshot=False,
                    )
                    if j is not None:
                        if not np.isclose(float(p["q"][j]), q_ref, rtol=1e-6, atol=1e-9):
                            raise ValueError(f"{o}:{pid} weighting differs at iteration {it}")
                        xi = float(p["z"][j] - snap.laser_z_um)
                        result.update(
                            K_MeV=float(p["K"][j]),
                            xi_um=xi,
                            x_um=float(p["x"][j]),
                            y_um=float(p["y"][j]),
                            r_um=float(np.hypot(p["x"][j], p["y"][j])),
                            inside_leading_at_snapshot=bool(
                                snap.bunch_status == "resolved"
                                and snap.bunch_rear_xi_um <= xi <= snap.bunch_front_xi_um
                            ),
                        )
                        if "E/z" in g:
                            result["gathered_Ez_GVm"] = float(
                                component(g["E/z"], len(p_ids), np.array([j], int))[0] / 1e9
                            )
                    rows.append(result)
    t = pd.DataFrame(rows)
    t.to_csv(dest / "fixed_id_trajectories.csv", index=False)
    for o in ("N1", "N2"):
        sub = t[t.origin == o]
        seeds = [s for s in ids if s["origin"] == o]
        fig, axs = plt.subplots(3, 1, figsize=(10, 9), sharex=True, layout="constrained")
        for entry in seeds:
            pid = entry["id"]
            stage = entry["anchor_iteration"]
            a = sub[sub.id == pid]
            for ax, col in zip(axs, ("K_MeV", "xi_um", "r_um")):
                ax.plot(a.laser_distance_um, a[col], lw=1.2, label=f"ID {pid} (anchor {stage})")
        for ax, lab in zip(axs, ("Kinetic energy (MeV)", "ξ (µm)", "Radius (µm)")):
            ax.set_ylabel(lab)
            shade(ax, run.config)
        axs[0].legend(frameon=False, ncol=2, fontsize=7)
        axs[-1].set_xlabel("Laser propagation from entrance (µm)")
        fig.suptitle(f"{o}: fixed leading-bunch particle IDs · missing records shown as gaps")
        save(fig, dest / f"01_{o}_Fixed_trajectories.png")
        fig, ax = plt.subplots(figsize=(9.6, 4.8), layout="constrained")
        for entry in seeds:
            a = sub[sub.id == entry["id"]]
            ax.plot(a.laser_distance_um, a.gathered_Ez_GVm, lw=1.3, label=f'ID {entry["id"]}')
        ax.axhline(0, color=".5", lw=0.75)
        shade(ax, run.config)
        ax.set(
            xlabel="Laser propagation from entrance (µm)",
            ylabel="Gathered Ez (GV/m)",
            title=f"{o}: local Ez sampled by fixed particle IDs",
        )
        ax.legend(frameon=False, ncol=2, fontsize=7)
        save(fig, dest / f"02_{o}_Gathered_Ez.png")


def overlap_report(run, dest):
    """Comparison of original and extension branches, leading N1/N2 only."""
    from openpmd_viewer import OpenPMDTimeSeries
    from .core.fields import read_frame
    from .core import particles
    from .reader import stats_record, combine

    dest.mkdir(parents=True, exist_ok=True)
    rows = []
    fields = []
    series_cache = {}
    for it in (10000, 10050, 10200, 10400, 10600, 10750):
        frame_rows = []
        for label, index in [("Original", run.original_index), ("Restart", run.extension_index)]:
            path = index[it][0]
            folder = path.parent
            if folder not in series_cache:
                series_cache[folder] = OpenPMDTimeSeries(
                    str(folder), check_all_files=False, backend="h5py"
                )
            f = read_frame(series_cache[folder], it, run.config, save_maps=False)
            n1 = read_population(path, it, SOURCE_NAMES[0])
            n2 = read_population(path, it, SOURCE_NAMES[1])
            f.bunch = particles.detect_bunch(combine(n1, n2), f)
            frame_rows.append(f)
            for o, p in [("N1", n1), ("N2", n2)]:
                rows.append(dict(branch=label, **stats_record(p, f, run.label, o, 20.0)))
        a, b = frame_rows
        x = a.xi + a.laser_um
        y = b.xi + b.laser_um
        inside = (x >= y[0]) & (x <= y[-1])
        ref = a.ez_axis[inside]
        other = np.interp(x[inside], y, b.ez_axis)
        norm = float(np.sqrt(np.mean(ref**2))) if len(ref) else np.nan
        diff = float(np.sqrt(np.mean((ref - other) ** 2)) / norm) if norm > 0 else np.nan
        fields.append(
            dict(
                iteration=it,
                laser_shift_um=b.laser_um - a.laser_um,
                Ez_axis_normalised_RMS_difference=diff,
                original_leading_status=a.bunch.status,
                restart_leading_status=b.bunch.status,
            )
        )
    beam = pd.DataFrame(rows)
    beam.to_csv(dest / "overlap_leading_N1_N2.csv", index=False)
    field = pd.DataFrame(fields)
    field.to_csv(dest / "overlap_on_axis_field.csv", index=False)
    keys = ["iteration", "origin"]
    metrics = [
        "charge_pC",
        "mean_K_MeV",
        "relative_rms_spread",
        "rms_spread_MeV",
        "normalised_emittance_x_mm_mrad",
        "normalised_emittance_y_mm_mrad",
    ]
    old = beam[beam.branch == "Original"].set_index(keys)[metrics]
    new = beam[beam.branch == "Restart"].set_index(keys)[metrics]
    change = new - old
    change.columns = [c + "_restart_minus_original" for c in change.columns]
    change.reset_index().to_csv(dest / "overlap_differences.csv", index=False)
    print(
        "Overlap maximum normalised on-axis Ez RMS difference:",
        field.Ez_axis_normalised_RMS_difference.max(),
        flush=True,
    )
