"""Locate the peak-energy electron in the main-population window and follow its saved identity."""

import json

import h5py
import numpy as np
import pandas as pd
from scipy.constants import c, e, m_e

from .fields import MC2_MEV, XI_LABEL
from .plots import BLUE, ORANGE, finish, summary_axes, wake_frames

FIELDS = ("x_um", "y_um", "z_um", "xi_um", "r_um", "ux", "uy", "uz", "energy_MeV",
          "weight_pC", "gathered_ez_GVm", "in_first_bucket")


def scalar(group, key, row, fallback=np.nan):
    if key not in group:
        return fallback
    node = group[key]
    value = node[row] if isinstance(node, h5py.Dataset) else node.attrs["value"]
    return float(value) * float(node.attrs.get("unitSI", 1.))


def measure(group, row, snapshot):
    position = {key: 1e6*(scalar(group, f"position/{key}", row)
                          + scalar(group, f"positionOffset/{key}", row, 0.)) for key in "xyz"}
    momentum = {f"u{key}": scalar(group, f"momentum/{key}", row)/(m_e*c) for key in "xyz"}
    xi = position["z"] - snapshot.laser_z_um
    low, high = snapshot.bucket_low_xi_um, snapshot.bucket_high_xi_um
    return dict(x_um=position["x"], y_um=position["y"], z_um=position["z"], xi_um=xi,
                r_um=np.hypot(position["x"], position["y"]), **momentum,
                energy_MeV=MC2_MEV*(np.sqrt(1 + sum(u*u for u in momentum.values())) - 1),
                weight_pC=scalar(group, "weighting", row)*e*1e12,
                gathered_ez_GVm=scalar(group, "E/z", row)/1e9,
                in_first_bucket=(float(low <= xi <= high) if np.isfinite(low) else np.nan))


def follow(run, peak):
    tracked_id = int(peak["id"]) if peak["id"] else None
    records = []
    for it, snap in run.snapshots.iterrows():
        status = "absent from saved forward particles" if tracked_id is not None else "peak ID unavailable"
        values = dict.fromkeys(FIELDS, np.nan)
        with h5py.File(run.files[it][0], "r") as source:
            group = source[f"data/{it}/particles/{peak['species']}"]
            hits = []
            if tracked_id is not None and "id" in group:
                hits = np.flatnonzero(group["id"][()] == tracked_id)
            elif tracked_id is not None:
                status = "IDs unavailable in this snapshot"
            if it == peak["iteration"]:
                values = measure(group, peak["row"], snap)
                status = "peak record" if len(hits) == 1 else "peak record, ID ambiguous or unavailable"
            elif len(hits) > 1:
                status = "duplicate particle ID"
            elif len(hits) == 1:
                measured = measure(group, int(hits[0]), snap)
                if np.isclose(measured["weight_pC"], peak["weight_pC"], rtol=1e-7, atol=1e-12):
                    status, values = "observed", measured
                else:
                    status = "particle weight differs from peak record"
        records.append(dict(iteration=int(it), time_ps=snap.time_ps,
                            distance_from_entrance_um=snap.distance_from_entrance_um,
                            bucket_low_xi_um=snap.bucket_low_xi_um, bucket_high_xi_um=snap.bucket_high_xi_um,
                            species=peak["species"], id=peak["id"], status=status, **values))
    track = pd.DataFrame(records)
    peak_row = track.loc[track.iteration.eq(peak["iteration"])].iloc[0]
    if not (np.isclose(peak_row.energy_MeV, peak["energy_MeV"])
            and np.isclose(peak_row.xi_um, peak["xi_um"])):
        raise ValueError("The tracked peak record does not agree with the main-population scan.")
    if "ambiguous" in peak_row.status:
        other = track.iteration.ne(peak["iteration"])
        track.loc[other, list(FIELDS)] = np.nan
        track.loc[other, "status"] = "peak identity unavailable or ambiguous"
    return track


def mark_peak(axes, peak_distance):
    for ax in axes:
        ax.axvline(peak_distance, color=".4", lw=1, ls=":", alpha=.8)


def traces(table, leader, peak, folder):
    x = table.distance_from_entrance_um.to_numpy()
    title = f"Peak-energy {peak['species'].replace('_', ' ')} record"
    peak_distance = table.loc[table.iteration.eq(peak["iteration"]), "distance_from_entrance_um"].iat[0]
    fig, (ax,) = summary_axes([XI_LABEL], "Longitudinal position in the wake", "Laser distance from entrance (µm)")
    ax.fill_between(x, table.bucket_low_xi_um.to_numpy(), table.bucket_high_xi_um.to_numpy(),
                    color="#d9e9ef", label="Main-population window")
    winners = table[["iteration", "distance_from_entrance_um"]].merge(leader[["iteration", "xi_um"]],
                on="iteration", how="left", validate="one_to_one")
    ax.plot(x, winners.xi_um, ls="--", lw=1.35, color=ORANGE, label="Each snapshot’s energy leader")
    ax.plot(x, table.xi_um, color=BLUE, lw=1.9, marker=".", ms=2.5, label="Fixed peak-energy particle")
    ax.scatter(peak_distance, peak["xi_um"], color=BLUE, s=30, zorder=4)
    ax.axhline(0, color=".6", lw=.7)
    mark_peak((ax,), peak_distance)
    ax.legend(frameon=False)
    finish(fig, folder / "01_Longitudinal_trajectory.png")

    fig, axes = summary_axes(["Transverse position (µm)", "Radius (µm)"], title,
                             "Laser distance from entrance (µm)")
    for key, color, label in (("x_um", BLUE, "x"), ("y_um", ORANGE, "y")):
        axes[0].plot(x, table[key], color=color, lw=1.6, marker=".", ms=2, label=label)
    axes[0].legend(frameon=False)
    axes[1].plot(x, table.r_um, color=BLUE, lw=1.6, marker=".", ms=2)
    axes[1].axhline(2., color=".55", ls="--", lw=.8)
    mark_peak(axes, peak_distance)
    finish(fig, folder / "02_Transverse_trajectory.png")

    fig, axes = summary_axes(["Kinetic energy (MeV)", "Gathered Eᶻ at particle (GV/m)"], title,
                             "Laser distance from entrance (µm)")
    axes[0].plot(x, table.energy_MeV, color=BLUE, lw=1.6, marker=".", ms=2)
    axes[0].scatter(peak_distance, peak["energy_MeV"], color=BLUE, s=28)
    axes[1].plot(x, table.gathered_ez_GVm, color=BLUE, lw=1.6, marker=".", ms=2)
    axes[1].axhline(0, color=".55", lw=.8)
    if table.gathered_ez_GVm.isna().all():
        axes[1].text(.5, .5, "Gathered longitudinal field unavailable", transform=axes[1].transAxes, ha="center")
    mark_peak(axes, peak_distance)
    finish(fig, folder / "03_Energy_and_local_field.png")


def render_track(run, wake_panels, folder):
    (folder / "data").mkdir(parents=True)
    if not run.leaders:
        status = "Peak-electron figures unavailable. No forward particles were found in a resolved main-population window."
        wake_frames(wake_panels, folder, tracked_positions={})
        (folder / "tracking.md").write_text(status + "\n")
        return status
    peak = max(run.leaders, key=lambda row: row["energy_MeV"])
    leader = pd.DataFrame(run.leaders)
    table = follow(run, peak)
    leader.to_csv(folder / "data/main_population_energy_leaders.csv", index=False)
    table.to_csv(folder / "data/trajectory.csv", index=False)
    (folder / "data/peak.json").write_text(json.dumps(peak, indent=2) + "\n")
    traces(table, leader, peak, folder)
    wake_frames(wake_panels, folder, tracked_positions=table.set_index("iteration").to_dict("index"))
    name = f"ID {peak['id']}" if peak["id"] else f"diagnostic row {peak['row']}"
    status = (f"Peak energy in the main-population window was {peak['energy_MeV']:.2f} MeV at iteration {peak['iteration']:,} "
              f"for {name} in `{peak['species']}`. Position figures are in `06_peak_electron/`.")
    guide = (
        "The peak is selected across saved snapshots and both electron species, using positive-weight "
        "forward particles with `u_z ≥ 1` inside the longitudinal selection window. The trajectory follows "
        "the same species and particle ID. A separate curve shows the position of the current energy leader "
        "at each saved snapshot. Gaps mark an absent or ambiguous ID in the saved forward diagnostics. "
        "The density and field figures match the snapshots, axes and colour scales in `01_wake`. "
        "The yellow marker gives the tracked electron's projection onto the plotted plane at (ξ, x). "
        "The annotation reports the full radius r = √(x² + y²). The marker is absent when the record "
        "is missing or its projection lies outside the plotted range. The gold line in the on-axis "
        "field panel shows the tracked ξ. The energy figure uses the field gathered at the particle. "
        "The trajectory can extend outside the selection window before or after the peak."
    )
    (folder / "tracking.md").write_text(f"# Peak-energy electron\n\n{status}\n\n{guide}\n")
    return status
