#!/usr/bin/env python3
"""Restricted vs unrestricted ionisation: charge distribution and wakefield loading evidence.

Reads the original HDF5 fields and forward-saved electron particles. The leading
bunch windows are the *resolved windows* archived in the 2026-11-16 forward
four-way comparison; they are not recomputed using an older first-bucket cut.
The program deliberately does NOT claim to calculate the unloaded field.
It imports a matching, bundled HDF5 reader to avoid project layout/import conflicts.
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import RegularGridInterpolator

# Reuse the live forward-bunch readers, rather than copying an outdated diagnostics.py.
# The script is deliberately stored alongside diagnostics/restricted_forward/analyse.py.
HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
from flat_pre_k.fields import read_frame, on_axis
from flat_pre_k.measurements import file_index, edges
from flat_pre_k.particles import load
from flat_pre_k.fields import SPECIES
from scipy.constants import c, e, m_e

MC2_MEV = m_e * c * c / e / 1.0e6

REFERENCE = (
    PROJECT / "results/02_comparisons/02_restricted_injection/restricted_profiles_four_way_forward/01_wake/snapshots.csv"
)
REFERENCE_SOURCE = (
    PROJECT / "results/02_comparisons/02_restricted_injection/restricted_profiles_four_way_forward/source.json"
)
REFERENCE_BEAM = (
    PROJECT
    / "results/02_comparisons/02_restricted_injection/restricted_profiles_four_way_forward/03_electrons/data/bunch_evolution.csv"
)
DEFAULT_OUTPUT = PROJECT / "results/02_comparisons/02_restricted_injection/ionisation_vs_restricted/07_field_and_charge"
MIN_RADIAL_COVERAGE = 0.99  # Below 99% charge coverage, suppress radial field statistics.

CASE_DATA = (
    ("Unrestricted ionisation", "ionization_run", "Ionisation", "#28688c"),
    ("Original restricted", "restricted_100um_run", "Restricted", "#c45435"),
)
DEFAULT_ITERATIONS = (2000, 2200, 2400, 4000, 6000, 8000, 10750)
PLOT_ITERATIONS = (2000, 2400, 4000, 6000, 8000, 10750)
MIN_NEFF = 20

plt.rcParams.update(
    {
        "font.size": 12,
        "axes.titlesize": 13,
        "axes.labelsize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.2,
        "figure.facecolor": "white",
    }
)


def weighted_summary(x, field, q):
    """Charge-weighted longitudinal field and best-fit slope (GV/m/µm)."""
    x, field, q = (np.asarray(a, dtype=np.float64) for a in (x, field, q))
    keep = np.isfinite(x) & np.isfinite(field) & np.isfinite(q) & (q > 0)
    x, field, q = x[keep], field[keep], q[keep]
    if not len(q):
        return dict(
            charge_pC=0.0,
            n_macroparticles=0,
            effective_macroparticles=0.0,
            mean_field_GVm=np.nan,
            rms_field_GVm=np.nan,
            gradient_GVm_per_um=np.nan,
            rms_xi_um=np.nan,
        )
    Q = float(np.sum(q, dtype=np.float64))
    neff = Q**2 / float(np.sum(q**2, dtype=np.float64))
    if neff < MIN_NEFF:
        return dict(
            charge_pC=Q,
            n_macroparticles=len(q),
            effective_macroparticles=neff,
            mean_field_GVm=np.nan,
            rms_field_GVm=np.nan,
            gradient_GVm_per_um=np.nan,
            rms_xi_um=np.nan,
        )
    xm = float(np.average(x, weights=q))
    fm = float(np.average(field, weights=q))
    dx, df = x - xm, field - fm
    varx = float(np.average(dx * dx, weights=q))
    varf = float(np.average(df * df, weights=q))
    slope = float(np.average(dx * df, weights=q) / varx) if varx > 0.01**2 else np.nan
    return dict(
        charge_pC=Q,
        n_macroparticles=len(q),
        effective_macroparticles=neff,
        mean_field_GVm=fm,
        rms_field_GVm=float(np.sqrt(max(0.0, varf))),
        gradient_GVm_per_um=slope,
        rms_xi_um=float(np.sqrt(max(0.0, varx))),
    )


def check_configuration(run, config, label):
    """Prevent reuse of 16 Nov archived bunch bounds for a changed gas target."""
    params = config.get("parameters", config)
    required = dict(
        n_He=2.0e24,
        n_N=1.0e24,
        a0=4.0,
        w0=5.0e-6,
        tau=16.0e-15,
        lambda0=0.8e-6,
        nitrogen_level_start=5,
        Nz=1200,
        Nr=100,
        Nm=2,
    )
    if label == "Original restricted":
        required.update(
            nitrogen_full_end=100.0e-6, nitrogen_taper_length=10.0e-6, n_He_accelerator=5.5e24
        )
    else:
        if "nitrogen_full_end" in params:
            raise ValueError(
                "Unrestricted source has a nitrogen cutoff; archived windows are unsafe."
            )
    bad = []
    for name, expected in required.items():
        actual = params.get(name)
        if actual is None or not np.isclose(float(actual), float(expected), rtol=1.0e-9, atol=0):
            bad.append(f"{name}: expected {expected}, found {actual}")
    if bad:
        raise ValueError(
            f"{label}: run configuration differs from the archived leading-bunch source:\n  "
            + "\n  ".join(bad)
        )
    return params


def read_window_table():
    """Read the live four-way forward selection, never a stale embedded CSV."""
    if not REFERENCE.is_file():
        raise FileNotFoundError(
            f"Missing forward-bunch selection: {REFERENCE}\n"
            "Rebuild the forward comparison first, or restore its results CSV."
        )
    table = pd.read_csv(REFERENCE)
    if table.duplicated(["case", "iteration"]).any():
        raise ValueError("Duplicate case/iteration in saved leading-bunch windows.")
    required = (
        "case",
        "iteration",
        "time_ps",
        "laser_z_um",
        "bunch_rear_xi_um",
        "bunch_front_xi_um",
        "bunch_status",
    )
    if any(field not in table for field in required):
        raise ValueError("Unexpected forward-bunch snapshot CSV format.")
    return (
        table.loc[table.case.isin([x[0] for x in CASE_DATA])]
        .set_index(["case", "iteration"])
        .sort_index()
    )


def verify_forward_source(configs):
    """Prevent using current run files with an unrelated forward-window source."""
    if not REFERENCE_SOURCE.is_file():
        raise FileNotFoundError(f"Missing forward-comparison provenance: {REFERENCE_SOURCE}")
    source = json.loads(REFERENCE_SOURCE.read_text())
    for label, (path, current) in configs.items():
        archive = source.get("runs", {}).get(label)
        if not archive or archive.get("parameters") != current:
            raise ValueError(
                f"{label}: gas/laser/grid settings differ from the saved forward selection. "
                "Regenerate the four-way forward comparison before beam-loading analysis."
            )
        # Absolute paths in old snapshots can be stale after moving the workspace,
        # so validate parameters, not a machine-specific path string.


def verify_bunch_measurement(record, expected):
    """Match the same bunch charge/count against the saved forward analysis."""
    label, iteration = record["case"], int(record["iteration"])
    try:
        row = expected.loc[(label, iteration)]
    except KeyError:
        raise ValueError(f"{label} iteration {iteration}: missing forward reference beam row.")
    if not np.isfinite(row.charge_pC):
        raise ValueError(f"{label} iteration {iteration}: forward reference charge is unresolved.")
    measured = float(record["Q_nitrogen_forward_pC"])
    target = float(row.charge_pC)
    if not np.isclose(measured, target, rtol=0.001, atol=0.1):
        raise ValueError(
            f"{label} iteration {iteration}: selected charge {measured:.3f} pC "
            f"does not match the saved forward-bunch {target:.3f} pC. "
            "Check particle selection before interpreting these results."
        )
    if int(record["n_nitrogen_forward"]) != int(row.N_macroparticles):
        raise ValueError(
            f"{label} iteration {iteration}: particle count mismatches saved forward cut."
        )


def empty_record(label, iteration, row):
    return dict(
        case=label,
        iteration=int(iteration),
        time_ps=row.time_ps,
        laser_position_um=row.laser_z_um,
        distance_from_entrance_um=row.distance_from_entrance_um,
        window_status=row.bunch_status,
        window_rear_um=row.bunch_rear_xi_um,
        window_front_um=row.bunch_front_xi_um,
        Q_nitrogen_forward_pC=np.nan,
        Q_nitrogen_K20_pC=np.nan,
        Q_nitrogen_forward_r2_pC=np.nan,
        Q_all_forward_pC=np.nan,
        Q_all_K20_pC=np.nan,
        Q_radially_sampled_pC=np.nan,
        Q_radially_unresolved_pC=np.nan,
        radial_charge_coverage=np.nan,
        n_radially_unresolved=0,
        maximum_selected_radius_um=np.nan,
        maximum_evaluated_field_radius_um=np.nan,
        n_nitrogen_forward=0,
        neff_nitrogen_forward=np.nan,
        Ez_mean_axis_GVm=np.nan,
        Ez_rms_axis_GVm=np.nan,
        dEz_dxi_axis_GVm_per_um=np.nan,
        Ez_mean_mode0_at_r_GVm=np.nan,
        Ez_rms_mode0_at_r_GVm=np.nan,
        dEz_dxi_mode0_at_r_GVm_per_um=np.nan,
        bunch_rms_xi_um=np.nan,
        Ez_rms_axis_K20_GVm=np.nan,
        dEz_dxi_axis_K20_GVm_per_um=np.nan,
    )


def make_particles(raw, frame, rear, front, max_radius_um=None):
    r = np.hypot(raw["x"], raw["y"])
    xi = raw["z"] - frame.laser_um
    uz = raw["uz"]
    energy = MC2_MEV * (np.sqrt(1.0 + raw["ux"] ** 2 + raw["uy"] ** 2 + uz**2) - 1.0)
    q = raw["q"]
    keep = (
        (xi >= rear)
        & (xi <= front)
        & (uz >= 1.0)
        & (q > 0.0)
        & np.isfinite(xi)
        & np.isfinite(energy)
        & np.isfinite(q)
        & np.isfinite(r)
        & (r <= edges(frame.r)[-1])
    )
    if max_radius_um is not None:
        keep &= r <= max_radius_um
    return dict(xi=xi[keep], radius=r[keep], q=q[keep], energy=energy[keep])


def sample_mode0_at_radius(frame, xi_um, radii_um, longitudinal_smoothing_um=0.2):
    """Sample m=0 Ez at physical r (µm), with even-axis extrapolation.

    The reconstructed quasi-cylindrical field uses a signed radial slice.
    We select its non-negative half first. In that half, radial cells are
    normally centered starting near r=0.2 µm, *not* exactly r=0.
    For r<r_first we use a quadratic even-profile estimate from the first
    two radial cells, also used by the project's on_axis() routine.

    Outside the last stored radial centre we DO NOT clamp or extrapolate.
    Unsupported charge is reported separately and sufficiently poor coverage
    causes radial-based field moments to be marked unresolved.
    """
    xi_um = np.asarray(xi_um, dtype=float)
    radii_um = np.asarray(radii_um, dtype=float)
    if xi_um.shape != radii_um.shape:
        raise ValueError("Radius and longitudinal coordinate arrays must agree.")
    signed_mesh = np.asarray(frame.r, dtype=float)
    if len(signed_mesh) < 2 or not np.all(np.diff(signed_mesh) > 0):
        raise ValueError("Expected increasing reconstructed radial coordinate.")
    # openPMD-viewer thetaMode get_field(m=0, theta=0) reconstructs a
    # *signed* r slice: -rmax..+rmax, as also used by FBPIC restart loaders.
    # Work on its physical positive half, not on the complete signed mesh.
    positive = signed_mesh >= 0
    radial_mesh = signed_mesh[positive]
    if len(radial_mesh) < 2:
        raise ValueError("Insufficient radial cells on positive half-plane.")
    dx = float(np.median(np.diff(frame.xi)))
    full_field = (
        gaussian_filter1d(
            frame.ez[positive], longitudinal_smoothing_um / dx, axis=1, mode="nearest"
        )
        if longitudinal_smoothing_um > 0
        else frame.ez[positive]
    )
    out = np.full(xi_um.shape, np.nan)
    in_box = (
        np.isfinite(xi_um)
        & np.isfinite(radii_um)
        & (xi_um >= frame.xi[0])
        & (xi_um <= frame.xi[-1])
        & (radii_um >= 0)
        & (radii_um <= radial_mesh[-1])
    )
    normal = in_box & (radii_um >= radial_mesh[0])
    if np.any(normal):
        interp = RegularGridInterpolator(
            (radial_mesh, frame.xi),
            full_field,
            method="linear",
            bounds_error=False,
            fill_value=np.nan,
        )
        out[normal] = interp(np.column_stack((radii_um[normal], xi_um[normal])))
    near_axis = in_box & (radii_um < radial_mesh[0])
    if np.any(near_axis):
        # E_z^(m=0) is even in r near the axis; dE/dr must vanish at r=0.
        axis_field = on_axis(full_field, radial_mesh)
        f0 = np.interp(xi_um[near_axis], frame.xi, axis_field)
        f1 = np.interp(xi_um[near_axis], frame.xi, full_field[0])
        ratio2 = (radii_um[near_axis] / radial_mesh[0]) ** 2
        out[near_axis] = f0 + (f1 - f0) * ratio2
    return out


def current_particles(file_path, iteration, species):
    """Use the same openPMD constant-record handling as restricted_forward."""
    import h5py

    with h5py.File(file_path, "r") as handle:
        key = f"data/{iteration}/particles/{species}"
        if key not in handle:
            raise KeyError(f"{file_path}: missing {key}")
        return load(handle[key])


def inspect_snapshot(label, run_dir, iteration, row, series, cfg, file_path):
    frame = read_frame(series, int(iteration), cfg, save_maps=True)
    if not np.isclose(frame.laser_um, row.laser_z_um, atol=0.10, rtol=0):
        raise ValueError(
            f"{label} at iteration {iteration}: laser position is {frame.laser_um:.3f} µm, "
            f"but the forward-bunch window expects {row.laser_z_um:.3f} µm."
        )
    if not np.isclose(frame.time_ps, row.time_ps, atol=0.001, rtol=0):
        raise ValueError(f"{label} at {iteration}: snapshot time differs from saved selection.")
    rear, front = float(row.bunch_rear_xi_um), float(row.bunch_front_xi_um)
    if not np.isfinite(rear + front) or not rear < front < 0:
        raise ValueError(f"{label} at {iteration}: invalid bunch-window coordinates.")

    raw_n = current_particles(file_path, int(iteration), SPECIES[1])
    nitrogen = make_particles(raw_n, frame, rear, front)
    del raw_n
    raw_bg = current_particles(file_path, int(iteration), SPECIES[0])
    background = make_particles(raw_bg, frame, rear, front)
    del raw_bg

    dz = float(np.median(np.diff(frame.xi)))
    if dz <= 0 or not np.allclose(np.diff(frame.xi), dz, rtol=1e-6, atol=1e-8):
        raise ValueError("Wake longitudinal axis is not uniformly sampled.")
    smooth = gaussian_filter1d(frame.ez_axis, 0.2 / dz, mode="nearest")
    x, r, q, energy = (nitrogen[k] for k in ("xi", "radius", "q", "energy"))
    if len(x) and (np.any(x < frame.xi[0] - 1e-8) or np.any(x > frame.xi[-1] + 1e-8)):
        raise ValueError(
            "Selected nitrogen electrons extend outside the saved longitudinal field grid."
        )
    ez_on_axis = np.interp(x, frame.xi, smooth) if len(x) else np.empty(0)
    ez_at_r = sample_mode0_at_radius(frame, x, r) if len(x) else np.empty(0)
    covered = np.isfinite(ez_at_r)
    Q_total = float(q.sum())
    Q_covered = float(q[covered].sum())
    Q_missing = float(q[~covered].sum())
    coverage = Q_covered / Q_total if Q_total > 0 else np.nan

    axis_stats = weighted_summary(x, ez_on_axis, q)
    radial_stats = weighted_summary(x[covered], ez_at_r[covered], q[covered])
    if np.isfinite(coverage) and coverage < MIN_RADIAL_COVERAGE:
        print(
            f"    Warning: {label} iteration {iteration}: "
            f"{100*coverage:.2f}% radial charge coverage; "
            "radial field moments marked unresolved.",
            flush=True,
        )
        for key in ("mean_field_GVm", "rms_field_GVm", "gradient_GVm_per_um"):
            radial_stats[key] = np.nan
    high = energy >= 20.0
    high_stats = weighted_summary(x[high], ez_on_axis[high], q[high])
    other_high = background["energy"] >= 20.0
    result = dict(
        case=label,
        iteration=int(iteration),
        time_ps=frame.time_ps,
        laser_position_um=frame.laser_um,
        distance_from_entrance_um=float(row.distance_from_entrance_um),
        window_status=row.bunch_status,
        window_rear_um=rear,
        window_front_um=front,
        Q_nitrogen_forward_pC=Q_total,
        Q_nitrogen_K20_pC=float(q[high].sum()),
        Q_nitrogen_forward_r2_pC=float(q[r <= 2].sum()),
        Q_all_forward_pC=float(Q_total + background["q"].sum()),
        Q_all_K20_pC=float(q[high].sum() + background["q"][other_high].sum()),
        Q_radially_sampled_pC=Q_covered,
        Q_radially_unresolved_pC=Q_missing,
        radial_charge_coverage=coverage,
        n_radially_unresolved=int((~covered).sum()),
        maximum_selected_radius_um=float(r.max()) if len(r) else np.nan,
        maximum_evaluated_field_radius_um=float(frame.r[-1]),
        n_nitrogen_forward=axis_stats["n_macroparticles"],
        neff_nitrogen_forward=axis_stats["effective_macroparticles"],
        Ez_mean_axis_GVm=axis_stats["mean_field_GVm"],
        Ez_rms_axis_GVm=axis_stats["rms_field_GVm"],
        dEz_dxi_axis_GVm_per_um=axis_stats["gradient_GVm_per_um"],
        Ez_mean_mode0_at_r_GVm=radial_stats["mean_field_GVm"],
        Ez_rms_mode0_at_r_GVm=radial_stats["rms_field_GVm"],
        dEz_dxi_mode0_at_r_GVm_per_um=radial_stats["gradient_GVm_per_um"],
        bunch_rms_xi_um=axis_stats["rms_xi_um"],
        Ez_rms_axis_K20_GVm=high_stats["rms_field_GVm"],
        dEz_dxi_axis_K20_GVm_per_um=high_stats["gradient_GVm_per_um"],
    )
    return result, dict(
        frame=frame, smooth=smooth, nitrogen=nitrogen, background=background, rear=rear, front=front
    )


def make_bins(pair, width):
    first = np.floor(min(item["rear"] for item in pair.values()) / width) * width
    last = np.ceil(max(item["front"] for item in pair.values()) / width) * width
    return np.arange(first - width, last + 1.5 * width, width)


def profile_rows(label, iteration, item, edges):
    n, bg = item["nitrogen"], item["background"]

    def charge_profile(particles, energetic_only=False):
        valid = particles["energy"] >= 20 if energetic_only else np.ones(len(particles["q"]), bool)
        return np.histogram(particles["xi"][valid], bins=edges, weights=particles["q"][valid])[
            0
        ] / np.diff(edges)

    nforward = charge_profile(n)
    n20 = charge_profile(n, True)
    e20 = charge_profile(bg, True)
    values = []
    for j in range(len(edges) - 1):
        values.append(
            dict(
                case=label,
                iteration=iteration,
                xi_centre_um=(edges[j] + edges[j + 1]) / 2,
                bin_low_um=edges[j],
                bin_high_um=edges[j + 1],
                nitrogen_forward_pC_per_um=nforward[j],
                nitrogen_K20_pC_per_um=n20[j],
                all_species_K20_pC_per_um=n20[j] + e20[j],
            )
        )
    return values


def plot_pair(iteration, pair, pair_metrics, output, width):
    labels = [a[0] for a in CASE_DATA]
    edges = make_bins(pair, width)
    low = float(edges[0])
    high = float(edges[-1])
    fields = [
        item["smooth"][(item["frame"].xi >= low) & (item["frame"].xi <= high)]
        for item in pair.values()
    ]
    field_limit = max(1.0, *(np.max(np.abs(a)) if len(a) else 1 for a in fields)) * 1.12
    all_profiles = {}
    for label in labels:
        n = pair[label]["nitrogen"]
        main = np.histogram(n["xi"], bins=edges, weights=n["q"])[0] / width
        k20 = (
            np.histogram(n["xi"][n["energy"] >= 20], bins=edges, weights=n["q"][n["energy"] >= 20])[
                0
            ]
            / width
        )
        all_profiles[label] = (main, k20)
    peak_charge = max(1.0, *(float(np.max(y[0])) for y in all_profiles.values())) * 1.10
    fig, axes = plt.subplots(2, 2, sharex=True, figsize=(12, 7.3), layout="constrained")
    fig.suptitle(
        f"Ionisation vs restricted · iteration {iteration} · leading-bunch field and charge",
        fontsize=14,
    )
    for index, (label, _, short, color) in enumerate(CASE_DATA):
        item = pair[label]
        frame = item["frame"]
        upper, lower = axes[:, index]
        for axis in (upper, lower):
            axis.axvspan(item["rear"], item["front"], color=color, alpha=0.08, lw=0)
            axis.axvline(item["rear"], color=color, linestyle=":", lw=1.0, alpha=0.8)
            axis.axvline(item["front"], color=color, linestyle=":", lw=1.0, alpha=0.8)
        mask = (frame.xi >= low) & (frame.xi <= high)
        upper.plot(
            frame.xi[mask], item["smooth"][mask], color=color, lw=2, label="Smoothed on-axis $E_z$"
        )
        upper.axhline(0.0, lw=0.8, color="grey")
        upper.set_ylim(-field_limit, field_limit)
        upper.set_title(f"{short} · laser {frame.laser_um:.1f} µm")
        upper.set_ylabel("$E_z$ (GV/m)" if index == 0 else "")
        upper.legend(loc="lower left", frameon=False, fontsize=9)
        main, k20 = all_profiles[label]
        centers = 0.5 * (edges[:-1] + edges[1:])
        lower.step(centers, main, where="mid", color=color, lw=2, label="Nitrogen, $u_z\\geq1$")
        lower.step(
            centers,
            k20,
            where="mid",
            color=color,
            lw=1.4,
            linestyle="--",
            label="Nitrogen, $K\\geq20$ MeV",
        )
        lower.set_ylim(0, peak_charge)
        lower.set_xlabel("Position relative to laser, $\\xi$ (µm)")
        lower.set_ylabel("$dQ/d\\xi$ (pC/µm)" if index == 0 else "")
        Q = pair_metrics[label]["Q_nitrogen_forward_pC"]
        spread = pair_metrics[label]["Ez_rms_axis_GVm"]
        lower.text(
            0.03,
            0.97,
            (
                f"$Q_N$ = {Q:.1f} pC\n$\\sigma_{{E_z}}$ = {spread:.1f} GV/m"
                if np.isfinite(spread)
                else f"$Q_N$ = {Q:.1f} pC\nField statistic unresolved"
            ),
            va="top",
            ha="left",
            transform=lower.transAxes,
            fontsize=10,
        )
        lower.legend(frameon=False, loc="upper right", fontsize=9)
        upper.set_xlim(low, high)
    fig.savefig(output / f"01_Field_and_charge_{iteration:05d}.png", dpi=190)
    plt.close(fig)
    lines = []
    for label in labels:
        lines.extend(profile_rows(label, iteration, pair[label], edges))
    return lines


def plot_evolution(df, output):
    if df.empty:
        return
    # Do not connect across unresolved windows.
    fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True, layout="constrained")
    for name, _, short, color in CASE_DATA:
        d = df.loc[df.case.eq(name)].sort_values("distance_from_entrance_um")
        if not len(d):
            continue
        x = d.distance_from_entrance_um
        axes[0].plot(
            x, d.Q_nitrogen_forward_pC, "o-", color=color, lw=1.6, label=f"{short} · forward N"
        )
        axes[0].plot(
            x,
            d.Q_nitrogen_K20_pC,
            "s--",
            color=color,
            lw=1.3,
            ms=3.5,
            alpha=0.75,
            label=f"{short} · N ≥20 MeV",
        )
        axes[1].plot(x, d.Ez_rms_axis_GVm, "o-", color=color, lw=1.7, label=short)
        axes[2].plot(x, d.dEz_dxi_axis_GVm_per_um, "o-", color=color, lw=1.7, label=short)
    for axis in axes:
        axis.axvspan(100.0, 110.0, color="#e3b255", alpha=0.24, lw=0)
        axis.legend(frameon=False, ncol=2)
    axes[0].set_ylabel("Leading-bunch charge (pC)")
    axes[1].set_ylabel("Charge-weighted on-axis $E_z$ RMS (GV/m)")
    axes[2].set_ylabel("Charge-weighted $dE_z/d\\xi$ fit (GV/m/µm)")
    axes[2].set_xlabel("Laser position from plasma entrance (µm)")
    fig.suptitle("Leading-bunch charge and longitudinal field variation")
    fig.savefig(output / "02_Charge_and_field_variation.png", dpi=190)
    plt.close(fig)


def plot_sensitivity(df, output):
    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True, layout="constrained")
    for name, _, short, color in CASE_DATA:
        d = df.loc[df.case.eq(name)].sort_values("distance_from_entrance_um")
        x = d.distance_from_entrance_um
        axes[0].plot(x, d.Q_nitrogen_forward_pC, "o-", color=color, label=f"{short} · all radii")
        axes[0].plot(
            x,
            d.Q_nitrogen_forward_r2_pC,
            "o--",
            color=color,
            ms=4,
            alpha=0.8,
            label=f"{short} · $r\\leq2$ µm",
        )
        axes[1].plot(x, d.Ez_rms_axis_GVm, "o-", color=color, label=f"{short} · $u_z\\geq1$")
        axes[1].plot(
            x, d.Ez_rms_axis_K20_GVm, "s--", color=color, label=f"{short} · $K\\geq20$ MeV"
        )
        axes[2].plot(x, d.radial_charge_coverage * 100.0, "o-", color=color, label=short)
    for axis in axes:
        axis.axvspan(100, 110, color="#e3b255", alpha=0.24, lw=0)
        axis.legend(frameon=False, ncol=2)
    axes[0].set_ylabel("Nitrogen bunch charge (pC)")
    axes[1].set_ylabel("Weighted on-axis $E_z$ RMS (GV/m)")
    axes[2].axhline(MIN_RADIAL_COVERAGE * 100.0, color="gray", ls=":", lw=1.0)
    axes[2].set_ylim(0, 103)
    axes[2].set_ylabel("m=0 radial field coverage (% charge)")
    axes[2].set_xlabel("Laser position from plasma entrance (µm)")
    fig.suptitle("Selection sensitivity and field-sampling coverage")
    fig.savefig(output / "03_Selection_sensitivity.png", dpi=190)
    plt.close(fig)


def self_test():
    x = np.linspace(-2, 2, 50)
    q = np.full(50, 0.5)
    ez = -300.0 + 7.5 * x
    m = weighted_summary(x, ez, q)
    assert np.isclose(m["charge_pC"], 25.0)
    assert np.isclose(m["gradient_GVm_per_um"], 7.5)
    assert m["rms_field_GVm"] > 0
    assert np.isnan(weighted_summary(x[:2], ez[:2], q[:2])["rms_field_GVm"])
    from types import SimpleNamespace

    rs = np.arange(0.2, 4.0, 0.4)
    zs = np.linspace(-4, -1, 61)
    a, b = 12.0, 0.5
    synthetic = SimpleNamespace(
        r=rs, xi=zs, ez=np.array([[a + b * r * r + 3.0 * z for z in zs] for r in rs])
    )
    probe_r = np.array([0.0, 0.05, 0.19, 0.2, 0.7, 2.5, rs[-1], rs[-1] + 0.01])
    probe_z = np.full(probe_r.shape, -2.5)
    values = sample_mode0_at_radius(synthetic, probe_z, probe_r, 0.0)
    assert np.all(np.isfinite(values[:-1])) and np.isnan(values[-1])
    assert np.allclose(values[:4], a + b * probe_r[:4] ** 2 + 3 * probe_z[:4], atol=1e-11)
    # Real FBPIC/openPMD-viewer returns a signed -r...+r reconstruction.
    signed_r = np.r_[-rs[::-1], rs]
    signed = SimpleNamespace(
        r=signed_r, xi=zs, ez=np.array([[a + b * r * r + 3.0 * z for z in zs] for r in signed_r])
    )
    signed_values = sample_mode0_at_radius(signed, probe_z, probe_r, 0.0)
    assert np.allclose(signed_values[:-1], values[:-1], atol=1e-11)
    assert np.isnan(signed_values[-1])
    print("Beam-loading diagnostic mathematical and signed-r interpolation self-test passed.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=PROJECT / "runs")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--iterations",
        default=",".join(map(str, DEFAULT_ITERATIONS)),
        help="Comma-separated saved iterations (default: seven stages).",
    )
    parser.add_argument(
        "--all-snapshots",
        action="store_true",
        help="Use every resolved iteration in the archived leading-bunch selection.",
    )
    parser.add_argument("--bin-width-um", type=float, default=0.2)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)
    if args.self_test:
        self_test()
        return
    if not np.isfinite(args.bin_width_um) or args.bin_width_um <= 0:
        parser.error("--bin-width-um must be positive and finite.")
    args.run_root = args.run_root.expanduser().resolve()
    args.output = args.output.expanduser().resolve()
    table = read_window_table()
    if not REFERENCE_BEAM.is_file():
        raise FileNotFoundError(f"Missing saved forward-bunch charge history: {REFERENCE_BEAM}")
    beam_reference = pd.read_csv(REFERENCE_BEAM)
    beam_reference = beam_reference.loc[beam_reference.case.isin([c[0] for c in CASE_DATA])]
    beam_reference = beam_reference.set_index(["case", "iteration"]).sort_index()
    iterations = (
        sorted(set(table.index.get_level_values("iteration"))) if args.all_snapshots else []
    )
    if not args.all_snapshots:
        try:
            iterations = sorted(set(int(x.strip()) for x in args.iterations.split(",")))
        except ValueError:
            parser.error("--iterations expects comma-separated integers.")
    if not iterations:
        parser.error("No iterations requested.")
    invalid = set(iterations) - set(table.index.get_level_values("iteration"))
    if invalid:
        parser.error(f"Iterations not present in the reference table: {sorted(invalid)}")

    from openpmd_viewer import OpenPMDTimeSeries

    sources = {}
    for label, name, short, color in CASE_DATA:
        run_dir = args.run_root / name
        if not run_dir.is_dir():
            raise FileNotFoundError(f"{label}: run not found at {run_dir}")
        configfile = run_dir / "run_config.json"
        if not configfile.is_file():
            raise FileNotFoundError(f"{label}: missing {configfile}")
        config = check_configuration(run_dir, json.loads(configfile.read_text()), label)
        sources[label] = (run_dir, config)
    verify_forward_source(sources)
    for label, (run_dir, config) in list(sources.items()):
        indexed_files = file_index(run_dir / "diags/hdf5")
        if not indexed_files:
            raise FileNotFoundError(f'{label}: no .h5 diagnostics under {run_dir / "diags/hdf5"}')
        print(
            f"{label}: verified current forward-comparison provenance, reading {run_dir}",
            flush=True,
        )
        series = OpenPMDTimeSeries(
            str(run_dir / "diags/hdf5"), check_all_files=False, backend="h5py"
        )
        sources[label] = (run_dir, config, series, indexed_files)

    measurements, charge_profiles, retained = [], [], {}
    for iteration in iterations:
        pair, pair_metrics = {}, {}
        for label, *_ in CASE_DATA:
            row = table.loc[(label, iteration)]
            record = empty_record(label, iteration, row)
            if row.bunch_status != "resolved":
                measurements.append(record)
                continue
            run_dir, config, series, indexed_files = sources[label]
            if iteration not in indexed_files:
                raise FileNotFoundError(f"{label}: missing selected HDF5 iteration {iteration}.")
            print(f"  {label}: iteration {iteration}", flush=True)
            result, payload = inspect_snapshot(
                label, run_dir, iteration, row, series, config, indexed_files[iteration][0]
            )
            verify_bunch_measurement(result, beam_reference)
            measurements.append(result)
            pair[label] = payload
            pair_metrics[label] = result
        if all(label in pair for label, *_ in CASE_DATA) and iteration in PLOT_ITERATIONS:
            retained[iteration] = (pair, pair_metrics)
    args.output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(measurements).to_csv(args.output / "measurements.csv", index=False)
    for iteration, (pair, pair_metrics) in retained.items():
        charge_profiles.extend(
            plot_pair(iteration, pair, pair_metrics, args.output, args.bin_width_um)
        )
    pd.DataFrame(charge_profiles).to_csv(
        args.output / "longitudinal_charge_profiles.csv", index=False
    )
    field_profiles = []
    for iteration, (pair, _) in retained.items():
        edges = make_bins(pair, args.bin_width_um)
        low, high = float(edges[0]), float(edges[-1])
        for label, item in pair.items():
            frame = item["frame"]
            mask = (frame.xi >= low) & (frame.xi <= high)
            field_profiles.extend(
                dict(
                    case=label,
                    iteration=iteration,
                    xi_um=float(xi),
                    Ez_axis_raw_GVm=float(raw),
                    Ez_axis_smoothed_GVm=float(smooth),
                    window_rear_um=item["rear"],
                    window_front_um=item["front"],
                )
                for xi, raw, smooth in zip(
                    frame.xi[mask], frame.ez_axis[mask], item["smooth"][mask]
                )
            )
    pd.DataFrame(field_profiles).to_csv(args.output / "on_axis_field_profiles.csv", index=False)
    plot_evolution(pd.DataFrame(measurements), args.output)
    plot_sensitivity(pd.DataFrame(measurements), args.output)
    (args.output / "source_metadata.json").write_text(
        json.dumps(
            {
                "window_source": str(REFERENCE),
                "selection_charge_reference": str(REFERENCE_BEAM),
                "cases": {label: str(source[0]) for label, source in sources.items()},
                "iterations": iterations,
                "field_mode": "m=0, on-axis and at valid particle radii",
                "field_smoothing_sigma_um": 0.2,
                "charge_bin_width_um": args.bin_width_um,
                "radial_coverage_threshold": MIN_RADIAL_COVERAGE,
                "near_axis_interpolation": "even-in-radius r^2 extrapolation to r=0 from the first two radial cells",
                "outer_radius": "no extrapolation outside last saved radial cell centre; report missing charge",
                "particle_selection": "leading-bunch windows; nitrogen electrons, u_z>=1, all radii",
                "reference_energy_cut_MeV": 20.0,
                "minimum_neff_for_field_statistics": MIN_NEFF,
                "purpose": "Evidence consistent with beam loading; NOT causal measurement of unloaded wakefield",
            },
            indent=2,
        )
        + "\n"
    )
    print(f"Beam-loading plots and CSV tables: {args.output}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, KeyError, ValueError, ImportError) as exc:
        sys.exit(f"Beam-loading diagnostic stopped: {exc}")
