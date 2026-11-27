#!/usr/bin/env python3
"""Read-only 2x2 Ez and charge panels for the saved double-nitrogen-injection run.

Matches the 16-Nov original restricted-vs-ionisation beam-loading diagnostic:
  - resolved leading-bunch spatial window from the nitrogen population
  - smoothed m=0 on-axis Ez, Gaussian sigma=0.2 um
  - charge profiles dQ/dxi, bin width 0.2 um
  - q-weighted std(Ez,axis) sampled at the selected particle xi coordinates
No plasma simulation is launched. Original HDF5 files are NEVER modified.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

if not __package__ or not __package__.startswith("diagnostics."):
    project_path = str(Path(__file__).resolve().parents[2])
    if project_path not in sys.path:
        sys.path.insert(0, project_path)

from diagnostics.result_layout import staged_results
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

from full_analysis.core import fields, measurements, particles
from full_analysis.reader import DOUBLE_PROFILE, RESTRICTED_PROFILE

DOUBLE = "Double injection"
RESTRICTED = "Original restricted"
PALETTE = {
    DOUBLE: "#28688c",
    RESTRICTED: "#c45435",
    "N1": "#28688c",
    "N2": "#c45435",
}
DEFAULT_ITERATIONS = (2000, 4000, 6000, 8000, 10750)
EXPECTED_CHARGES_10750 = {
    (DOUBLE, "N1"): 53.403857,
    (DOUBLE, "N2"): 30.893697,
    (RESTRICTED, "N1"): 53.724635,
}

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
        "grid.alpha": 0.20,
        "figure.facecolor": "white",
    }
)


def sigma_weighted(field, q):
    field = np.asarray(field, float)
    q = np.asarray(q, float)
    valid = np.isfinite(field) & np.isfinite(q) & (q > 0)
    field, q = field[valid], q[valid]
    if not len(q):
        return float("nan"), float("nan"), 0.0
    Q = float(q.sum())
    neff = Q * Q / float(np.sum(q * q))
    if neff < 20:
        return float("nan"), float("nan"), neff
    mu = float(np.average(field, weights=q))
    sig = float(np.sqrt(np.average((field - mu) ** 2, weights=q)))
    return mu, sig, neff


def config_of(folder, expected_profile):
    path = folder / "run_config.json"
    if not path.is_file():
        raise ValueError(f"Missing run configuration: {path}")
    manifest = json.loads(path.read_text())
    config = manifest.get("parameters", manifest)
    if config.get("profile_name") != expected_profile:
        raise ValueError(
            f'{folder}: profile name {config.get("profile_name")!r}; '
            f"expected {expected_profile!r}"
        )
    if manifest.get("completed_iteration") != config.get("N_step"):
        raise ValueError(
            f"{folder}: original run is not recorded as complete. "
            "Never read HDF5 diagnostics of an active simulation."
        )
    return config


def index_of(run_folder):
    return measurements.file_index(run_folder / "diags" / "hdf5")


def subset(data, frame):
    mask = particles.bunch_selection(data, frame)
    return {key: np.asarray(value)[mask] for key, value in data.items() if value is not None}


def inspect_snapshot(case, path, config, index, series, it):
    frame = fields.read_frame(series, it, config, save_maps=False)
    diagnostic = index[it][0]
    with h5py.File(diagnostic, "r") as source:
        groups = source.get(f"data/{it}/particles")
        if groups is None:
            raise ValueError(f"No particles at {it} in {diagnostic}")
        n1 = particles.load(groups["nitrogen_electrons"], with_ids=False)
        if case == DOUBLE:
            n2 = particles.load(groups["second_nitrogen_electrons"], with_ids=False)
        else:
            n2 = None
    if n2 is None:
        all_n = n1
    else:
        all_n = {key: np.concatenate((n1[key], n2[key])) for key in n1}
    frame.bunch = particles.detect_bunch(all_n, frame)
    if not frame.bunch.resolved:
        raise ValueError(
            f"{case} iteration {it}: leading-bunch boundary unresolved: {frame.bunch.status}"
        )
    cut = {name: subset(data, frame) for name, data in [("N1", n1), ("N2", n2)] if data is not None}
    if case == DOUBLE:
        cut["N_total"] = {
            key: np.concatenate([cut["N1"][key], cut["N2"][key]]) for key in cut["N1"]
        }
    else:
        cut["N_total"] = cut["N1"]
    dz = float(np.median(np.diff(frame.xi)))
    if dz <= 0:
        raise ValueError("Invalid longitudinal field grid")
    smoothed = gaussian_filter1d(frame.ez_axis, 0.2 / dz, mode="nearest")
    selected = {}
    for name, p in cut.items():
        xi = p["z"] - frame.laser_um
        if np.any(xi < frame.xi[0] - 1e-8) or np.any(xi > frame.xi[-1] + 1e-8):
            raise ValueError(f"{case} {it}: selected particles outside saved field grid")
        values = np.interp(xi, frame.xi, smoothed) if len(xi) else np.empty(0)
        mean_ez, spread_ez, neff = sigma_weighted(values, p["q"])
        selected[name] = dict(
            xi=xi,
            q=p["q"],
            K=p["K"],
            Ez_axis_GVm=values,
            Q_pC=float(p["q"].sum()),
            Q_K20_pC=float(p["q"][p["K"] >= 20].sum()),
            mean_Ez_axis_GVm=mean_ez,
            sigma_Ez_axis_GVm=spread_ez,
            N_macroparticles=len(xi),
            effective_macroparticles=neff,
        )
    if case == DOUBLE:
        if not np.isclose(
            selected["N_total"]["Q_pC"], selected["N1"]["Q_pC"] + selected["N2"]["Q_pC"], atol=1e-8
        ):
            raise AssertionError("N1 and N2 selected charges do not sum to total nitrogen charge")
    return dict(
        case=case,
        it=it,
        frame=frame,
        field=smoothed,
        selected=selected,
        rear=float(frame.bunch.low),
        front=float(frame.bunch.high),
    )


def hist(selected, bins, floor=None):
    mask = np.ones(len(selected["q"]), bool) if floor is None else selected["K"] >= floor
    return np.histogram(selected["xi"][mask], bins=bins, weights=selected["q"][mask])[0] / np.diff(
        bins
    )


def bins_for(items, width):
    low = min(item["rear"] for item in items)
    high = max(item["front"] for item in items)
    if not low < high:
        raise ValueError("Empty common plot interval")
    start = np.floor(low / width) * width
    stop = np.ceil(high / width) * width
    return np.arange(start - width, stop + 1.51 * width, width)


def plot_two_columns(it, columns, out_png, out_csv, width, kind):
    edges = bins_for([c["run"] for c in columns], width)
    lo, hi = float(edges[0]), float(edges[-1])
    max_ez = (
        max(
            1.0,
            *(
                float(
                    np.max(
                        np.abs(
                            c["run"]["field"][
                                (c["run"]["frame"].xi >= lo) & (c["run"]["frame"].xi <= hi)
                            ]
                        )
                    )
                )
                for c in columns
            ),
        )
        * 1.12
    )
    curves = [hist(c["run"]["selected"][c["origin"]], edges) for c in columns]
    ymax = max(1.0, *(float(a.max()) for a in curves)) * 1.12
    # Use common y-ranges and bin boundaries on both panels for meaningful comparison.
    fig, axes = plt.subplots(2, 2, sharex=True, figsize=(12, 7.3), layout="constrained")
    fig.suptitle(f"{kind} · iteration {it} · leading-bunch field and charge", fontsize=14)
    data_rows = []
    metrics = []
    for j, spec in enumerate(columns):
        item = spec["run"]
        frame = item["frame"]
        sel = item["selected"][spec["origin"]]
        color = spec["color"]
        upper, lower = axes[:, j]
        for ax in (upper, lower):
            ax.axvspan(item["rear"], item["front"], color=color, alpha=0.08, lw=0)
            ax.axvline(item["rear"], color=color, linestyle=":", lw=1, alpha=0.8)
            ax.axvline(item["front"], color=color, linestyle=":", lw=1, alpha=0.8)
        keep = (frame.xi >= lo) & (frame.xi <= hi)
        upper.plot(
            frame.xi[keep], item["field"][keep], lw=2, color=color, label=r"Smoothed on-axis $E_z$"
        )
        upper.axhline(0, lw=0.8, color="grey")
        upper.set(
            xlim=(lo, hi),
            ylim=(-max_ez, max_ez),
            title=f"{spec['short']} · laser {frame.laser_um:.1f} µm",
        )
        upper.set_ylabel(r"$E_z$ (GV/m)" if j == 0 else "")
        upper.legend(frameon=False, loc="lower left", fontsize=9)
        xs = (edges[:-1] + edges[1:]) / 2
        profile = hist(sel, edges)
        high = hist(sel, edges, 20.0)
        lower.step(xs, profile, where="mid", lw=2, color=color, label=r"Nitrogen, $u_z\geq1$")
        lower.step(
            xs, high, where="mid", lw=1.4, ls="--", color=color, label=r"Nitrogen, $K\geq20$ MeV"
        )
        # Optional species decomposition in a second subplot only, avoiding six
        # overlapping lines in the primary double-versus-restricted comparison.
        lower.set_ylim(0, ymax)
        lower.set_xlabel(r"Position relative to laser, $\xi$ (µm)")
        lower.set_ylabel(r"$dQ/d\xi$ (pC/µm)" if j == 0 else "")
        sig = sel["sigma_Ez_axis_GVm"]
        msg = (
            f'$Q_N$ = {sel["Q_pC"]:.1f} pC\n$\\sigma_{{E_z}}$ = {sig:.1f} GV/m'
            if np.isfinite(sig)
            else f'$Q_N$ = {sel["Q_pC"]:.1f} pC\nField statistic unresolved'
        )
        lower.text(0.03, 0.97, msg, va="top", ha="left", transform=lower.transAxes, fontsize=10)
        lower.legend(frameon=False, loc="upper right", fontsize=9)
        metrics.append(
            dict(
                case=item["case"],
                origin=spec["origin"],
                iteration=it,
                laser_z_um=frame.laser_um,
                rear_um=item["rear"],
                front_um=item["front"],
                Q_N_pC=sel["Q_pC"],
                Q_K20_pC=sel["Q_K20_pC"],
                Ez_mean_axis_GVm=sel["mean_Ez_axis_GVm"],
                Ez_rms_axis_GVm=sel["sigma_Ez_axis_GVm"],
                n_macroparticles=sel["N_macroparticles"],
                effective_macroparticles=sel["effective_macroparticles"],
            )
        )
        for k in range(len(xs)):
            data_rows.append(
                dict(
                    case=item["case"],
                    origin=spec["origin"],
                    iteration=it,
                    xi_centre_um=xs[k],
                    bin_low_um=edges[k],
                    bin_high_um=edges[k + 1],
                    forward_pC_per_um=profile[k],
                    K20_pC_per_um=high[k],
                )
            )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=190)
    plt.close(fig)
    pd.DataFrame(data_rows).to_csv(out_csv, index=False)
    return metrics


def validate_10750(measurements):
    for case, item in measurements.items():
        for origin, val in item["selected"].items():
            expected = EXPECTED_CHARGES_10750.get((case, origin))
            if expected is None:
                continue
            if not np.isclose(val["Q_pC"], expected, atol=0.25, rtol=0):
                raise ValueError(
                    f'Iteration 10750: {case} {origin} Q={val["Q_pC"]:.3f} pC '
                    f"does not match the previously saved leading-window result "
                    f"({expected:.3f} pC ±0.25). Check the selected window and run inputs."
                )


def self_test():
    mean, spread, neff = sigma_weighted([1] * 16 + [3] * 16, [2] * 32)
    assert np.isclose(mean, 2) and np.isclose(spread, 1) and neff == 32
    # n_eff<20 deliberately suppresses sigma; charge always remains available.
    assert np.isnan(sigma_weighted([1, 3], [1, 1])[1])
    c = np.full(32, 3.0)
    q = np.ones(32)
    assert np.isclose(sigma_weighted(c, q)[1], 0)
    mock = dict(rear=-13.0, front=-4.0)
    assert len(bins_for([mock], 0.2)) > 30
    # Dry-run an actual layout using synthetic arrays, with no HDF5 dependency.
    import tempfile

    x = np.linspace(-15, -3, 240)
    frame = SimpleNamespace(xi=x, laser_um=530.6)
    p = dict(
        xi=np.linspace(-12, -5, 70),
        q=np.ones(70),
        K=np.linspace(0, 120, 70),
        Q_pC=70.0,
        Q_K20_pC=58.3,
        sigma_Ez_axis_GVm=19.2,
        mean_Ez_axis_GVm=-120.0,
        N_macroparticles=70,
        effective_macroparticles=70.0,
    )
    item = dict(
        case="Synthetic",
        frame=frame,
        field=-200 * np.exp(-(((x + 10) / 2) ** 2)),
        rear=-13.0,
        front=-4.0,
        selected={"N_total": p},
    )
    cols = [
        dict(run=item, origin="N_total", short="Left", color="#28688c"),
        dict(run=item, origin="N_total", short="Right", color="#c45435"),
    ]
    with tempfile.TemporaryDirectory() as tmp:
        png = Path(tmp) / "figure.png"
        csv = Path(tmp) / "profile.csv"
        plot_two_columns(10750, cols, png, csv, 0.2, "Synthetic validation")
        assert png.stat().st_size > 10000 and not pd.read_csv(csv).empty
    print("Self-test passed: weighted statistics and paired figure render.", flush=True)


def run_analysis(args):
    from openpmd_viewer import OpenPMDTimeSeries

    paths = {
        DOUBLE: args.double_run.expanduser().resolve(),
        RESTRICTED: args.restricted_run.expanduser().resolve(),
    }
    outroot = args.output_root.expanduser().resolve()
    for case, path in paths.items():
        if not path.is_dir():
            raise ValueError(f"Missing {case} directory: {path}")
        if outroot == path or path in outroot.parents or outroot in path.parents:
            raise ValueError(f"Output cannot overlap simulation directory: {outroot}")
    configs = {
        case: config_of(path, DOUBLE_PROFILE if case == DOUBLE else RESTRICTED_PROFILE)
        for case, path in paths.items()
    }
    for param in ("Nz", "Nr", "Nm", "dt", "a0", "w0", "tau", "lambda0", "p_zmin"):
        a, b = [configs[k].get(param) for k in (DOUBLE, RESTRICTED)]
        if a is None or b is None or not np.isclose(float(a), float(b), rtol=1e-10, atol=1e-20):
            raise ValueError(f"Incompatible double/restricted parameter {param}: {a} vs {b}")
    index = {case: index_of(path) for case, path in paths.items()}
    for case in paths:
        missing = [i for i in args.iterations if i not in index[case]]
        if missing:
            raise ValueError(f"{case} missing field + particle snapshots at {missing}")
    print("Double injection:", paths[DOUBLE])
    print("Original restricted:", paths[RESTRICTED])
    print("Saved iterations:", list(args.iterations))
    print("Output root:", outroot)
    if args.dry_run:
        print("Inputs verified.")
        return
    series = {
        case: OpenPMDTimeSeries(
            str(paths[case] / "diags/hdf5"), check_all_files=False, backend="h5py"
        )
        for case in paths
    }
    with staged_results(outroot) as stage:
        data = stage / "data"
        data.mkdir()
        moment_rows = []
        for it in args.iterations:
            pair = {
                case: inspect_snapshot(
                    case, paths[case], configs[case], index[case], series[case], it
                )
                for case in paths
            }
            if it == 10750:
                validate_10750(pair)
            main = [
                dict(
                    run=pair[RESTRICTED],
                    origin="N_total",
                    short="Restricted",
                    color=PALETTE[RESTRICTED],
                ),
                dict(
                    run=pair[DOUBLE],
                    origin="N_total",
                    short="Double injection",
                    color=PALETTE[DOUBLE],
                ),
            ]
            origins = [
                dict(run=pair[DOUBLE], origin=sp, short=f"Double · {sp}", color=PALETTE[sp])
                for sp in ("N1", "N2")
            ]
            for kind, specs, prefix in [
                ("Restricted vs double", main, "01_Restricted_vs_double"),
                ("Double injection N1 vs N2", origins, "02_Double_N1_vs_N2"),
            ]:
                moment_rows.extend(
                    plot_two_columns(
                        it,
                        specs,
                        stage / f"{prefix}_{it:05d}.png",
                        data / f"{prefix}_{it:05d}_profiles.csv",
                        args.bin_width_um,
                        kind,
                    )
                )
            print(f"Created both field/charge figures for iteration {it}", flush=True)
        pd.DataFrame(moment_rows).to_csv(data / "field_charge_moments.csv", index=False)
        (stage / "source.json").write_text(
            json.dumps(
                {
                    "created_utc": datetime.now(timezone.utc).isoformat(),
                    "source_runs": {case: str(path) for case, path in paths.items()},
                    "iterations": list(args.iterations),
                    "bin_width_um": args.bin_width_um,
                    "field_smoothing_sigma_um": 0.2,
                    "selection": "resolved nitrogen-derived leading bunch, u_z>=1 and within saved field radial coverage",
                    "field_statistic": "charge-weighted population std of smoothed m=0 on-axis Ez at particle xi positions",
                    "caveat": "m=0 on-axis field does not include radial variation or prove beam loading",
                },
                indent=2,
            )
        )
    print("Saved:", outroot)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--double-run", type=Path, default=PROJECT / "runs/second_injection_175_205um_run"
    )
    parser.add_argument(
        "--restricted-run", type=Path, default=PROJECT / "runs/restricted_100um_run"
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=PROJECT / "results/02_comparisons/03_double_injection/second_injection_vs_controls/07_field_and_charge",
    )
    parser.add_argument("--iterations", type=int, nargs="+", default=list(DEFAULT_ITERATIONS))
    parser.add_argument("--bin-width-um", type=float, default=0.2)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if args.bin_width_um <= 0 or args.bin_width_um > 2:
        parser.error("--bin-width-um must be in (0,2]")
    if len(args.iterations) != len(set(args.iterations)) or any(i < 0 for i in args.iterations):
        parser.error("Iterations must be unique nonnegative integers")
    run_analysis(args)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, FileNotFoundError, OSError, RuntimeError) as err:
        sys.exit(f"Figure generation stopped safely: {err}")
