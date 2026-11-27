#!/usr/bin/env python3
"""Read-only bunch cut sensitivity for the ionisation baseline and original 100–110 µm taper."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

if not __package__ or not __package__.startswith("diagnostics."):
    project_path = str(Path(__file__).resolve().parents[2])
    if project_path not in sys.path:
        sys.path.insert(0, project_path)

from diagnostics.result_layout import staged_results

import numpy as np
import pandas as pd

from physics import find_snapshots, read_nitrogen, metrics
from windows import case_steps, locate
from figures import render


def project_root():
    return Path(__file__).resolve().parents[2]


def get_cfg(path):
    with (path / "run_config.json").open() as handle:
        cfg = json.load(handle)
    return cfg.get("parameters", cfg)


def case_path(project, chosen, aliases):
    if chosen is not None:
        path = Path(chosen).expanduser()
        return (project / path).resolve() if not path.is_absolute() else path.resolve()
    for name in aliases:
        p = project / "runs" / name
        if (p / "run_config.json").is_file():
            return p.resolve()
    return (project / "runs" / aliases[0]).resolve()


def preflight(args):
    project = Path(args.project).expanduser().resolve()
    baseline = case_path(project, args.baseline_run, ["ionization_run", "ionisation_run"])
    restricted = case_path(project, args.restricted_run, ["restricted_100um_run"])
    run_paths = {"baseline": baseline, "restricted": restricted}
    data = {}
    for case, path in run_paths.items():
        if not (path / "run_config.json").is_file():
            raise FileNotFoundError(f"{case}: run_config.json missing in {path}; use --{case}-run")
        cfg = get_cfg(path)
        snaps = find_snapshots(path / "diags" / "hdf5", species=args.species)
        if not snaps:
            raise FileNotFoundError(f"{case}: no saved nitrogen particles under {path}/diags/hdf5")
        data[case] = {"path": path, "cfg": cfg, "index": snaps}
    win_path, windows = locate(project, args.windows_csv)
    for case in data:
        rows = case_steps(windows, case, data[case]["index"])
        data[case]["rows"] = rows
        data[case]["resolved"] = rows[
            rows.bunch_status.eq("resolved")
            & np.isfinite(rows.bunch_rear_xi_um)
            & np.isfinite(rows.bunch_front_xi_um)
            & (rows.bunch_front_xi_um > rows.bunch_rear_xi_um)
        ]
        if data[case]["resolved"].empty:
            raise ValueError(
                f"{case}: no resolved windows coincide with saved nitrogen particle snapshots; "
                f"CSV={win_path}"
            )
    print("Project:", project, flush=True)
    print("Saved window source:", win_path, flush=True)
    for case in ("baseline", "restricted"):
        item = data[case]
        steps = sorted(item["index"])
        selected = item["resolved"]
        print(
            f"{case}: {item['path']} | nitrogen snapshots={len(steps)} "
            f"({steps[0]}..{steps[-1]}) | matched resolved windows={len(selected)}",
            flush=True,
        )
    return project, win_path, data


def selected_parent(d, row, rmax_um):
    xi = d["z"] - float(row.laser_z_um)
    radial = np.hypot(d["x"], d["y"])
    parent = (
        (d["q"] > 0)
        & (d["uz"] >= 1)
        & (xi >= float(row.bunch_rear_xi_um))
        & (xi <= float(row.bunch_front_xi_um))
    )
    if rmax_um is not None:
        parent &= radial <= rmax_um
    return parent


def measure(case, item, species):
    config = item["cfg"]
    rmax = config.get("rmax", config.get("r_max"))
    rmax_um = float(rmax) * 1e6 if rmax is not None else None
    entrance_um = float(config.get("p_zmin", 0)) * 1e6
    rows = []
    for window in item["resolved"].itertuples(index=False):
        iteration = int(window.iteration)
        particles = read_nitrogen(item["index"][iteration], iteration, species)
        parent = selected_parent(particles, window, rmax_um)
        distance = getattr(window, "distance_from_entrance_um", np.nan)
        if not np.isfinite(distance):
            distance = window.laser_z_um - entrance_um

        cuts = {
            f"K_ge_{energy}_MeV": parent & (particles["K"] >= energy) for energy in (20, 50, 100)
        }
        radius = np.hypot(particles["x"], particles["y"])
        cuts["K_ge_20_MeV_r_le_2_um"] = cuts["K_ge_20_MeV"] & (radius <= 2)
        for selection, mask in cuts.items():
            values = metrics(particles, mask)
            status = (
                "resolved" if values["effective_macroparticles"] >= 20 else "low_effective_count"
            )
            rows.append(
                dict(
                    case=case,
                    iteration=iteration,
                    distance_um=distance,
                    selection=selection,
                    status=status,
                    **values,
                )
            )
    return rows


def execute(args):
    project, windows, cases = preflight(args)
    if args.dry_run:
        return None

    default = project / "results/02_comparisons/02_restricted_injection/ionisation_vs_restricted/10_cut_sensitivity"
    parent = (args.output_parent or default).expanduser().resolve()
    for item in cases.values():
        run = item["path"]
        if parent == run or run in parent.parents or parent in run.parents:
            raise ValueError(f"Analysis output overlaps {run}")
    rows = [row for case, item in cases.items() for row in measure(case, item, args.species)]
    table = pd.DataFrame(rows)
    with staged_results(parent) as stage:
        (stage / "data").mkdir(parents=True)
        table.to_csv(stage / "data/cut_sensitivity.csv", index=False)
        source = {
            "window_source": str(windows),
            "run_paths": {case: str(item["path"]) for case, item in cases.items()},
            "species": args.species,
            "minimum_uz": 1,
            "energy_cuts_MeV": [20, 50, 100],
            "near_axis": {"minimum_K_MeV": 20, "maximum_radius_um": 2},
        }
        (stage / "data/source.json").write_text(json.dumps(source, indent=2) + "\n")
        render(table, stage)
    print(parent)
    return parent


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=project_root())
    parser.add_argument("--baseline-run", type=Path)
    parser.add_argument("--restricted-run", type=Path)
    parser.add_argument("--windows-csv", type=Path)
    parser.add_argument("--species", default="nitrogen_electrons")
    parser.add_argument("--output-parent", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    try:
        if args.self_test:
            from selftest import run_test

            run_test(execute, parse_args)
        else:
            execute(args)
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        sys.exit(str(error))
