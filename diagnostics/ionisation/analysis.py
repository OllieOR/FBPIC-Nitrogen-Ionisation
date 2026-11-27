"""Regenerate the uniform ionisation, R8 comparison and restricted comparison figures."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

import plotting
import separatrix
from diagnostics import (
    SPECIES,
    Snapshot,
    foremost,
    phase_histogram,
    read_frame,
    read_particles,
    time_series,
)

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(__file__).resolve().parent / "reference_data"
ACTIVE_RESULTS = {
    "ionisation": "01_individual/01_baselines/ionisation_baseline",
    "r8": "02_comparisons/01_injection_methods/ionisation_vs_r8",
    "restricted": "02_comparisons/02_restricted_injection/ionisation_vs_restricted",
}
CASES = {
    "ionisation": "ionisation",
    "r8": "ionisation_vs_r8",
    "restricted": "ionisation_vs_restricted",
}
RUNS = {
    "ionisation": ("Ionisation", "ionization_run", SPECIES[1]),
    "r8": ("R8", "R8", SPECIES[0]),
    "restricted": ("Restricted", "restricted_100um_run", SPECIES[1]),
}


def run_config(path):
    config = json.loads(path.read_text())
    return config.get("parameters", config)


@dataclass
class Run:
    key: str
    path: Path
    parameters: dict
    positions: pd.DataFrame
    series: object = None

    @property
    def label(self):
        return RUNS[self.key][0]

    @property
    def species(self):
        return RUNS[self.key][2]

    def distance(self, frame):
        entrance = self.parameters.get("ramp_start", self.parameters.get("p_zmin", 0.0))
        return frame.laser_um - entrance * 1e6

    def read_snapshot(self, iteration, phase_edges, mark_particles):
        if self.series is None:
            self.series = time_series(self.path)
            if run_config(self.path / "run_config.json") != self.parameters:
                raise ValueError(
                    f"{self.label}: diagnostic run differs from the archived configuration."
                )
        frame = read_frame(self.series, iteration, self.parameters)
        expected_time = self.positions.loc[iteration, "time_ps"]
        if not np.isclose(frame.time_ps, expected_time, rtol=1e-8, atol=1e-9):
            raise ValueError(
                f"{self.label}: diagnostic time differs from the saved table at {iteration}."
            )
        snapshot = Snapshot(frame, [])
        if phase_edges is not None or (mark_particles and frame.bucket is not None):
            data, ids = read_particles(self.path, iteration, self.species)
            if mark_particles:
                snapshot.markers = foremost(data, ids, frame)
            if phase_edges is not None:
                snapshot.histogram = phase_histogram(data, frame, *phase_edges)
        return snapshot


def stage_plan(case, runs):
    if case == "ionisation":
        iterations = (1000, 2000, 3000, 4000, 6000, 8000, 10750)
        stages = [(f"{it:05}", (it,)) for it in iterations]
        return stages, {"02000", "06000", "10750"}, {"01000"}

    if case == "r8":
        names = ("s01", "s02", "s03", "s04", "final")
        iterations = (2000, 4000, 6000, 8000, 10750)
        stages = [(name, (it, it)) for name, it in zip(names, iterations)]
        return stages, {"s01", "s03", "final"}, set()

    uniform, restricted = runs
    baseline = uniform.positions.laser_z_um.sort_index()
    stages = []
    for name, it in (
        ("before_taper", 2000),
        ("within_taper", 2200),
        ("after_taper", 2400),
        ("mid_run", 4000),
        ("late_run", 6000),
        ("final", 10750),
    ):
        distance = restricted.positions.loc[it, "laser_z_um"]
        match = int((baseline - distance).abs().idxmin()) if name != "final" else it
        stages.append((name, (match, it)))
    return stages, {"before_taper", "late_run", "final"}, set()


def plot_snapshots(case, runs, folders, save_snapshots):
    wake_dir, _, beam_dir, _, sep_dir = folders
    stages, phase_stages, omit_separatrix = stage_plan(case, runs)
    phase_edges = np.linspace(-45 if case == "r8" else -28, 4, 181), np.linspace(1, 601, 201)
    rows, wake_panels = [], []
    for index, (name, iterations) in enumerate(stages, 1):
        snapshots = []
        for run, iteration in zip(runs, iterations, strict=True):
            path = DATA / "snapshots" / CASES[case] / f"{run.key}_{iteration:05}.npz"
            if path.is_file():
                snapshot = Snapshot.load(path)
            else:
                print(f"  Reading {run.label} at iteration {iteration}", flush=True)
                snapshot = run.read_snapshot(
                    iteration,
                    phase_edges if name in phase_stages else None,
                    name not in omit_separatrix,
                )
                if save_snapshots:
                    snapshot.save(path)
            snapshots.append(snapshot)
        filename = f"{index:02}_{name}" if len(runs) > 1 else name
        rows.append((name, filename, snapshots))
        wake_panels.append(
            (
                filename,
                [
                    (snapshot.frame, run.label, run.parameters)
                    for run, snapshot in zip(runs, snapshots)
                ],
            )
        )

    plotting.wake_frames(wake_panels, wake_dir, split=len(runs) > 1, name_by_iteration=case == "r8")
    phase_groups = [
        (
            run.label,
            run.species,
            [snapshots[i] for name, _, snapshots in rows if name in phase_stages],
        )
        for i, run in enumerate(runs)
    ]
    plotting.phase_space(phase_groups, beam_dir, *phase_edges)

    wake_records, contour_records, particle_records = [], [], []
    for name, filename, snapshots in rows:
        panels = []
        for run, snapshot in zip(runs, snapshots):
            frame = snapshot.frame
            low, high = frame.bucket or (None, None)
            record = dict(
                stage=name,
                case=run.label,
                iteration=frame.iteration,
                time_ps=frame.time_ps,
                laser_z_um=frame.laser_um,
                distance_from_entrance_um=run.distance(frame),
                bucket_low_xi_um=low,
                bucket_high_xi_um=high,
            )
            wake_records.append(dict(record, status=frame.bucket_status))
            if name in omit_separatrix:
                continue
            model, status = separatrix.contours(frame)
            panels.append((frame, model, status, snapshot.markers, run.label))
            contour_records.append(
                dict(
                    record,
                    status=status,
                    reference_ne_m3=frame.density,
                    beta_ref=frame.beta,
                    rear_saddle_xi_um=model.get("rear"),
                    front_saddle_xi_um=model.get("front"),
                    island_left_xi_um=model.get("left"),
                    island_right_xi_um=model.get("right"),
                    max_branch_residual=max(
                        (curve[2] for curve in model.get("curves", {}).values()), default=None
                    ),
                    species=run.species,
                    particles_plotted=len(snapshot.markers),
                )
            )
            for rank, (pid, xi, uz, row) in enumerate(snapshot.markers, 1):
                particle_records.append(
                    dict(
                        stage=name,
                        case=run.label,
                        iteration=frame.iteration,
                        species=run.species,
                        rank=rank,
                        id="" if pid is None else str(pid),
                        row=row,
                        xi_um=xi,
                        uz=uz,
                    )
                )
        if panels:
            title = None
            if len(runs) > 1:
                distance = " / ".join(
                    f"{run.distance(s.frame):.1f}" for run, s in zip(runs, snapshots)
                )
                label = (
                    "Final saved frames" if name == "final" else name.replace("_", " ").capitalize()
                )
                title = f"{label} · laser distance from entrance {distance} µm"
            separatrix.draw(
                panels, sep_dir / f"separatrix_{filename}.png", title, common_range=case == "r8"
            )

    pd.DataFrame(wake_records).to_csv(wake_dir / "snapshots.csv", index=False)
    data = sep_dir / "data"
    data.mkdir()
    pd.DataFrame(contour_records).to_csv(data / "snapshots.csv", index=False)
    columns = ("stage", "case", "iteration", "species", "rank", "id", "row", "xi_um", "uz")
    pd.DataFrame(particle_records, columns=columns).to_csv(data / "particles.csv", index=False)


def generate(case, output, args, configurations, laser, beam):
    sections = ("01_wake", "02_laser", "03_electrons", "04_injection", "05_separatrix")
    folders = tuple(output / section for section in sections)
    _, laser_dir, beam_dir, injection_dir, _ = folders
    for folder in (laser_dir, beam_dir, injection_dir) if args.tables_only else folders:
        folder.mkdir(parents=True)

    uniform = DATA / "ionisation"
    restricted = DATA / "restricted"
    config = configurations["Ionisation"]
    if case == "ionisation":
        plotting.laser_summary(laser, "Ionisation", laser_dir)
        plotting.beam_summary(uniform, laser, "Ionisation", beam_dir, config)
        plotting.injection(uniform, "Ionisation", injection_dir)
    elif case == "r8":
        plotting.r8_scalar_figures(
            DATA / "r8_comparison", laser_dir, beam_dir, injection_dir, beam, configurations
        )
    else:
        first_bucket = beam.loc[beam.population.eq("first_bucket")]
        plotting.restricted_scalar_figures(
            uniform, restricted, laser_dir, beam_dir, injection_dir, first_bucket
        )
    if case != "ionisation":
        plotting.uniform_origins(uniform, injection_dir / "02_Uniform_nitrogen_origins.png")

    if args.tables_only:
        return
    runs = [
        Run(
            "ionisation",
            args.run_root / RUNS["ionisation"][1],
            config,
            laser.set_index("iteration"),
        )
    ]
    if case == "r8":
        positions = beam.loc[beam.case.eq("R8") & beam.population.eq("first_bucket")].set_index(
            "iteration"
        )
        runs.append(Run(case, args.r8_run, configurations["R8"], positions))
    elif case == "restricted":
        positions = pd.read_csv(restricted / "laser.csv").set_index("iteration")
        runs.append(
            Run(case, args.run_root / RUNS[case][1], configurations["Restricted"], positions)
        )
    plot_snapshots(case, runs, folders, args.save_snapshots)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("all", *ACTIVE_RESULTS), default="all")
    parser.add_argument(
        "--tables-only", action="store_true", help="Redraw scalar figures from the included tables."
    )
    parser.add_argument(
        "--run-root",
        type=Path,
        default=ROOT / "runs",
        help="Directory containing ionization_run and restricted_100um_run.",
    )
    parser.add_argument(
        "--r8-run",
        type=Path,
        default=ROOT.parent / "r8-projects/downramp-r8/downramp_comparison/R8",
    )
    parser.add_argument(
        "--save-snapshots",
        action="store_true",
        help="Save the reduced snapshot data needed to redraw the HDF5-based figures.",
    )
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    if args.tables_only and args.save_snapshots:
        parser.error("--save-snapshots requires the full figure run.")
    for name in ("run_root", "r8_run", "output"):
        setattr(args, name, getattr(args, name).expanduser().resolve())

    selected = tuple(ACTIVE_RESULTS) if args.case == "all" else (args.case,)
    try:
        configurations = {
            label: run_config(ROOT / "simulation/run_configs" / f"{key}.json")
            for key, (label, _, _) in RUNS.items()
        }
        laser = pd.read_csv(DATA / "ionisation/laser.csv").sort_values("iteration")
        beam = (
            pd.read_csv(DATA / "r8_comparison/beam.csv")
            if {"r8", "restricted"}.intersection(selected)
            else None
        )
        if beam is not None:
            if (
                set(beam.case) != {"Ionisation", "R8"}
                or set(beam.energy_cut_MeV) != {20.0}
                or set(beam.acceptance_radius_um) != {2.0}
                or beam.duplicated(["case", "iteration", "population"]).any()
            ):
                raise ValueError(
                    "Expected one comparison row per case, iteration and population at 20 MeV and 2 µm."
                )

        args.output.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".figures-", dir=args.output) as temporary:
            stage = Path(temporary)
            for case in selected:
                name = ACTIVE_RESULTS[case] if args.output == ROOT / "results" else CASES[case]
                generate(case, stage / name, args, configurations, laser, beam)
            files = [path for path in stage.rglob("*") if path.is_file()]
            for path in files:
                target = args.output / path.relative_to(stage)
                target.parent.mkdir(parents=True, exist_ok=True)
                path.replace(target)
        print(f"Generated {sum(path.suffix == '.png' for path in files)} figures in {args.output}")
    except (OSError, ValueError, KeyError, ImportError) as error:
        parser.exit(2, f"Analysis stopped: {error}\n")


if __name__ == "__main__":
    main()
