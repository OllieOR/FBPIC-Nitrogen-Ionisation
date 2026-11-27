#!/usr/bin/env python3
"""Continue the midpoint pre-K FBPIC run from its checkpoint at iteration 10,000."""

import argparse
import csv
import fcntl
from hashlib import sha256
from importlib import metadata, util
import json
import os
from pathlib import Path
import re
import shutil
import sys
from tempfile import TemporaryDirectory

import h5py
import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
SOURCE_NAME = "restricted_100um_mid_pre_k_run"
OUTPUT_NAME = "restricted_100um_mid_pre_k_1mm_extension"
PROFILE = "N100_T10_He_moderate_pre_K_upramp"
INPUT_SHA256 = "dd19ce30db4ec9d65f00a88318b07d9b9c884a3ec45543cb7610483bd642eb27"
RESTART = 10_000
END = 20_000
PLASMA_END = 1.2e-3
TRAVEL = 1e-3
SPECIES_COUNT = 4
CHECKPOINT_FILES = Path("checkpoints/proc0/hdf5")
DIAGNOSTIC_DIRS = (Path("diags/hdf5"), Path("particle_history/hdf5"))


def read_json(path):
    return json.loads(path.read_text())


def save_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)


def matching_time(time, iteration, dt):
    return np.isclose(time, iteration * dt, atol=dt * .01, rtol=0)


def load_source(source):
    archived = source / "run_input.py"
    digest = sha256(archived.read_bytes()).hexdigest()
    spec = util.spec_from_file_location("archived_midpoint", archived)
    case = util.module_from_spec(spec)
    spec.loader.exec_module(case)
    original = case.parameters()
    expected = dict(profile_name=PROFILE, Nz=1200, Nr=100, Nm=2, p_nz=2, p_nr=2, p_nt=8,
                    N_step=10800, window_travel=540e-6, p_zmax=1e-3,
                    diag_period=50, history_period=200, checkpoint_period=2000)
    for key, value in expected.items():
        if original.get(key) != value:
            raise ValueError(f"Archived midpoint {key} is {original.get(key)!r}, expected {value!r}.")
    case.validate_setup()

    config = source / "run_config.json"
    record = read_json(config) if config.is_file() else {}
    reference = source / "ionization_baseline_reference.json"
    fingerprint = case.code_fingerprint() if reference.is_file() else None
    if record:
        if record.get("case") != PROFILE or record.get("parameters") != original:
            raise ValueError(f"The saved source parameters disagree with {archived}.")
        if fingerprint is not None and record.get("input_fingerprint") != fingerprint:
            raise ValueError("The archived midpoint input and baseline reference fail the saved fingerprint.")
    if (not record or fingerprint is None) and digest != INPUT_SHA256:
        raise ValueError("The source metadata is incomplete and the archived midpoint script differs from the audited copy.")
    provenance = "source run_config.json" if record else "audited archived run_input.py; run_config.json absent"
    return case, original, record, digest, provenance


def snapshots(folder):
    entries = {}
    for path in sorted(folder.glob("data*.h5")):
        match = re.fullmatch(r"data(\d+)\.h5", path.name)
        if match:
            iteration = int(match[1])
            if iteration in entries:
                raise ValueError(f"Duplicate records for iteration {iteration} in {folder}.")
            entries[iteration] = path
    return entries


def check_checkpoint(path, iteration, case):
    if path is None:
        raise ValueError(f"No exact iteration-{iteration} checkpoint was found.")
    with h5py.File(path, "r") as handle:
        group = handle[f"data/{iteration}"]
        if not matching_time(group.attrs["time"] * group.attrs.get("timeUnitSI", 1), iteration, case.dt):
            raise ValueError(f"Checkpoint time disagrees with iteration {iteration}: {path}")
        species = group["particles"]
        if set(species) != {f"species {index}" for index in range(SPECIES_COUNT)}:
            raise ValueError(f"Expected exactly four midpoint species in {path}.")
        for index in range(SPECIES_COUNT):
            population = species[f"species {index}"]
            records = {"position", "momentum", "weighting", "charge"}
            if index >= 2:
                records.add("id")
            if not records.issubset(population):
                raise ValueError(f"Checkpoint species {index} is missing {sorted(records - set(population))}: {path}")
        for field in ("E", "B"):
            for component in "rtz":
                dataset = group[f"fields/{field}/{component}"]
                if dataset.ndim != 3 or dataset.shape[0] != 2 * case.Nm - 1:
                    raise ValueError(f"Unexpected {field}/{component} mode shape {dataset.shape}: {path}")
    return path


def inspect(source):
    case, original, record, digest, provenance = load_source(source)
    checkpoint = snapshots(source / CHECKPOINT_FILES).get(RESTART)
    if checkpoint is None:
        raise ValueError(
            f"Missing iteration-{RESTART} checkpoint in {source / CHECKPOINT_FILES}. "
            f"Expected data{RESTART:08d}.h5."
        )
    check_checkpoint(checkpoint, RESTART, case)
    case.p_zmax = PLASMA_END
    case.window_travel = TRAVEL
    case.N_step = END
    case.last_snapshot = (END - 1) // case.diag_period * case.diag_period
    case.validate_setup()
    extended = case.parameters()
    changed = {key for key in original if original[key] != extended[key]}
    if changed != {"p_zmax", "window_travel", "N_step", "last_snapshot"}:
        raise ValueError(f"Unexpected changes to the midpoint setup: {sorted(changed)}")
    manifest = {
        "kind": "FBPIC_mid_pre_k_1mm_checkpoint_extension_v1",
        "source_run": str(source),
        "original_profile_name": case.profile_name,
        "original_input_sha256": digest,
        "original_fingerprint": record.get("input_fingerprint"),
        "source_parameters_from": provenance,
        "original_parameters": original,
        "extension_parameters": extended,
        "source_checkpoint_iteration": RESTART,
        "source_checkpoint_name": str(checkpoint),
        "source_checkpoint_size": checkpoint.stat().st_size,
    }
    return case, record, checkpoint, manifest


def create_simulation(case, checkpoint, iteration, output):
    from fbpic.main import Simulation
    from fbpic.openpmd_diag import restart_from_checkpoint, set_periodic_checkpoint
    from fbpic.utils.random_seed import set_random_seed
    from scipy.constants import e, m_e, m_p

    set_random_seed(case.random_seed)
    sim = Simulation(case.Nz, case.zmax, case.Nr, case.rmax, case.Nm, case.dt,
                     zmin=case.zmin, n_order=case.n_order, use_cuda=case.use_cuda,
                     boundaries=case.boundaries)
    if sim.comm.size != 1:
        raise ValueError("Use a single CPU process without mpirun.")
    loading = dict(p_zmin=case.p_zmin, p_zmax=case.p_zmax, p_rmax=case.p_rmax,
                   p_nz=case.p_nz, p_nr=case.p_nr, p_nt=case.p_nt)
    he = sim.add_new_species(q=e, m=4 * m_p, n=case.n_He, dens_func=case.helium_profile, **loading)
    ni = sim.add_new_species(q=5 * e, m=14 * m_p, n=case.n_N, dens_func=case.nitrogen_profile, **loading)
    electrons = sim.add_new_species(q=-e, m=m_e, n=case.n_He + 5 * case.n_N,
                                    dens_func=case.electron_profile, **loading)
    n_electrons = sim.add_new_species(q=-e, m=m_e, continuous_injection=False)
    he.make_ionizable("He", target_species=electrons, level_start=case.helium_level_start)
    ni.make_ionizable("N", target_species=n_electrons, level_start=case.nitrogen_level_start)
    case.correct_restart_counter()

    # Expose just the verified snapshot. The FBPIC reader otherwise scans the entire checkpoint directory.
    with TemporaryDirectory(prefix="midpoint-checkpoint-") as restart_root:
        folder = Path(restart_root) / "proc0/hdf5"
        folder.mkdir(parents=True)
        (folder / f"data{iteration:08d}.h5").symlink_to(checkpoint)
        restart_from_checkpoint(sim, iteration=iteration, checkpoint_dir=restart_root)
    if sim.iteration != iteration or not matching_time(sim.time, iteration, case.dt):
        raise RuntimeError("FBPIC restored an unexpected time or iteration.")
    sim.set_moving_window(v=case.v_window)
    case.configure_diagnostics(sim, electrons, n_electrons, output)
    set_periodic_checkpoint(sim, case.checkpoint_period, checkpoint_dir=str(output / "checkpoints"))
    return sim


def record_sources(source, output, case):
    columns = case.density_columns(np.linspace(0, case.p_zmax, 2401))
    np.savetxt(output / "prescribed_density_profile.csv", columns, delimiter=",", comments="",
               header="z_um,helium_nuclei_m-3,nitrogen_nuclei_m-3,initial_free_electrons_m-3,"
                      "preK_reference_electrons_m-3,fully_stripped_reference_electrons_m-3")
    shutil.copy2(source / "run_input.py", output / "original_midpoint_run_input.py")
    shutil.copy2(__file__, output / "extension_launcher.py")
    reference = source / "ionization_baseline_reference.json"
    if reference.is_file():
        shutil.copy2(reference, output / reference.name)


def restore_point(output, case, source_checkpoint, target):
    candidates = snapshots(output / CHECKPOINT_FILES)
    for iteration in sorted(candidates, reverse=True):
        if RESTART < iteration <= target:
            try:
                return iteration, check_checkpoint(candidates[iteration], iteration, case)
            except (KeyError, OSError, ValueError) as error:
                print(f"Ignoring incomplete extension checkpoint {candidates[iteration]} ({error})", flush=True)
    return RESTART, source_checkpoint


def archive_partial_output(output, restart):
    from datetime import datetime, timezone

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    archive = output / "interrupted_attempts" / stamp
    for relative in (*DIAGNOSTIC_DIRS, CHECKPOINT_FILES):
        for iteration, path in snapshots(output / relative).items():
            # Keep the checkpoint that is about to be read and earlier diagnostic coverage.
            first = restart + (relative == CHECKPOINT_FILES)
            if iteration >= first:
                destination = archive / relative / path.name
                destination.parent.mkdir(parents=True, exist_ok=True)
                path.rename(destination)
    if archive.is_dir():
        print(f"Saved interrupted output in {archive}", flush=True)


def verify_coverage(output, case, target):
    fields = set(range(RESTART, target, case.diag_period))
    history = set(range(RESTART, target, case.history_period))
    if case.last_snapshot < target:
        history.add(case.last_snapshot)
    for relative, expected in zip(DIAGNOSTIC_DIRS, (fields, history), strict=True):
        missing = expected - snapshots(output / relative).keys()
        if missing:
            raise ValueError(f"Missing {relative} records for iterations {sorted(missing)}.")


def run_extension(source, output, smoke=False):
    output.parent.mkdir(parents=True, exist_ok=True)
    lock_path = output.with_name(f".{output.name}.lock")
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        case, record, source_checkpoint, manifest = inspect(source)
        target = RESTART + 51 if smoke else END  # Include a post-restart field at 10,050.
        manifest.update(output_run=str(output), target_iteration=target)
        manifest_file = output / "extension_manifest.json"
        if output.exists() and any(output.iterdir()) and not manifest_file.is_file():
            raise ValueError(f"Output directory is occupied without an extension manifest: {output}")
        if manifest_file.is_file():
            previous = read_json(manifest_file)
            if any(previous.get(key) != value for key, value in manifest.items()):
                raise ValueError(f"Existing extension settings differ from the current source: {output}")
            if previous.get("status") == "complete" and previous.get("completed_iteration") == target:
                verify_coverage(output, case, target)
                print(f"Already complete at {target:,}: {output}", flush=True)
                return

        versions = runtime_versions()
        differences = {
            key: (record["software"][key], versions[key])
            for key in versions.keys() & record.get("software", {}).keys()
            if record["software"][key] != versions[key]
        }
        if differences:
            print(f"Recorded source package versions and current versions differ: {differences}", flush=True)
        output.mkdir(parents=True, exist_ok=True)
        restart, checkpoint = restore_point(output, case, source_checkpoint, target)
        if restart < target:
            archive_partial_output(output, restart)
        save_json(manifest_file, dict(manifest, status="starting", last_restart=restart))
        record_sources(source, output, case)
        config = dict(case=case.profile_name, parameters=case.parameters(), software=versions,
                      threads=os.environ["NUMBA_NUM_THREADS"], completed_iteration=restart)
        config_path = output / "run_config.json"
        save_json(config_path, config)
        if restart < target:
            sim = create_simulation(case, checkpoint, restart, output)
            print(f"Continuing {restart:,} → {target:,} from {checkpoint}", flush=True)
            sim.step(target - restart)
            if sim.iteration != target or not matching_time(sim.time, target, case.dt):
                raise RuntimeError(f"Unexpected simulation endpoint {sim.iteration}.")
            time = float(sim.time)
        else:
            time = target * case.dt
        verify_coverage(output, case, target)
        if not smoke:
            check_checkpoint(snapshots(output / CHECKPOINT_FILES).get(target), target, case)
        config.update(completed_iteration=target, simulation_time_s=time)
        save_json(config_path, config)
        save_json(manifest_file, dict(manifest, status="complete", last_restart=restart,
                                      completed_iteration=target, simulation_time_s=time))
        print(f"Completed at {target:,}. Output: {output}", flush=True)


def runtime_versions():
    versions = {name: metadata.version(name)
                for name in ("fbpic", "openPMD-viewer", "numpy", "scipy", "numba", "h5py")}
    if versions["fbpic"] != "0.27.0":
        raise ValueError("Activate the original fbpic environment with FBPIC 0.27.0.")
    return versions


def overlap_report(source, output):
    from openpmd_viewer import OpenPMDTimeSeries
    from scipy.constants import c, e, m_e

    locations = [path / DIAGNOSTIC_DIRS[0] for path in (source, output)]
    indices = [snapshots(path) for path in locations]
    iterations = [it for it in (10050, 10400, 10750) if all(it in index for index in indices)]
    if not iterations:
        raise ValueError("No common post-restart field snapshots for the overlap check.")
    series = [OpenPMDTimeSeries(str(path), check_all_files=False, backend="h5py") for path in locations]
    rows = []
    for iteration in iterations:
        values, fields = [], []
        for ts, index in zip(series, indices, strict=True):
            w, ux, uy, uz = ts.get_particle(["w", "ux", "uy", "uz"], iteration=iteration,
                                           species="nitrogen_electrons")
            energy = (np.sqrt(1 + ux**2 + uy**2 + uz**2) - 1) * m_e * c**2 / e / 1e6
            mask = (uz >= 1) & (energy >= 20) & (w > 0)
            values.append((float(e * w[mask].sum() * 1e12),
                           float(np.average(energy[mask], weights=w[mask])) if mask.any() else np.nan))
            with h5py.File(index[iteration], "r") as handle:
                fields.append(handle[f"data/{iteration}/fields/E/z"][()])
        before, after = values
        norm = np.linalg.norm(fields[0])
        difference = np.linalg.norm(fields[1] - fields[0]) / norm if norm else np.nan
        rows.append(dict(iteration=iteration, original_charge_pC=before[0], extension_charge_pC=after[0],
                         original_mean_K_MeV=before[1], extension_mean_K_MeV=after[1],
                         relative_Ez_L2_difference=difference))
    path = output / "restart_overlap_report.csv"
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved restart overlap for forward nitrogen electrons with K ≥ 20 MeV: {path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=PROJECT)
    parser.add_argument("--source-run", type=Path)
    parser.add_argument("--output-run", type=Path)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--dry-run", action="store_true")
    modes.add_argument("--smoke-test", action="store_true")
    modes.add_argument("--run", action="store_true")
    modes.add_argument("--overlap-report", action="store_true")
    args = parser.parse_args()
    project = args.project.expanduser().resolve()
    source = (args.source_run or project / "runs" / SOURCE_NAME).expanduser().resolve()
    requested = (args.output_run or project / "runs" / OUTPUT_NAME).expanduser()
    if args.smoke_test:
        requested = requested.with_name(f"{requested.name}_smoke")
    output = requested.resolve()
    os.environ.setdefault("NUMBA_NUM_THREADS", "10")

    try:
        if requested.is_symlink() or output == source or output in source.parents or source in output.parents:
            raise ValueError("Choose a separate, nonnested extension directory.")
        for key in ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "MV2_COMM_WORLD_SIZE"):
            if int(os.environ.get(key, "1")) != 1:
                raise ValueError("Use a single CPU process without mpirun.")
        if args.dry_run:
            runtime_versions()
            case, _, checkpoint, manifest = inspect(source)
            print(f"Verified midpoint checkpoint: {checkpoint}", flush=True)
            print(f"Provenance: {manifest['source_parameters_from']}", flush=True)
            print(f"Plan: {RESTART:,} → {END:,}; last field and history snapshot {case.last_snapshot:,}.")
            print(f"Output: {output}", flush=True)
        elif args.overlap_report:
            overlap_report(source, output)
        else:
            run_extension(source, output, smoke=args.smoke_test)
    except (OSError, KeyError, ImportError, ValueError, RuntimeError, AssertionError) as error:
        parser.exit(1, f"Midpoint extension: {error}\n")


if __name__ == "__main__":
    main()
