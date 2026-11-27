"""Read the three completed 1 mm runs at matching time steps."""

from contextlib import contextmanager
from dataclasses import dataclass
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from core.measurements import file_index

END = 20000
FINAL = 19950
CADENCE = 50
RESTART = 10000
CASES = (
    ("Flat pre-K", "restricted_100um_flat_pre_k_1mm_run", None,
     "N100_T10_He_compensated_pre_K_density", 4.5e24),
    ("Mid pre-K", "restricted_100um_mid_pre_k_1mm_extension", "restricted_100um_mid_pre_k_run",
     "N100_T10_He_moderate_pre_K_upramp", 5.e24),
    ("Original restricted", "restricted_100um_1mm_matched_control", "restricted_100um_run",
     "N100_T10_He_compensated_full_density", 5.5e24),
)
FINAL_ITERATIONS = tuple(range(0, END, CADENCE))


@dataclass
class Run:
    label: str
    path: Path
    original: Path | None
    config: dict
    fields: dict
    laser: object = None


def read_json(path):
    return json.loads(path.read_text())


def scan_fields(path, dt, expected):
    files = file_index(path / "diags/hdf5")
    missing = set(expected) - files.keys()
    if missing:
        raise ValueError(f"{path}: {len(missing)} field snapshots missing, first is {min(missing):,}.")
    for iteration in expected:
        if not np.isclose(files[iteration][1], dt * iteration, rtol=1e-7, atol=1e-18):
            raise ValueError(f"{files[iteration][0]}: time does not match iteration {iteration}.")
    return {i: files[i][0] for i in expected}


def read_runs(project):
    runs = []
    for label, folder, source, profile, helium in CASES:
        path = (project / "runs" / folder).resolve()
        original = (project / "runs" / source).resolve() if source else None
        manifest = path / ("extension_manifest.json" if original else "run_config.json")
        record = read_json(manifest)
        if record.get("completed_iteration") != END or (original and record.get("status") != "complete"):
            raise ValueError(f"{label} is not recorded complete at iteration {END:,} in {manifest}.")
        config = record["extension_parameters" if original else "parameters"]
        if config.get("profile_name") != profile or not np.isclose(config["n_He_accelerator"], helium):
            raise ValueError(f"{manifest}: expected {profile} with n_He_accelerator={helium:g}.")
        if config.get("N_step") != END or config.get("diag_period") != CADENCE or config.get("last_snapshot") != FINAL:
            raise ValueError(f"{manifest}: expected 20,000 steps with the final field at 19,950.")
        if not np.isclose(config["window_travel"], 1e-3) or not np.isclose(config["p_zmax"], 1.2e-3):
            raise ValueError(f"{manifest}: expected 1 mm of window travel through 1.2 mm of plasma.")
        if "n_N_second" in config:
            raise ValueError(f"{manifest}: the three-way comparison uses the single-window runs.")
        if original:
            old = record["original_parameters"]
            changes = {k for k in old.keys() | config.keys() if old.get(k) != config.get(k)}
            if (Path(record["source_run"]).resolve() != original or record["source_checkpoint_iteration"] != RESTART
                    or changes != {"p_zmax", "window_travel", "N_step", "last_snapshot"}):
                raise ValueError(f"{manifest}: the continuation must use only the travel changes from iteration 10,000.")
            fields = scan_fields(original, config["dt"], range(0, RESTART, CADENCE))
            fields.update(scan_fields(path, config["dt"], range(RESTART, END, CADENCE)))
        else:
            fields = scan_fields(path, config["dt"], FINAL_ITERATIONS)
        runs.append(Run(label, path, original, config, fields))
    reference = runs[0].config
    for run in runs[1:]:
        differences = {k for k in reference.keys() | run.config.keys() if reference.get(k) != run.config.get(k)}
        differences -= {"profile_name", "n_He_accelerator", "history_species"}
        if differences:
            raise ValueError(f"{run.label}: unexpected differences from Flat pre-K: {sorted(differences)}.")
    return runs


@contextmanager
def selected_series(paths):
    from openpmd_viewer import OpenPMDTimeSeries

    with TemporaryDirectory(prefix="restricted-1mm-fields-") as folder:
        for path in paths.values():
            link = Path(folder) / path.name
            if not link.exists():
                link.symlink_to(path.resolve())
        yield OpenPMDTimeSeries(folder, check_all_files=False, backend="h5py")
