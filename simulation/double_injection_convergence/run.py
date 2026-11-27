#!/usr/bin/env python3
"""Run the original two-window nitrogen profile at higher numerical resolution."""

import argparse
import fcntl
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
ORIGINAL = "second_injection_175_205um_run"
EXTENSION = "second_injection_175_205um_1mm_extension"
CASES = {"nm3-nt16": (3, 16), "nm2-nt16": (2, 16)}
PROFILE = "N100_T10_SecondN175_205_n02_preK_compensated"
EXTENSION_KIND = "FBPIC_second_injection_1mm_checkpoint_extension_v1"
END = 20000
FINAL = 19950


def run_folder(project, name):
    return project / "runs" / f"double_injection_20pct_1mm_{name.replace('-', '_')}"


def read_json(path):
    return json.loads(path.read_text())


def changes(reference, candidate):
    return {
        key for key in reference.keys() | candidate.keys()
        if key not in reference or key not in candidate or reference[key] != candidate[key]
    }


def prepare_case(project, name):
    original = project / "runs" / ORIGINAL
    extension = project / "runs" / EXTENSION
    reference = read_json(original / "run_config.json")
    manifest = read_json(extension / "extension_manifest.json")
    if (
        reference["completed_iteration"] != 10800
        or manifest["kind"] != EXTENSION_KIND
        or manifest["status"] != "complete"
        or manifest["completed_iteration"] != END
        or Path(manifest["source_run"]).resolve() != original.resolve()
        or manifest["source_checkpoint_iteration"] != 10000
        or manifest["original_parameters"] != reference["parameters"]
        or manifest["original_fingerprint"] != reference["input_fingerprint"]
    ):
        raise ValueError("Expected the completed original 20% N1 run and its verified 1 mm extension.")

    spec = importlib.util.spec_from_file_location("archived_double_input", original / "run_input.py")
    case = importlib.util.module_from_spec(spec)
    # Reuse the recorded thread configuration unless the caller overrides it.
    if reference.get("threads") is not None:
        os.environ.setdefault("NUMBA_NUM_THREADS", str(reference["threads"]))
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(case)
    finally:
        sys.dont_write_bytecode = previous
    initial = case.parameters()
    if (
        case.profile_name != PROFILE
        or reference["case"] != PROFILE
        or initial != reference["parameters"]
        or case.code_fingerprint() != reference["input_fingerprint"]
        or (case.Nz, case.Nr, case.Nm, case.p_nz, case.p_nr, case.p_nt)
        != (1200, 100, 2, 2, 2, 8)
    ):
        raise ValueError("Archived inputs do not match the original 20% run configuration.")

    baseline = manifest["extension_parameters"]
    case.p_zmax = 1.2e-3
    case.window_travel = 1.0e-3
    case.N_step = round(case.window_travel / (case.v_window * case.dt))
    case.last_snapshot = (case.N_step - 1) // case.diag_period * case.diag_period
    if case.parameters() != baseline or (case.N_step, case.last_snapshot) != (END, FINAL):
        raise ValueError("Fresh 1 mm settings do not match the completed extension.")

    case.Nm, case.p_nt = CASES[name]
    expected = {"p_nt", "Nm"} if case.Nm != baseline["Nm"] else {"p_nt"}
    if changes(baseline, case.parameters()) != expected:
        raise ValueError("The rerun changes parameters beyond the requested resolution.")
    case.validate_setup()
    return case, reference


def write_json(path, record):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(record, indent=2) + "\n")
    temporary.replace(path)


def run(case, reference, output, name, resume):
    software = case.check_software()
    if software != reference["software"]:
        raise ValueError("Use the same software versions as the completed reference.")
    threads = os.environ.get("NUMBA_NUM_THREADS")
    if reference.get("threads") is not None and threads != str(reference["threads"]):
        raise ValueError(f"Set NUMBA_NUM_THREADS={reference['threads']} to match the original run.")
    record_path = output / "run_config.json"
    identity = dict(
        case=PROFILE,
        resolution_case=name,
        parameters=case.parameters(),
        input_fingerprint=reference["input_fingerprint"],
        software=software,
        threads=threads,
    )

    if not resume:
        output.mkdir(parents=True, exist_ok=False)
    with (output / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if resume:
            record = read_json(record_path)
            if any(record.get(key) != value for key, value in identity.items()):
                raise ValueError("Existing output belongs to a different run or environment.")
            if record["completed_iteration"] == END:
                print("Already completed.", flush=True)
                return
            if not any((output / "checkpoints").glob("proc0/hdf5/*.h5")):
                raise ValueError("No saved checkpoint from this resolution case.")
        else:
            record = dict(identity, completed_iteration=0)
            write_json(record_path, record)
            np.savetxt(
                output / "prescribed_density_profile.csv",
                case.density_columns(np.linspace(0, case.p_zmax, 2401)),
                delimiter=",", comments="",
                header="z_um,helium_nuclei_m-3,first_N_nuclei_m-3,second_N_nuclei_m-3,"
                       "initial_free_electrons_m-3,preK_reference_electrons_m-3,"
                       "fully_stripped_reference_electrons_m-3",
            )
        simulation = case.create_simulation(output, restart=resume)
        start = int(simulation.iteration)
        if (resume and not 0 < start <= END) or (not resume and start != 0):
            raise ValueError(f"Unexpected starting iteration {start}.")
        remaining = END - start
        print(f"Starting at iteration {start}; {remaining} steps remaining.", flush=True)
        if remaining:
            simulation.step(remaining)
        if int(simulation.iteration) != END:
            raise RuntimeError("Simulation ended before the 1 mm target.")
        record.update(completed_iteration=END, simulation_time_s=float(simulation.time))
        write_json(record_path, record)
        print(f"Completed {END} iterations. Final regular diagnostic: {FINAL}.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, default="nm3-nt16")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Validate inputs and print the plan (default).")
    mode.add_argument("--run", action="store_true", help="Start at iteration zero in the new run folder.")
    mode.add_argument("--resume", action="store_true", help="Resume a checkpoint from this resolution case.")
    args = parser.parse_args()
    try:
        case, reference = prepare_case(PROJECT, args.case)
        output = run_folder(PROJECT, args.case)
        case.print_setup(output)
        print(f"Resolution: Nm={case.Nm}, p_nt={case.p_nt}", flush=True)
        if args.run or args.resume:
            run(case, reference, output, args.case, args.resume)
        else:
            print("Dry run passed. No files written.", flush=True)
    except (KeyError, OSError, RuntimeError, ValueError, AssertionError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
