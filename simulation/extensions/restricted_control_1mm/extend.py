#!/usr/bin/env python3
"""Continue the restricted nitrogen control from iteration 10000 to 20000."""

import argparse
import csv
import importlib.util
import json
import os
import re
import shutil
import sys
from pathlib import Path

os.environ.setdefault("NUMBA_NUM_THREADS", "10")

ORIGINAL_RUN_NAME = "restricted_100um_run"
NEW_RUN_NAME = "restricted_100um_1mm_matched_control"
SOURCE_ITERATION = 10000
TARGET_STEPS = 20000
NEW_P_ZMAX = 1.2e-3
NEW_WINDOW_TRAVEL = 1.0e-3
EXPECTED_OLD_P_ZMAX = 1.0e-3
EXPECTED_OLD_STEPS = 10800
EXPECTED_OLD_TRAVEL = 540.0e-6
SPECIES_COUNT = 4
CHANGED_KEYS = ("p_zmax", "window_travel", "N_step", "last_snapshot")
ORIGINAL_FINGERPRINT = (
    "66f88b27fdcb165392d95fcd62e4eae26d643474756508ec291d9878265210ee"
)
EXPECTED_CASE = "N100_T10_He_compensated_full_density"


def must(value, message):
    if not value:
        raise RuntimeError(message)


def load_module(path, name):
    path = Path(path)
    must(path.is_file(), f"Missing archived run input: {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def source_context(project, source):
    import numpy as np

    source = source.resolve()
    archived = source / "run_input.py"
    must(
        archived.is_file(),
        f"Original run_input.py missing: {archived}\nUse the archived source from the original run, not an edited working script.",
    )
    source_cfg = source / "run_config.json"
    must(source_cfg.is_file(), f"Missing original run_config.json: {source_cfg}")
    record = json.loads(source_cfg.read_text())
    case = load_module(archived, "original_restricted_run_input_for_extension")
    must(
        record.get("case") == case.profile_name == EXPECTED_CASE,
        "Original restricted case name differs from the verified restricted profile.",
    )
    must(
        record.get("input_fingerprint") == ORIGINAL_FINGERPRINT,
        "Original fingerprint differs from the verified archived restricted source. Refusing restart.",
    )
    must(
        record.get("parameters") == case.parameters(),
        "Original saved parameters disagree with the archived source. Refusing restart.",
    )
    must(
        record.get("input_fingerprint") == case.code_fingerprint(),
        "Original archived code/reference fingerprint mismatch. Refusing restart.",
    )
    must(
        int(record.get("completed_iteration", -1)) == EXPECTED_OLD_STEPS,
        f"Original run must be completed at {EXPECTED_OLD_STEPS}. Got {record.get('completed_iteration')}.",
    )
    must(
        np.isclose(
            float(record.get("simulation_time_s", -1)),
            case.dt * EXPECTED_OLD_STEPS,
            atol=case.dt * 0.01,
            rtol=0,
        ),
        "Original completion time inconsistent with 10800 timesteps.",
    )
    for key, exp in [
        ("p_zmax", EXPECTED_OLD_P_ZMAX),
        ("window_travel", EXPECTED_OLD_TRAVEL),
        ("N_step", EXPECTED_OLD_STEPS),
        ("Nz", 1200),
        ("Nr", 100),
        ("Nm", 2),
        ("p_nz", 2),
        ("p_nr", 2),
        ("p_nt", 8),
        ("diag_period", 50),
        ("history_period", 200),
        ("checkpoint_period", 2000),
    ]:
        value = getattr(case, key)
        must(
            np.isclose(value, exp, rtol=1e-12, atol=0),
            f"Original {key}={value} differs from expected {exp}.",
        )
    case.validate_setup()
    must(
        str(record.get("threads")) == "10",
        "Original run must have recorded 10 Numba threads.",
    )
    must(SOURCE_ITERATION < EXPECTED_OLD_STEPS, "Invalid requested source checkpoint.")
    return case, record


def exact_checkpoint(checkpoint_root, iteration):
    """Require a physical exact-iteration checkpoint."""
    import h5py

    # FBPIC's openPMD HDF5 writer uses data%08d.h5, e.g. data00010000.h5.
    # Check the canonical name first; accept an unpadded legacy filename only
    # if its /data/<iteration> group also matches exactly (verified below).
    data_dir = Path(checkpoint_root) / "proc0" / "hdf5"
    candidates = [
        data_dir / f"data{iteration:08d}.h5",
        data_dir / f"data{iteration}.h5",
    ]
    path = next((p for p in candidates if p.is_file() and p.stat().st_size > 0), None)
    if path is None:
        available = (
            sorted(p.name for p in data_dir.glob("data*.h5"))
            if data_dir.is_dir()
            else []
        )
        raise RuntimeError(
            f"Exact iteration-{iteration} checkpoint not found in {data_dir}. "
            f"Tried: {[p.name for p in candidates]}. "
            f"Available files: {available if available else 'none'}"
        )
    with h5py.File(path, "r") as f:
        must("data" in f, f"Checkpoint lacks /data: {path}")
        must(str(iteration) in f["data"], f"Checkpoint lacks /data/{iteration}: {path}")
        it = f["data"][str(iteration)]
        must("particles" in it, f"Checkpoint lacks particle species: {path}")
        for k in range(SPECIES_COUNT):
            must(
                f"species {k}" in it["particles"],
                f"Checkpoint missing species {k}: {path}",
            )
        must(
            len(it["particles"]) == SPECIES_COUNT,
            f"Checkpoint expected exactly {SPECIES_COUNT} species, found {len(it['particles'])}: {path}",
        )
        # FBPIC 0.27.0 writes meshesPath='/data/%T/fields/'.
        # Require both E and B, with all three cylindrical components for Nm=2.
        must(
            "fields" in it,
            f"Checkpoint missing /data/{iteration}/fields (E and B): {path}",
        )
        fields = it["fields"]
        expected_modes = 2 * 2 - 1  # archived reference is Nm=2, checked above
        for field_name in ("E", "B"):
            must(field_name in fields, f"Checkpoint missing {field_name} field: {path}")
            for component in ("r", "t", "z"):
                must(
                    component in fields[field_name],
                    f"Checkpoint missing {field_name}/{component} field: {path}",
                )
                ds = fields[field_name][component]
                must(
                    isinstance(ds, h5py.Dataset)
                    and ds.ndim == 3
                    and ds.shape[0] == expected_modes
                    and ds.shape[1] > 0
                    and ds.shape[2] > 0,
                    f"Invalid {field_name}/{component} field shape {getattr(ds, 'shape', None)}: {path}",
                )
    return path


def flat_check(project, flat_input):
    """Verify the *executed* flat pre-K input matches extension's length/end."""
    import numpy as np

    flat_input = flat_input.resolve()
    flat = load_module(flat_input, "flat_pre_k_archived_input_check")
    for key, exp in [
        ("p_zmax", NEW_P_ZMAX),
        ("window_travel", NEW_WINDOW_TRAVEL),
        ("N_step", TARGET_STEPS),
        ("Nz", 1200),
        ("Nr", 100),
        ("Nm", 2),
        ("p_nz", 2),
        ("p_nr", 2),
        ("p_nt", 8),
    ]:
        val = getattr(flat, key)
        must(
            np.isclose(val, exp, rtol=1e-12, atol=0),
            f"Flat pre-K run {key}={val}, expected {exp}.",
        )
    must(
        (flat_input.parent / "run_config.json").is_file(),
        "Flat pre-K completed run configuration missing.",
    )
    flat_record = json.loads((flat_input.parent / "run_config.json").read_text())
    must(
        flat_record.get("parameters") == flat.parameters()
        and flat_record.get("input_fingerprint") == flat.code_fingerprint(),
        "Flat pre-K archived input disagrees with its executed configuration.",
    )
    must(
        int(flat_record.get("completed_iteration", -1)) == TARGET_STEPS,
        "Flat pre-K comparison must have completed 20000 iterations.",
    )
    return flat


def double_check(double_run, restricted):
    """Check the actual original double-injection input, without modifying either run."""
    import numpy as np

    archived = double_run / "run_input.py"
    cfg = double_run / "run_config.json"
    must(
        archived.is_file() and cfg.is_file(),
        f"Matched original double-injection source/config not found: {double_run}",
    )
    actual = json.loads(cfg.read_text())
    case = load_module(archived, "executed_double_reference_for_restricted_control")
    must(
        actual.get("parameters") == case.parameters()
        and actual.get("input_fingerprint") == case.code_fingerprint(),
        "Executed double-injection code/configuration fingerprint mismatch.",
    )
    must(
        int(actual.get("completed_iteration", -1)) == EXPECTED_OLD_STEPS,
        "Original double-injection run must have completed 10800 iterations.",
    )
    old = restricted.parameters()
    other = case.parameters()
    mismatches = [
        k for k in old if k != "profile_name" and k in other and old[k] != other[k]
    ]
    must(
        not mismatches,
        f"Restricted setup differs from original double setup in common parameters: {mismatches}",
    )
    z = np.linspace(0, 1.2e-3, 1201)
    r = np.zeros_like(z)
    np.testing.assert_allclose(
        restricted.n_N * restricted.nitrogen_profile(z, r),
        case.n_N * case.nitrogen_profile(z, r),
        rtol=1e-12,
        atol=0,
    )
    mask = (z < case.second_start - 1.0e-9) | (z > case.second_end + 1.0e-9)
    np.testing.assert_allclose(
        restricted.n_He * restricted.helium_profile(z[mask], r[mask]),
        case.n_He * case.helium_profile(z[mask], r[mask]),
        rtol=1e-12,
        atol=0,
    )
    return case, actual


def extended_settings(case):
    """Set the four continuation parameters in the imported run input."""
    import numpy as np

    old = case.parameters()
    case.p_zmax = NEW_P_ZMAX
    case.window_travel = NEW_WINDOW_TRAVEL
    case.N_step = TARGET_STEPS
    case.last_snapshot = (TARGET_STEPS - 1) // case.diag_period * case.diag_period
    must(
        np.isclose(
            TARGET_STEPS * case.dt * case.v_window, NEW_WINDOW_TRAVEL, rtol=1e-12
        ),
        "Target length and iteration count are inconsistent.",
    )
    must(
        case.zmax + NEW_WINDOW_TRAVEL < NEW_P_ZMAX,
        "The front of the moving window would reach the prescribed plasma end.",
    )
    case.validate_setup()
    new = case.parameters()
    changed = {k for k in old if old[k] != new[k]}
    must(changed == set(CHANGED_KEYS), f"Unexpected changes to setup: {changed}")
    return old, new


def newest_own_checkpoint(output):
    folder = output / "checkpoints" / "proc0" / "hdf5"
    if not folder.exists():
        return None
    iters = []
    for p in folder.glob("data*.h5"):
        m = re.fullmatch(r"data(\d+)\.h5", p.name)
        if m and int(m.group(1)) > SOURCE_ITERATION:
            iters.append(int(m.group(1)))
    return max(iters, default=None)


def stable_manifest_payload(
    project,
    source,
    output,
    flat_path,
    double_path,
    double_record,
    case,
    original,
    original_pars,
    new_pars,
    checkpoint,
):
    return {
        "kind": "FBPIC_restricted_1mm_matched_control_v1",
        "source_run": str(source),
        "output_run": str(output),
        "flat_input": str(flat_path),
        "original_double_run": str(double_path),
        "original_double_fingerprint": double_record["input_fingerprint"],
        "original_fingerprint": original["input_fingerprint"],
        "original_parameters": original_pars,
        "extension_parameters": new_pars,
        "source_checkpoint_iteration": SOURCE_ITERATION,
        "source_checkpoint_name": str(checkpoint),
        "source_checkpoint_size": checkpoint.stat().st_size,
        "flat_p_zmax": NEW_P_ZMAX,
        "original_profile_name": case.profile_name,
        "diagnostics": "extension files only; original diagnostics remain in source run",
    }


def inspect_project(args, require_flat=True):
    project = args.project.expanduser().resolve()
    source = (
        (args.source_run or project / "runs" / ORIGINAL_RUN_NAME).expanduser().resolve()
    )
    output = (args.output_run or project / "runs" / NEW_RUN_NAME).expanduser().resolve()
    flat_input = (
        (
            args.flat_input
            or project / "runs" / "restricted_100um_flat_pre_k_1mm_run" / "run_input.py"
        )
        .expanduser()
        .resolve()
    )
    double_run = (
        (args.double_run or project / "runs" / "second_injection_175_205um_run")
        .expanduser()
        .resolve()
    )
    must(
        source != output
        and source not in output.parents
        and output not in source.parents,
        "Source and output paths must be separate nonnested directories.",
    )
    must(
        double_run != output
        and double_run not in output.parents
        and output not in double_run.parents,
        "Double-injection reference and output paths must be separate nonnested directories.",
    )
    must(
        flat_input.parent != output
        and flat_input.parent not in output.parents
        and output not in flat_input.parent.parents,
        "Source and output paths must be separate nonnested directories.",
    )
    must(source.is_dir(), f"Original restricted run directory not found: {source}")
    must(not output.is_symlink(), "Output directory must not be a symlink.")
    case, original = source_context(project, source)
    checkpoint = exact_checkpoint(source / "checkpoints", SOURCE_ITERATION)
    if require_flat:
        flat_check(project, flat_input)
    _, double_record = double_check(double_run, case)
    old_pars, new_pars = extended_settings(case)
    payload = stable_manifest_payload(
        project,
        source,
        output,
        flat_input,
        double_run,
        double_record,
        case,
        original,
        old_pars,
        new_pars,
        checkpoint,
    )
    manifest_path = output / "extension_manifest.json"
    if output.exists():
        must(output.is_dir(), "Output path exists but is not a directory.")
        if any(output.iterdir()):
            must(
                manifest_path.is_file(),
                f"Refusing occupied unrecognised output directory: {output}",
            )
            existing = json.loads(manifest_path.read_text())
            # Ignore status/last_restart metadata only, keep all other setup strictly fixed
            existing = {
                k: v
                for k, v in existing.items()
                if k
                not in (
                    "status",
                    "last_restart",
                    "completed_iteration",
                    "simulation_time_s",
                )
            }
            must(
                existing == payload,
                "Existing output manifest has changed; refusing overwrite.",
            )
    return project, source, output, flat_input, case, original, checkpoint, payload


def print_plan(source, output, checkpoint, case, flat):
    print("\nPLAN: 1mm extension of the ORIGINAL restricted run")
    print("  Original (READ ONLY):", source)
    print("  Exact checkpoint:", checkpoint)
    print("  Output (SEPARATE):", output)
    print("  Flat pre-K reference input:", flat)
    print(
        "  Matched comparator: executed ORIGINAL double-injection run (checked against archive)"
    )
    print(
        f"  Restart: iteration {SOURCE_ITERATION} at {SOURCE_ITERATION * case.dt * 1e12:.6f} ps"
    )
    print(
        f"  Target: iteration {TARGET_STEPS} at {TARGET_STEPS * case.dt * 1e12:.6f} ps"
    )
    print(
        f"  Plasma end: {case.p_zmax * 1e6:.0f} um; window travel: {case.window_travel * 1e6:.0f} um"
    )
    print(
        f"  Window front at endpoint (nominal): {(case.zmax + case.window_travel) * 1e6:.0f} um"
    )
    print("  Additional steps from source:", TARGET_STEPS - SOURCE_ITERATION)
    print(
        "  Grid, solver, Nm, particle sampling, laser and restricted density profiles: UNCHANGED"
    )
    print("  Four species in original order; no second nitrogen species is introduced.")
    print(
        "  Writes ONLY to new extension directory; never modifies the original checkpoint."
    )


def create_simulation(case, checkpoint_root, checkpoint_iteration, output):
    """Same species and diagnostic initialization as archived original run input."""
    from fbpic.main import Simulation
    from fbpic.openpmd_diag import set_periodic_checkpoint, restart_from_checkpoint
    from fbpic.utils.random_seed import set_random_seed
    from scipy.constants import e, m_e, m_p

    set_random_seed(case.random_seed)
    sim = Simulation(
        case.Nz,
        case.zmax,
        case.Nr,
        case.rmax,
        case.Nm,
        case.dt,
        zmin=case.zmin,
        n_order=case.n_order,
        use_cuda=case.use_cuda,
        boundaries=case.boundaries,
    )
    must(sim.comm.size == 1, "Only a single CPU process is supported.")
    loading = dict(
        p_zmin=case.p_zmin,
        p_zmax=case.p_zmax,
        p_rmax=case.p_rmax,
        p_nz=case.p_nz,
        p_nr=case.p_nr,
        p_nt=case.p_nt,
    )
    he = sim.add_new_species(
        q=e, m=4 * m_p, n=case.n_He, dens_func=case.helium_profile, **loading
    )
    ni = sim.add_new_species(
        q=5 * e, m=14 * m_p, n=case.n_N, dens_func=case.nitrogen_profile, **loading
    )
    el = sim.add_new_species(
        q=-e,
        m=m_e,
        n=case.n_He + 5 * case.n_N,
        dens_func=case.electron_profile,
        **loading,
    )
    n1e = sim.add_new_species(q=-e, m=m_e, continuous_injection=False)
    he.make_ionizable("He", target_species=el, level_start=case.helium_level_start)
    ni.make_ionizable("N", target_species=n1e, level_start=case.nitrogen_level_start)
    must(len(sim.ptcl) == SPECIES_COUNT, "Unexpected number of species")
    case.correct_restart_counter()
    print(
        f"Restoring *exact* iteration {checkpoint_iteration} from READ-ONLY {checkpoint_root}",
        flush=True,
    )
    restart_from_checkpoint(
        sim, iteration=checkpoint_iteration, checkpoint_dir=str(checkpoint_root)
    )
    must(int(sim.iteration) == checkpoint_iteration, "Restored unexpected iteration")
    sim.set_moving_window(v=case.v_window)
    case.configure_diagnostics(sim, el, n1e, output)
    set_periodic_checkpoint(
        sim, case.checkpoint_period, checkpoint_dir=str(output / "checkpoints")
    )
    return sim


def save_manifest(path, payload, **updates):
    data = dict(payload)
    data.update(updates)
    path.write_text(json.dumps(data, indent=2, sort_keys=True, default=float) + "\n")


def run(args, smoke=False):
    # First check everything in read-only mode before creating any files.
    project, source, output, flat, case, original, checkpoint, payload = (
        inspect_project(args)
    )
    if smoke:
        output = output.with_name(output.name + "_smoke")
        must(
            not output.exists() or not any(output.iterdir()),
            f"Smoke output already exists: {output}; use a fresh --output-run path.",
        )
        payload = dict(
            payload,
            output_run=str(output),
            kind="FBPIC_restricted_1mm_control_smoke_v1",
        )
    print_plan(source, output, checkpoint, case, flat)
    case.check_software()
    must(
        os.environ.get("NUMBA_NUM_THREADS") == "10",
        "Use NUMBA_NUM_THREADS=10 as in the original run.",
    )
    # A simple lock prevents concurrent writes to the same target.
    import fcntl

    lock_path = output.parent / f".{output.name}.lock"
    output.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a") as lockfile:
        try:
            fcntl.flock(lockfile, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Another process is using this output directory.")
        # Revalidate now that we have a lock, except smoke output handled separately.
        if not smoke:
            project, source, output, flat, case, original, checkpoint, payload = (
                inspect_project(args)
            )
        existing_manifest = output / "extension_manifest.json"
        if existing_manifest.is_file() and not smoke:
            finished = json.loads(existing_manifest.read_text())
            if (
                finished.get("status") == "complete"
                and int(finished.get("completed_iteration", -1)) == TARGET_STEPS
            ):
                print(
                    f"Already complete at iteration {TARGET_STEPS}; no simulation files changed."
                )
                return
        own_iteration = None if smoke else newest_own_checkpoint(output)
        if existing_manifest.is_file() and own_iteration is None:
            raise RuntimeError(
                "Existing extension has no later checkpoint. Refusing to overwrite partial diagnostics; choose a new output directory or archive the incomplete output first."
            )
        if (
            output.exists()
            and any(output.iterdir())
            and not existing_manifest.is_file()
        ):
            raise RuntimeError(
                "Output directory contains unrecognised files. Refusing to overwrite."
            )
        if own_iteration is not None:
            own_checkpoint = exact_checkpoint(output / "checkpoints", own_iteration)
            start_iteration = own_iteration
            checkpoint_root = output / "checkpoints"
            print("Resuming from extension checkpoint:", own_checkpoint)
        else:
            start_iteration = SOURCE_ITERATION
            checkpoint_root = source / "checkpoints"
        output.mkdir(parents=True, exist_ok=True)
        if not existing_manifest.exists():
            save_manifest(
                existing_manifest,
                payload,
                status="starting",
                last_restart=start_iteration,
            )
            # Save an explicit record of the prescribed profile in the new domain.
            import numpy as np

            cols = case.density_columns(np.linspace(0, case.p_zmax, 2401))
            np.savetxt(
                output / "prescribed_density_profile.csv",
                cols,
                delimiter=",",
                comments="",
                header="z_um,helium_nuclei_m-3,nitrogen_nuclei_m-3,initial_free_electrons_m-3,fully_stripped_reference_electrons_m-3",
            )
            # Archive the exact provenance of the calculation in the NEW folder.
            shutil.copy2(
                source / "run_input.py", output / "original_restricted_run_input.py"
            )
            for name in ("ionization_baseline_reference.json",):
                shutil.copy2(source / name, output / name)
            shutil.copy2(flat, output / "flat_preK_1mm_input.py")
            shutil.copy2(
                payload["original_double_run"] + "/run_config.json",
                output / "original_double_run_config.json",
            )
            shutil.copy2(Path(__file__), output / "extension_launcher.py")
        sim = create_simulation(case, checkpoint_root, start_iteration, output)
        remaining = (
            min(50, TARGET_STEPS - start_iteration)
            if smoke
            else TARGET_STEPS - start_iteration
        )
        print(
            f"Starting from {sim.iteration}; executing {remaining} steps.", flush=True
        )
        save_manifest(
            existing_manifest, payload, status="running", last_restart=start_iteration
        )
        if remaining > 0:
            sim.step(remaining)
        final = int(sim.iteration)
        save_manifest(
            existing_manifest,
            payload,
            status="smoke_complete" if smoke else "complete",
            last_restart=start_iteration,
            completed_iteration=final,
            simulation_time_s=float(sim.time),
        )
        print(f"Finished at iteration {final}. Output: {output}", flush=True)
        if smoke:
            print(
                "SMOKE TEST ONLY. Check startup diagnostics; normal extension output is still untouched."
            )


def overlap_report(args):
    """Compare independent original/restart snapshots (particles and mode-resolved E_z)."""
    import h5py
    import numpy as np
    from scipy.constants import e, m_e, c
    from openpmd_viewer import OpenPMDTimeSeries

    project, src, dst, flat, case, orig, checkpoint, payload = inspect_project(args)
    orig_d = src / "diags" / "hdf5"
    new_d = dst / "diags" / "hdf5"
    must(
        orig_d.is_dir() and new_d.is_dir(),
        "Both original and extension particle/field diagnostics must exist.",
    )
    a = OpenPMDTimeSeries(str(orig_d))
    b = OpenPMDTimeSeries(str(new_d))
    ec = m_e * c * c / e / 1e6

    def pop(ts, it):
        w, ux, uy, uz = ts.get_particle(
            ["w", "ux", "uy", "uz"], species="nitrogen_electrons", iteration=it
        )
        w = np.asarray(w)
        ux = np.asarray(ux)
        uy = np.asarray(uy)
        uz = np.asarray(uz)
        k = (np.sqrt(1 + ux**2 + uy**2 + uz**2) - 1) * ec
        use = (uz >= 1) & (k >= 20)
        q = float(e * np.sum(w[use]) * 1e12)
        mu = float(np.average(k[use], weights=w[use])) if np.any(use) else float("nan")
        return q, mu

    def field_norm(it):
        paths = [folder / f"data{it:08d}.h5" for folder in (orig_d, new_d)]
        must(
            all(p.is_file() for p in paths),
            f"Missing field record for iteration {it}: {paths}",
        )
        with h5py.File(paths[0], "r") as fa, h5py.File(paths[1], "r") as fb:
            key = f"data/{it}/fields/E/z"
            must(
                key in fa and key in fb, f"Missing mode-resolved E_z at iteration {it}"
            )
            xa = np.asarray(fa[key], dtype=np.float64)
            xb = np.asarray(fb[key], dtype=np.float64)
            must(xa.shape == xb.shape, "Original and restarted E_z shapes differ.")
            scale = float(np.linalg.norm(xa.ravel()))
            return float(np.linalg.norm((xb - xa).ravel()) / max(scale, 1e-30))

    rows = []
    print(
        "\nRestart overlap validation: N1 forward K>=20 MeV (not a bucket or leading cut)"
    )
    print(
        "                      original Q     resumed Q     orig mean K     resumed K    rel E_z L2"
    )
    for it in (10050, 10400, 10750):
        if it not in a.iterations or it not in b.iterations:
            print(f"  iteration {it}: not present in both outputs; skipped")
            continue
        qa, ma = pop(a, it)
        qb, mb = pop(b, it)
        field = field_norm(it)
        row = {
            "iteration": it,
            "original_charge_pC": qa,
            "extended_charge_pC": qb,
            "original_mean_K_MeV": ma,
            "extended_mean_K_MeV": mb,
            "relative_Ez_L2_difference": field,
            "relative_charge_percent": (qb / qa - 1) * 100 if qa > 0 else float("nan"),
        }
        rows.append(row)
        print(
            f"  {it:5d}             {qa:10.4f}     {qb:10.4f}       {ma:10.4f}      {mb:10.4f}      {field:.4e}"
        )
    must(rows, "No overlapping post-restart snapshots found (10050,10400,10750).")
    path = dst / "restart_overlap_report.csv"
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("Saved comparison:", path)
    print("These checks quantify restart continuity; they do not establish exact")
    print("particle-level identity or prove beam-loading effects. Inspect bunch")
    print("selections and fields before interpreting the 1mm comparison.")


def self_test():
    import tempfile
    import h5py

    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        folder = root / "checkpoints" / "proc0" / "hdf5"
        folder.mkdir(parents=True)
        cp = folder / f"data{SOURCE_ITERATION:08d}.h5"
        with h5py.File(cp, "w") as h:
            p = h.create_group("data").create_group(str(SOURCE_ITERATION))
            fields = p.create_group("fields")
            for field_name in ("E", "B"):
                fg = fields.create_group(field_name)
                for component in ("r", "t", "z"):
                    fg.create_dataset(component, shape=(3, 2, 4), dtype="f8")
            particles = p.create_group("particles")
            for i in range(SPECIES_COUNT):
                particles.create_group("species " + str(i))
        must(
            exact_checkpoint(root / "checkpoints", SOURCE_ITERATION) == cp,
            "Exact checkpoint test failed.",
        )
        try:
            exact_checkpoint(root / "checkpoints", SOURCE_ITERATION + 1)
        except RuntimeError:
            pass
        else:
            raise AssertionError("Nonexistent checkpoint erroneously accepted.")
        # The original restricted checkpoint must have exactly four species.
        with h5py.File(cp, "a") as h:
            h[f"data/{SOURCE_ITERATION}/particles"].create_group("species 4")
        try:
            exact_checkpoint(root / "checkpoints", SOURCE_ITERATION)
        except RuntimeError as e:
            must("expected exactly" in str(e), "Incorrect extra-species failure")
        else:
            raise AssertionError("Wrong number of species erroneously accepted.")
        with h5py.File(cp, "a") as h:
            del h[f"data/{SOURCE_ITERATION}/particles/species 4"]
        # A real checkpoint without fields must be rejected.
        with h5py.File(cp, "a") as h:
            del h[f"data/{SOURCE_ITERATION}/fields/E/r"]
        try:
            exact_checkpoint(root / "checkpoints", SOURCE_ITERATION)
        except RuntimeError as e:
            must("missing E/r" in str(e), "Incorrect field-failure diagnostic")
        else:
            raise AssertionError("Missing E/r field erroneously accepted.")
        must(newest_own_checkpoint(root) is None, "Spurious own checkpoint detected")
    print(
        "Self-test passed: FBPIC /fields/E,B components, padded checkpoint, four species, incomplete field rejection and output detection."
    )
    print(
        "Note: FBPIC runtime restart is not tested by --self-test; use --smoke-test after --dry-run."
    )


def project_root():
    for parent in Path(__file__).resolve().parents:
        if (parent / "runs").is_dir() and (parent / "simulation").is_dir():
            return parent
    return Path.home() / "fbpic-projects/nitrogen-ionization"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project", type=Path, default=project_root())
    p.add_argument(
        "--source-run",
        type=Path,
        default=None,
        help="Original completed restricted run (read-only).",
    )
    p.add_argument(
        "--output-run",
        type=Path,
        default=None,
        help="New, dedicated 1mm extension directory.",
    )
    p.add_argument(
        "--flat-input",
        type=Path,
        default=None,
        help="Saved input for the flat pre-K 1 mm run.",
    )
    p.add_argument(
        "--double-run",
        type=Path,
        default=None,
        help="Completed original double-injection run for matching comparison (read-only).",
    )
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-test", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument(
        "--smoke-test",
        action="store_true",
        help="Only 50 steps from 10000, in a distinct _smoke directory.",
    )
    mode.add_argument(
        "--run",
        action="store_true",
        help="Continue to 20000, or resume later extension checkpoint.",
    )
    mode.add_argument(
        "--overlap-report",
        action="store_true",
        help="Compare overlapping saved particle stats after run.",
    )
    args = p.parse_args()
    try:
        for k in ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "MV2_COMM_WORLD_SIZE"):
            must(
                int(os.environ.get(k, "1")) == 1,
                "Do not run via mpirun/multiple processes.",
            )
        if args.self_test:
            self_test()
            return 0
        if args.dry_run:
            project, source, output, flat, case, rec, cp, payload = inspect_project(
                args
            )
            print_plan(source, output, cp, case, flat)
            print("DRY RUN PASSED: no simulation files were created or modified.")
            return 0
        if args.overlap_report:
            overlap_report(args)
            return 0
        run(args, smoke=args.smoke_test)
        return 0
    except (
        ValueError,
        RuntimeError,
        AssertionError,
        FileNotFoundError,
        ImportError,
        KeyError,
        OSError,
    ) as e:
        print(f"EXTENSION CHECK FAILED: {e}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
