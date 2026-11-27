"""Synthetic three-case checkpoint join, detector and plot integration tests."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import json, sys
import numpy as np
from . import tests, tests_complete
from .core import fields, laser as laser_core, separatrix
from .three_runs import ControlRun, FlatRun, crosscheck
from .joined import ExtendedRun
from .three_figures import (
    curves,
    laser,
    wake,
    spectra_phase,
    selection_audit,
    fband,
    field_charge,
    injection,
    frozen_separatrices,
    fixed_id,
    overlap,
)
from . import three_figures
from .three_figures import prescribed_density_table


def write_dummy_archived_source(folder, params, fp):

    # synthetic exact-source/record agreement without requiring real FBPIC or the user's HDF5
    source = (
        f"import json, numpy as np\n"
        f"PARAMETERS = json.loads({json.dumps(json.dumps(params))})\n"
        "def parameters():return PARAMETERS\n"
        f"def code_fingerprint():return {fp!r}\n"
        "def density_columns(z):\n"
        "    h=np.ones_like(z)*2e24\n"
        "    n=np.where(z<=1.1e-4,1e24,0.)\n"
        f'    if {params.get("profile_name")=="N100_T10_He_compensated_full_density"}:\n'
        "        return np.column_stack((z*1e6,h,n,h+5*n,2*h+7*n))\n"
        f'    return np.column_stack((z*1e6,h,n,{"np.zeros_like(z)," if "n_N_second" in params else ""}h+5*n,2*h+5*n,2*h+7*n))\n'
    )
    (folder / "run_input.py").write_text(source)


def make_three(root):
    old_double, new_double = tests.make_project(root)
    cfg = json.loads((old_double / "run_config.json").read_text())["parameters"]
    old_control = root / "restricted_old"
    new_control = root / "restricted_ext"
    flat = root / "flat"
    for p in (old_control, new_control, flat):
        p.mkdir()
    ctrl_old = {
        k: v for k, v in cfg.items() if k not in ("n_N_second", "second_start", "second_end")
    }
    ctrl_old["profile_name"] = "N100_T10_He_compensated_full_density"
    ctrl_new = dict(ctrl_old, p_zmax=0.0012, window_travel=0.001, N_step=20000, last_snapshot=19950)
    (old_control / "run_config.json").write_text(
        json.dumps(
            dict(
                parameters=ctrl_old, completed_iteration=10800, input_fingerprint="restricted_test"
            )
        )
    )
    (new_control / "extension_manifest.json").write_text(
        json.dumps(
            dict(
                kind="FBPIC_restricted_1mm_matched_control_v1",
                status="complete",
                completed_iteration=20000,
                source_run=str(old_control),
                output_run=str(new_control),
                original_parameters=ctrl_old,
                original_fingerprint="restricted_test",
                extension_parameters=ctrl_new,
                source_checkpoint_iteration=10000,
            )
        )
    )
    flat_cfg = dict(
        ctrl_new, profile_name="N100_T10_He_compensated_pre_K_density", n_He_accelerator=4.5e24
    )
    (flat / "run_config.json").write_text(
        json.dumps(
            dict(parameters=flat_cfg, completed_iteration=20000, input_fingerprint="flat_test")
        )
    )
    for folder, cfg, its in [
        (old_control, ctrl_old, range(0, 10800, 50)),
        (new_control, ctrl_new, range(10000, 20000, 50)),
        (flat, flat_cfg, range(0, 20000, 50)),
    ]:
        tests.write_file(folder / "diags/hdf5/data.h5", its, cfg, particles_present=True)
        hist = (
            list(range(0, 10800, 200)) + [10750]
            if folder == old_control
            else (
                list(range(10000, 20000, 200)) + [19950]
                if folder == new_control
                else list(range(0, 20000, 200)) + [19950]
            )
        )
        tests.write_file(
            folder / "particle_history/hdf5/data.h5", hist, cfg, particles_present=True
        )
    # The original base fixture leaves unfiltered histories empty; make them realistic
    # for the three-run first-observation and cohort integration tests.
    double_old = json.loads((old_double / "run_config.json").read_text())["parameters"]
    double_new = json.loads((new_double / "extension_manifest.json").read_text())[
        "extension_parameters"
    ]
    tests.write_file(
        old_double / "particle_history/hdf5/data.h5",
        list(range(0, 10800, 200)) + [10750],
        double_old,
        particles_present=True,
    )
    tests.write_file(
        new_double / "particle_history/hdf5/data.h5",
        list(range(10000, 20000, 200)) + [19950],
        double_new,
        particles_present=True,
    )
    write_dummy_archived_source(old_double, double_old, "test_fingerprint")
    write_dummy_archived_source(old_control, ctrl_old, "restricted_test")
    write_dummy_archived_source(flat, flat_cfg, "flat_test")
    return old_double, new_double, old_control, new_control, flat


def run_tests():
    from .core.band import self_test as band_test

    band_test()
    # Regression for the real, original restricted source, which returns 5 columns.
    z = np.array([0.0, 100.0, 110.0, 200.0])
    he = np.array([2.0, 2.0, 4.5, 4.5]) * 1e24
    n = np.array([1.0, 1.0, 0.0, 0.0]) * 1e24
    restricted = np.column_stack((z, he, n, he + 5 * n, 2 * he + 7 * n))
    t = prescribed_density_table(restricted, is_double=False)
    assert len(t) == 4 and np.allclose(t.preK_reference_electrons_m3, 2 * he + 5 * n)
    assert not t.second_N_nuclei_m3.any()
    flat = np.column_stack((z, he, n, he + 5 * n, 2 * he + 5 * n, 2 * he + 7 * n))
    assert len(prescribed_density_table(flat, is_double=False)) == 4
    n2 = np.array([0.0, 0.0, 0.2, 0.2]) * 1e24
    double = np.column_stack(
        (z, he, n, n2, he + 5 * (n + n2), 2 * he + 5 * (n + n2), 2 * he + 7 * (n + n2))
    )
    assert len(prescribed_density_table(double, is_double=True)) == 4
    try:
        prescribed_density_table(restricted, is_double=True)
    except ValueError:
        pass
    else:
        raise AssertionError(
            "5-column restricted profile must never be accepted as double injection"
        )
    with TemporaryDirectory(prefix="three_1mm_synthetic_") as t:
        root = Path(t)
        paths = make_three(root)
        runs = (ExtendedRun(*paths[:2], 200), ControlRun(*paths[2:4], 200), FlatRun(paths[4], 200))
        assert crosscheck(runs)
        for r in runs:
            assert len(r.index) == 400 and len(r.history_index) == 101, (
                r.label,
                len(r.index),
                len(r.history_index),
            )
        assert runs[0].index[10000][0].is_relative_to(paths[1])
        assert runs[1].index[10000][0].is_relative_to(paths[3])
        assert runs[2].index[10000][0].is_relative_to(paths[4])
        # No double species may leak into control N2 analysis.
        assert not runs[1].is_double and not runs[2].is_double
        # Need all decisive stages, but not the expensive full 400-stage laser integration.
        selected = (0, 2000, 6000, 10750, 14000, 18000, 19950)
        for r in runs:
            r.chosen = list(selected)

        class FakeSeries:
            def __init__(self, *args, **kwargs):
                pass

        with patch.dict(
            sys.modules, {"openpmd_viewer": SimpleNamespace(OpenPMDTimeSeries=FakeSeries)}
        ), patch.object(fields, "read_frame", side_effect=tests_complete.fake_frame), patch.object(
            laser_core, "laser_measure", side_effect=tests_complete.fake_laser
        ):
            for r in runs:
                r.scan(collect_context=True)
            out = root / "rendered"
            out.mkdir()
            three_figures.PLOT_STAGES = (19950,)
            three_figures.STAGES = (19950,)
            print("test curves", flush=True)
            curves(runs, out / "03_electrons/02_Leading_evolution")
            print("test laser", flush=True)
            laser(runs, out / "02_laser")
            print("test wake", flush=True)
            wake(runs, out / "01_wake")
            print("test selection", flush=True)
            selection_audit(runs, out / "03_electrons/01_Leading_selection")
            print("test spectra", flush=True)
            spectra_phase(runs, out / "03_electrons/03_Spectra_and_phase")
            print("test fband", flush=True)
            fband(runs, out / "06_F_band")
            print("test field_charge", flush=True)
            field_charge(runs, out / "07_Field_and_charge")
            print("test injection", flush=True)
            injection(runs, out / "04_injection", with_history=True, with_cohort=True)
            print("test separatrix", flush=True)
            with patch.object(
                separatrix, "contours", return_value=({}, "Unresolved in synthetic test")
            ):
                frozen_separatrices(runs, out / "05_separatrix")
            print("test fixed_id", flush=True)
            fixed_id(runs, out / "08_peak_electron", sample_step=200)
            print("test overlap", flush=True)
            overlap(runs, out / "00_Restart_validation")
        for folder in (
            "00_Restart_validation",
            "01_wake",
            "02_laser",
            "03_electrons",
            "04_injection",
            "05_separatrix",
            "06_F_band",
            "07_Field_and_charge",
            "08_peak_electron",
        ):
            assert (out / folder).exists(), folder
        assert (out / "03_electrons/03_Spectra_and_phase/01_Spectra_K20_three_runs.png").is_file()
        assert (out / "03_electrons/01_Leading_selection/02_Charge_gap_19950.png").is_file()
        assert (out / "07_Field_and_charge/01_Field_and_charge_19950.png").is_file()
        assert not any(
            "first_bucket" in f.name.lower() for f in (out / "03_electrons").rglob("*.png")
        )
        n = len(list(out.rglob("*.png")))
        print(
            f"THREE-RUN SYNTHETIC INTEGRATION PASSED: {n} PNGs, all 00–08 sections, "
            "checkpoint joins, distinct 4 electron populations, no bucket-selected electron metrics.",
            flush=True,
        )
