"""Synthetic integration tests for the focused source/extension reader and figures."""

from tempfile import TemporaryDirectory
from pathlib import Path
import json
import sys
from types import SimpleNamespace
from unittest.mock import patch
import h5py
import numpy as np

from . import reader
from .core import bunch, band, fields
from .joined import ExtendedRun, cadence_check
from . import figures, tracking


def write_particle_record(groups, name, iteration, k):
    n = 90
    g = groups.create_group(name)
    ids = np.arange(101, 101 + n, dtype=np.uint64)
    g.create_dataset("id", data=ids)
    g.create_dataset("weighting", data=np.full(n, 1e7))
    pos = g.create_group("position")
    mom = g.create_group("momentum")
    from scipy.constants import c, m_e

    for axis in "xyz":
        if axis == "z":
            x = (-5.65 + 0.30 * np.linspace(-1, 1, n) + 0.12 * k + iteration * 0.05) * 1e-6
            moment = np.full(n, (320 - 35 * k) * m_e * c)
        else:
            x = np.zeros(n)
            moment = np.zeros(n)
        pos.create_dataset(axis, data=x)
        mom.create_dataset(axis, data=moment)
    g.create_group("E").create_dataset("z", data=np.full(n, -5.2e10))


def write_file(path, iterations, cfg, *, particles_present):
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as h:
        for it in iterations:
            g = h.create_group(f"data/{it}")
            g.attrs["time"] = it * cfg["dt"]
            g.attrs["timeUnitSI"] = 1.0
            if particles_present:
                pg = g.create_group("particles")
                write_particle_record(pg, reader.SOURCE_NAMES[0], it, 0)
                write_particle_record(pg, reader.SOURCE_NAMES[1], it, 1)


def make_project(root):
    a = root / "old"
    b = root / "new"
    a.mkdir()
    b.mkdir()
    cfg = dict(
        Nz=1200,
        Nr=100,
        Nm=2,
        dt=50e-9 / 299792458.0,
        zmin=-30e-6,
        zmax=30e-6,
        rmax=40e-6,
        p_nz=2,
        p_nr=2,
        p_nt=8,
        p_rmax=38e-6,
        a0=4.0,
        w0=5e-6,
        tau=16e-15,
        z0=-5e-6,
        z_foc=20e-6,
        lambda0=0.8e-6,
        theta_pol=0.0,
        p_zmin=0.0,
        n_order=-1,
        v_window=299792458.0,
        diag_period=50,
        history_period=200,
        nitrogen_full_end=100e-6,
        nitrogen_taper_length=10e-6,
        n_He=2e24,
        n_N=1e24,
        n_He_accelerator=5.5e24,
        nitrogen_level_start=5,
        helium_level_start=1,
        ramp_length=20e-6,
        boundaries={"z": "open", "r": "open"},
        profile_name=reader.DOUBLE_PROFILE,
        second_start=175e-6,
        second_end=205e-6,
        n_N_second=0.2e24,
    )
    old = dict(cfg, p_zmax=0.001, window_travel=0.00054, N_step=10800, last_snapshot=10750)
    new = dict(old, p_zmax=0.0012, window_travel=0.001, N_step=20000, last_snapshot=19950)
    (a / "run_config.json").write_text(
        json.dumps(
            dict(parameters=old, completed_iteration=10800, input_fingerprint="test_fingerprint")
        )
    )
    (b / "extension_manifest.json").write_text(
        json.dumps(
            dict(
                kind="FBPIC_second_injection_1mm_checkpoint_extension_v1",
                status="complete",
                completed_iteration=20000,
                source_run=str(a),
                source_checkpoint_iteration=10000,
                original_parameters=old,
                original_fingerprint="test_fingerprint",
                extension_parameters=new,
            )
        )
    )
    write_file(a / "diags/hdf5/data.h5", range(0, 10800, 50), old, particles_present=True)
    write_file(b / "diags/hdf5/data.h5", range(10000, 20000, 50), new, particles_present=True)
    write_file(
        a / "particle_history/hdf5/data.h5",
        list(range(0, 10800, 200)) + [10750],
        old,
        particles_present=False,
    )
    write_file(
        b / "particle_history/hdf5/data.h5",
        list(range(10000, 20000, 200)) + [19950],
        new,
        particles_present=False,
    )
    return a, b


def fake_frame(series, it, cfg, save_maps=False):
    xi = np.linspace(-20, 15, 351)
    r = np.linspace(-12, 12, 49)
    ez = 130 * np.sin((xi + 9) / 2.5)
    return fields.Frame(
        it,
        it * cfg["dt"] * 1e12,
        it * 0.05,
        xi,
        r,
        None,
        None,
        ez,
        np.exp(-xi * xi / 5),
        9e24,
        0.997,
        None,
        "unused",
        False,
    )


def run_tests():
    band.self_test()
    x = np.r_[np.linspace(-15, -13, 500), np.linspace(-5.85, -5.25, 300)]
    core = bunch.charge_gap(x, np.ones(x.shape), -20, 0)
    assert core.resolved and core.low > -13 and core.low < -5.85 and core.high > -5.25
    assert not bunch.charge_gap(np.linspace(-20, 0, 1000), np.ones(1000), -20, 0).resolved
    with TemporaryDirectory() as temp:
        root = Path(temp)
        a, b = make_project(root)
        run = ExtendedRun(a, b, 200)
        assert len(run.index) == 400 and len(run.history_index) == 101
        assert run.index[9950][0].is_relative_to(a)
        assert run.index[10000][0].is_relative_to(b)
        assert len(set(run.original_index) & set(run.extension_index)) == 16
        try:
            cadence_check({0: None, 50: None}, 0, 100, 50, "missing")
        except ValueError:
            pass
        else:
            raise AssertionError("Missing diagnostic iteration was accepted")
        from . import analyse

        analyse.safe_output(root / "figures", [a, b])
        try:
            analyse.safe_output(a / "bad", [a, b])
        except ValueError:
            pass
        else:
            raise AssertionError("Writing into original simulation was accepted")

        class FakeSeries:
            def __init__(self, *args, **kwargs):
                pass

        fake_modules = {"openpmd_viewer": SimpleNamespace(OpenPMDTimeSeries=FakeSeries)}
        chosen = [0, *reader.STAGES]
        run.chosen = sorted(set(chosen))
        with patch.dict(sys.modules, fake_modules), patch.object(
            fields, "read_frame", side_effect=fake_frame
        ):
            run.scan()
            assert run.snapshots.bunch_status.eq("resolved").all()
            assert not run.beam.scope.str.contains("bucket|forward").any()
            assert set(run.band.scope) == {"leading"}
            assert not run.beam["energy_min_MeV"].isna().any()
            assert run.scope("N1", "leading", 20).charge_pC.gt(0).all()
            assert run.scope("N2", "leading", 20).charge_pC.gt(0).all()
            out = root / "figures"
            out.mkdir()
            figures.audit(run, out / "01_Leading_selection")
            figures.evolution(run, out / "02_N1_vs_N2_evolution")
            figures.plot_spectra(run, out / "03_Spectra_and_phase")
            figures.plot_phase(run, out / "03_Spectra_and_phase")
            figures.field_vs_charge(run, out / "04_Leading_field_and_charge")
            figures.cut_sensitivity(run, out / "01_Leading_selection")
            tracking.track(run, out / "05_Fixed_ID_tracking")
            tracking.overlap_report(run, out / "00_Restart_validation")
        plots = list(out.rglob("*.png"))
        assert len(plots) >= 25, len(plots)
        assert not any(
            "bucket" in p.name.lower() or "separatrix" in p.name.lower() or "wake" in p.name.lower()
            for p in plots
        )
        assert (out / "05_Fixed_ID_tracking/fixed_id_trajectories.csv").is_file()
        assert (out / "00_Restart_validation/overlap_differences.csv").is_file()
        print(
            f"Focused synthetic integration test passed: {len(plots)} figures, joined checkpoint, both species, "
            "no bucket/wake/separatrix figures, fixed IDs, and overlap report.",
            flush=True,
        )
