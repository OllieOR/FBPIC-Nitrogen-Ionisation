"""Self-contained synthetic tests of the two 1 mm runs and every comparison section."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import hashlib, json, sys
from . import tests, tests_complete, compare_figures
from .core import fields, laser as laser_core, separatrix
from .joined import ExtendedRun
from .fresh import FreshRun, FRESH_PROFILE
from .compare_analysis import verify_pair
from .compare_figures import (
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


def archived_source(path, config, fingerprint):
    if fingerprint == "SHA256_SOURCE_PLUS_REFERENCE":
        fcode = (
            "def code_fingerprint():\n"
            "    from pathlib import Path\n"
            "    import hashlib\n"
            "    p=Path(__file__)\n"
            "    return hashlib.sha256(p.read_bytes()+p.with_name('original_double_reference.json').read_bytes()).hexdigest()\n"
        )
    else:
        fcode = f"def code_fingerprint():return {fingerprint!r}\n"
    source = (
        "import json,numpy as np\n"
        + f"PARAMS=json.loads({json.dumps(json.dumps(config))})\n"
        + "def parameters():return PARAMS\n"
        + fcode
        + "def density_columns(z):\n"
        + "    helium=np.ones_like(z)*PARAMS['n_He']\n"
        + "    n1=np.where(z<1.1e-4,PARAMS['n_N'],0.)\n"
        + "    n2=np.where((z>=1.75e-4)&(z<=2.05e-4),PARAMS['n_N_second'],0.)\n"
        + "    ne0=helium+5*(n1+n2)\n"
        + "    pre=2*helium+5*(n1+n2)\n"
        + "    full=2*helium+7*(n1+n2)\n"
        + "    return np.column_stack((z*1e6,helium,n1,n2,ne0,pre,full))\n"
    )
    (path / "run_input.py").write_text(source)


def make_two(root):
    old, ext = tests.make_project(root)
    ref = json.loads((old / "run_config.json").read_text())
    cfg_old = ref["parameters"]
    cfg_ext = json.loads((ext / "extension_manifest.json").read_text())["extension_parameters"]
    # Synthetic realistic unfiltered ID histories, as opposed to empty history data.
    tests.write_file(
        old / "particle_history/hdf5/data.h5",
        list(range(0, 10800, 200)) + [10750],
        cfg_old,
        particles_present=True,
    )
    tests.write_file(
        ext / "particle_history/hdf5/data.h5",
        list(range(10000, 20000, 200)) + [19950],
        cfg_ext,
        particles_present=True,
    )
    archived_source(old, cfg_old, "test_fingerprint")
    fresh = root / "fresh5"
    fresh.mkdir()
    cfg = dict(
        cfg_ext,
        profile_name=FRESH_PROFILE,
        n_N=11e24 * 0.05 / 1.3,
        n_He=(11e24 - 7 * (11e24 * 0.05 / 1.3)) / 2,
    )
    ref_file = fresh / "original_double_reference.json"
    ref_file.write_text(json.dumps({"parameters": cfg_old}))
    archived_source(fresh, cfg, "SHA256_SOURCE_PLUS_REFERENCE")
    fph = hashlib.sha256((fresh / "run_input.py").read_bytes() + ref_file.read_bytes()).hexdigest()
    (fresh / "run_config.json").write_text(
        json.dumps(
            dict(
                parameters=cfg, case=FRESH_PROFILE, completed_iteration=20000, input_fingerprint=fph
            )
        )
    )
    tests.write_file(fresh / "diags/hdf5/data.h5", range(0, 20000, 50), cfg, particles_present=True)
    tests.write_file(
        fresh / "particle_history/hdf5/data.h5",
        list(range(0, 20000, 200)) + [19950],
        cfg,
        particles_present=True,
    )
    return old, ext, fresh


def run_tests():
    from .core.band import self_test as band_test

    band_test()
    with TemporaryDirectory(prefix="double_20_5_test_") as td:
        root = Path(td)
        a, b, c = make_two(root)
        old = ExtendedRun(a, b, 200)
        new = FreshRun(c, 200)
        assert verify_pair(old, new)
        assert len(old.index) == len(new.index) == 400
        assert len(old.history_index) == len(new.history_index) == 101
        assert old.index[9950][0].is_relative_to(a) and old.index[10000][0].is_relative_to(b)
        assert all(new.index[it][0].is_relative_to(c) for it in (0, 10000, 19950))
        # Paired common leading charge from two nitrogen origins, not first-bucket cut.
        for r in (old, new):
            r.chosen = [0, 2000, 6000, 10750, 14000, 18000, 19950]

        class FakeSeries:
            def __init__(self, *a, **k):
                pass

        with patch.dict(
            sys.modules, {"openpmd_viewer": SimpleNamespace(OpenPMDTimeSeries=FakeSeries)}
        ), patch.object(fields, "read_frame", side_effect=tests_complete.fake_frame), patch.object(
            laser_core, "laser_measure", side_effect=tests_complete.fake_laser
        ):
            for r in (old, new):
                r.scan(collect_context=True)
            assert old.beam.scope.eq("leading").all() and new.beam.scope.eq("leading").all()
            out = root / "figures"
            out.mkdir()
            compare_figures.STAGES = (19950,)
            compare_figures.PLOT_STAGES = (19950,)
            runs = (old, new)
            print("Testing curves", flush=True)
            curves(runs, out / "03_electrons/02_Leading_evolution")
            print("Testing laser", flush=True)
            laser(runs, out / "02_laser")
            print("Testing wake", flush=True)
            wake(runs, out / "01_wake")
            print("Testing selection", flush=True)
            selection_audit(runs, out / "03_electrons/01_Leading_selection")
            print("Testing spectra & phase", flush=True)
            spectra_phase(runs, out / "03_electrons/03_Spectra_and_phase")
            print("Testing F_band", flush=True)
            fband(runs, out / "06_F_band")
            print("Testing field/charge", flush=True)
            field_charge(runs, out / "07_Field_and_charge")
            print("Testing density profiles and cohort", flush=True)
            injection(runs, out / "04_injection", with_history=True, with_cohort=True)
            print("Testing separatrix", flush=True)
            with patch.object(
                separatrix, "contours", return_value=({}, "Synthetic model unresolved")
            ):
                frozen_separatrices(runs, out / "05_separatrix")
            print("Testing fixed ID", flush=True)
            fixed_id(runs, out / "08_peak_electron", sample_step=200)
            print("Testing 20% restart overlap", flush=True)
            overlap(runs, out / "00_Run_validation")
        expected = (
            "00_Run_validation",
            "01_wake",
            "02_laser",
            "03_electrons",
            "04_injection",
            "05_separatrix",
            "06_F_band",
            "07_Field_and_charge",
            "08_peak_electron",
        )
        assert all((out / s).exists() for s in expected)
        assert (out / "03_electrons/03_Spectra_and_phase/01_Spectra_K20_20_vs_5.png").is_file()
        assert (out / "03_electrons/01_Leading_selection/02_Charge_gap_19950.png").is_file()
        assert (out / "07_Field_and_charge/02_5pct_N1_N2_19950.png").is_file()
        assert not any("bucket" in p.name.lower() for p in (out / "03_electrons").rglob("*.png"))
        print(
            "TWO DOUBLE-INJECTION SYNTHETIC END-TO-END PASSED:",
            len(list(out.rglob("*.png"))),
            "figures; full 00–08, both N1/N2, 400/101 reader, dose profiles and fixed ID.",
            flush=True,
        )
