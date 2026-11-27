"""Focused synthetic checks for the fresh-run index and unchanged charge-gap methodology."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from .core import bunch, band
from .fresh import FreshRun, FRESH_PROFILE
from .tests import write_file


def run_tests():
    band.self_test()
    x = np.r_[np.linspace(-15, -13, 500), np.linspace(-5.85, -5.25, 300)]
    core = bunch.charge_gap(x, np.ones(x.shape), -20, 0)
    assert core.resolved and -13 < core.low < -5.85
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        src = root / "input.py"
        ref = root / "original_double_reference.json"
        src.write_text("# synthetic fresh-run source\n")
        old = dict(
            profile_name="N100_T10_SecondN175_205_n02_preK_compensated",
            Nz=1200,
            Nr=100,
            Nm=2,
            p_nz=2,
            p_nr=2,
            p_nt=8,
            p_zmin=0.0,
            n_He=2e24,
            n_N=1e24,
            n_N_second=0.2e24,
            p_zmax=0.001,
            window_travel=0.00054,
            N_step=10800,
            last_snapshot=10750,
            dt=50e-9 / 299792458,
            diag_period=50,
            history_period=200,
        )
        ref.write_text(json.dumps(dict(parameters=old)))
        cfg = dict(
            old,
            profile_name=FRESH_PROFILE,
            n_He=(11e24 - 7 * (11e24 * 0.05 / 1.3)) / 2,
            n_N=11e24 * 0.05 / 1.3,
            p_zmax=0.0012,
            window_travel=0.001,
            N_step=20000,
            last_snapshot=19950,
        )
        (root / "run_config.json").write_text(
            json.dumps(
                dict(
                    parameters=cfg,
                    case=FRESH_PROFILE,
                    completed_iteration=20000,
                    input_fingerprint=hashlib.sha256(
                        src.read_bytes() + ref.read_bytes()
                    ).hexdigest(),
                )
            )
        )
        (root / "run_input.py").write_bytes(src.read_bytes())
        write_file(root / "diags/hdf5/data.h5", range(0, 20000, 50), cfg, particles_present=False)
        write_file(
            root / "particle_history/hdf5/data.h5",
            list(range(0, 20000, 200)) + [19950],
            cfg,
            particles_present=False,
        )
        (root / "original_double_reference.json").write_bytes(ref.read_bytes())
        r = FreshRun(root, 200)
        assert len(r.index) == 400 and len(r.history_index) == 101
        assert r.chosen[0] == 0 and r.chosen[-1] == 19950
        assert set(r.changed_keys) == {
            "n_He",
            "n_N",
            "profile_name",
            "p_zmax",
            "window_travel",
            "N_step",
            "last_snapshot",
        }
        # Reject absent snapshots, not silently analysing incomplete FBPIC output
        cfg["last_snapshot"] = 19900
        (root / "run_config.json").write_text(
            json.dumps(
                dict(
                    parameters=cfg,
                    case=FRESH_PROFILE,
                    completed_iteration=20000,
                    input_fingerprint=hashlib.sha256(
                        src.read_bytes() + ref.read_bytes()
                    ).hexdigest(),
                )
            )
        )
        try:
            FreshRun(root, 200)
        except ValueError:
            pass
        else:
            raise AssertionError("Malformed final snapshot unexpectedly accepted")
    print(
        "SELF-TEST PASSED: original charge-gap, band metric, fresh 400/101 cadence, fingerprint, invalid input rejection."
    )
