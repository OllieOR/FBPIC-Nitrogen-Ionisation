"""Fresh-run reader using the identical particle-defined leading-bunch engine."""

import hashlib
import json
import numpy as np
from .reader import RecordedRun
from .joined import cadence_check

FRESH_PROFILE = "N1_5pct_N100_T10_SecondN175_205_n02_full11_1mm"
from .core import measurements


class FreshRun(RecordedRun):
    def __init__(self, path, step):
        super().__init__(path, "N1 5% · fresh 1 mm", FRESH_PROFILE, step, require_complete=True)
        self.is_double = True
        self.is_fresh = True
        cfg = self.config
        if not (
            cfg["N_step"] == 20000
            and cfg["last_snapshot"] == 19950
            and np.isclose(cfg["p_zmax"], 0.0012)
            and np.isclose(cfg["window_travel"], 0.001)
        ):
            raise ValueError("Not a completed 1 mm / 1.2 mm-plasma run.")
        if (cfg["Nm"], cfg["p_nz"], cfg["p_nr"], cfg["p_nt"]) != (2, 2, 2, 8):
            raise ValueError("Numerical settings differ from the original comparison.")
        if not (
            np.isclose(cfg["n_N"], 11e24 * 0.05 / 1.3, rtol=1e-14)
            and np.isclose(cfg["n_He"], (11e24 - 7 * cfg["n_N"]) / 2, rtol=1e-14)
            and np.isclose(cfg["n_N_second"], 0.2e24, rtol=1e-14)
        ):
            raise ValueError("5% N1 or fixed N2 profile settings incorrect.")
        record = json.loads((self.path / "run_config.json").read_text())
        if record.get("case") != FRESH_PROFILE or record.get("smoke_test_only"):
            raise ValueError("Fresh-run case or completion marker invalid.")
        input_file = self.path / "run_input.py"
        ref_file = self.path / "original_double_reference.json"
        if not (input_file.is_file() and ref_file.is_file()):
            raise ValueError("Run source/reference snapshots are missing.")
        fingerprint = hashlib.sha256(input_file.read_bytes() + ref_file.read_bytes()).hexdigest()
        if fingerprint != record.get("input_fingerprint"):
            raise ValueError("Executed input source does not match run-config fingerprint.")
        ref = json.loads(ref_file.read_text())
        old = ref["parameters"]
        changed = {k for k in old if old[k] != cfg.get(k)}
        allowed = {
            "n_He",
            "n_N",
            "profile_name",
            "p_zmax",
            "window_travel",
            "N_step",
            "last_snapshot",
        }
        if changed != allowed:
            raise ValueError(
                "Changes vs original double-run are not the approved changes: "
                + str(sorted(changed))
            )
        if any(k not in cfg for k in old):
            raise ValueError("Missing original parameter in 5% run")
        self.original_config = old
        self.changed_keys = sorted(changed)
        self.history_index = measurements.file_index(self.path / "particle_history/hdf5")
        cadence_check(self.index, 0, 19950, int(cfg["diag_period"]), "Fields")
        cadence_check(
            self.history_index,
            0,
            19800,
            int(cfg["history_period"]),
            "Particle histories",
            extra_final=19950,
        )
        for i, (_, t) in self.history_index.items():
            if not np.isclose(t, i * cfg["dt"], rtol=1e-7, atol=1e-18):
                raise ValueError(f"Particle history time mismatch at iteration {i}")
        self.chosen = sorted(set(self.chosen) | set(self.history_index))

    def source(self):
        d = super().source()
        d.update(
            input_kind="fresh_from_iteration_zero",
            run_path=str(self.path),
            source_match="run_input and reference SHA-256 verified",
            comparison_reference="20-percent N1 double-injection 540 um source",
            approved_changes=self.changed_keys,
        )
        return d
