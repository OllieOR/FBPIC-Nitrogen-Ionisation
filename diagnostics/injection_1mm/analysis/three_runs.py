"""Strictly validate three executed 1 mm runs; don't conflate restart and fresh-run data."""

from pathlib import Path
import json
import numpy as np
from .reader import RecordedRun
from .joined import merge_index, cadence_check, validate_times
from .core.measurements import file_index

RESTRICTED_PROFILE = "N100_T10_He_compensated_full_density"
FLAT_PROFILE = "N100_T10_He_compensated_pre_K_density"
TARGET = 20000
RESTART = 10000
CHANGED = {"p_zmax", "window_travel", "N_step", "last_snapshot"}


def read_json(path):
    if not path.is_file():
        raise ValueError(f"Required saved configuration does not exist: {path}")
    return json.loads(path.read_text())


def check_length(config, *, label):
    if not (
        config.get("N_step") == 20000
        and config.get("last_snapshot") == 19950
        and np.isclose(config.get("p_zmax", -1), 0.0012, rtol=1e-12, atol=0)
        and np.isclose(config.get("window_travel", -1), 0.001, rtol=1e-12, atol=0)
    ):
        raise ValueError(f"{label} is not 20000 iterations with 1 mm travel / 1.2 mm plasma end")
    for name, value in [
        ("Nz", 1200),
        ("Nr", 100),
        ("Nm", 2),
        ("p_nz", 2),
        ("p_nr", 2),
        ("p_nt", 8),
        ("diag_period", 50),
        ("history_period", 200),
    ]:
        if config.get(name) != value:
            raise ValueError(f"{label}: {name} changed from the matched reference")


class ControlRun(RecordedRun):
    """4-species control restored from its original iteration-10000 checkpoint."""

    def __init__(self, original, extension, step):
        self.original = Path(original).resolve()
        self.path = Path(extension).resolve()
        self.label = "Restricted control"
        self.is_double = False
        original_record = read_json(self.original / "run_config.json")
        manifest = read_json(self.path / "extension_manifest.json")
        old = original_record.get("parameters", {})
        if (
            original_record.get("completed_iteration") != 10800
            or old.get("profile_name") != RESTRICTED_PROFILE
        ):
            raise ValueError(
                "Restricted original must be the completed 10800-step full-density run"
            )
        if manifest.get("kind") != "FBPIC_restricted_1mm_matched_control_v1":
            raise ValueError("Restricted extension has unrecognised manifest kind")
        if manifest.get("status") != "complete" or manifest.get("completed_iteration") != TARGET:
            raise ValueError("Restricted extension has not completed iteration 20000")
        if (
            manifest.get("source_checkpoint_iteration") != RESTART
            or Path(manifest.get("source_run", "")).resolve() != self.original
            or Path(manifest.get("output_run", "")).resolve() != self.path
        ):
            raise ValueError("Restricted extension source/output or checkpoint identity mismatch")
        if manifest.get("original_parameters") != old or manifest.get(
            "original_fingerprint"
        ) != original_record.get("input_fingerprint"):
            raise ValueError("Restricted extension is not derived from the verified original input")
        config = manifest.get("extension_parameters", {})
        if set(old) != set(config) or {k for k in old if old[k] != config[k]} != CHANGED:
            raise ValueError(
                "Restricted extension changed parameters beyond plasma endpoint and duration"
            )
        check_length(config, label=self.label)
        self.config = config
        self.entrance_um = config["p_zmin"] * 1e6
        self.manifest = manifest
        cadence = config["diag_period"]
        if step < cadence or step % cadence:
            raise ValueError("Scan step must be a multiple of 50")
        self.original_index = file_index(self.original / "diags/hdf5")
        self.extension_index = file_index(self.path / "diags/hdf5")
        cadence_check(
            self.original_index, 0, old["last_snapshot"], cadence, "Restricted original fields"
        )
        cadence_check(
            self.extension_index,
            RESTART,
            config["last_snapshot"],
            cadence,
            "Restricted extended fields",
        )
        validate_times(self.original_index, config["dt"], "Restricted original fields")
        validate_times(self.extension_index, config["dt"], "Restricted extended fields")
        self.index = merge_index(self.original_index, self.extension_index)
        from .reader import STAGES

        self.latest = max(self.index)
        self.complete = True
        self.missing = []
        self.chosen = sorted(
            i for i in self.index if i % step == 0 or i in STAGES or i == self.latest
        )
        self.panels = {}
        self.snapshots = self.beam = self.band = self.sensitivity = self.laser = None
        self.history_index = merge_index(
            file_index(self.original / "particle_history/hdf5"),
            file_index(self.path / "particle_history/hdf5"),
        )
        cadence_check(
            self.history_index,
            0,
            19800,
            config["history_period"],
            "Restricted joined history",
            extra_final=19950,
        )
        validate_times(self.history_index, config["dt"], "Restricted joined history")
        self.chosen = sorted(set(self.chosen) | set(self.history_index))
        self.leaders = []

    def source(self):
        record = super().source()
        record.update(
            original_run=str(self.original),
            extension_run=str(self.path),
            restart_iteration=RESTART,
            manifest_kind=self.manifest["kind"],
            overlap_iterations=sorted(set(self.original_index) & set(self.extension_index)),
        )
        return record


class FlatRun(RecordedRun):
    """Flat pre-K is a 20000-step run begun at iteration zero, NOT a joined restart."""

    def __init__(self, path, step):
        super().__init__(path, "Flat pre-K", FLAT_PROFILE, step, require_complete=True)
        check_length(self.config, label=self.label)
        self.history_index = file_index(self.path / "particle_history/hdf5")
        cadence_check(
            self.history_index,
            0,
            19800,
            self.config["history_period"],
            "Flat pre-K history",
            extra_final=19950,
        )
        validate_times(self.history_index, self.config["dt"], "Flat pre-K history")
        self.chosen = sorted(set(self.chosen) | set(self.history_index))

    def source(self):
        result = super().source()
        result.update(fresh_run_from_zero=True)
        return result


def crosscheck(runs):
    """Verify shared numerics, species definitions and equal propagation coordinates."""
    cfgs = [r.config for r in runs]
    all_equal = (
        "Nz",
        "Nr",
        "Nm",
        "dt",
        "zmin",
        "zmax",
        "rmax",
        "p_rmax",
        "p_zmin",
        "p_zmax",
        "p_nz",
        "p_nr",
        "p_nt",
        "a0",
        "w0",
        "tau",
        "z0",
        "z_foc",
        "lambda0",
        "theta_pol",
        "v_window",
        "window_travel",
        "N_step",
        "diag_period",
        "history_period",
        "last_snapshot",
        "nitrogen_full_end",
        "nitrogen_taper_length",
        "random_seed",
    )
    for key in all_equal:
        values = [c.get(key, None) for c in cfgs]
        if not all(v == values[0] for v in values):
            raise ValueError(f"Non-matched three-run setting {key}: {values}")
    if [r.is_double for r in runs] != [True, False, False]:
        raise ValueError("Expected double-injection, restricted, flat run order")
    if any(max(r.index) != 19950 or len(r.index) != 400 for r in runs):
        raise ValueError("Expected 400 field iterations ending at 19950 in each run")
    if any(len(r.history_index) != 101 for r in runs):
        raise ValueError("Expected 101 particle-history iterations per run")
    if any(r.path == s.path for i, r in enumerate(runs) for s in runs[i + 1 :]):
        raise ValueError("Comparison source directories must be distinct")
    return True
