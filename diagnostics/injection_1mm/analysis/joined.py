"""Verified continuation reader: separate physical run directories, one logical trajectory."""

import json
from pathlib import Path
import numpy as np
from .reader import RecordedRun, DOUBLE_PROFILE, STAGES
from .core import measurements

RESTART = 10000
TARGET = 20000


def read_json(path):
    return json.loads(path.read_text())


def merge_index(original, continuation, split=RESTART):
    # Deliberately use the continuation at the restart itself and afterwards.
    # No fall-back to the original at a missing post-restart snapshot.
    return dict(
        sorted(
            {
                **{i: v for i, v in original.items() if i < split},
                **{i: v for i, v in continuation.items() if i >= split},
            }.items()
        )
    )


def validate_times(index, dt, label):
    for i, (_, t) in index.items():
        if not np.isclose(t, i * dt, rtol=1e-7, atol=1e-18):
            raise ValueError(f"{label}: time inconsistent at iteration {i}: {t}")


def cadence_check(index, start, stop, cadence, label, extra_final=None):
    expected = set(range(start, stop + 1, cadence))
    if extra_final is not None:
        expected.add(extra_final)
    missing = sorted(expected - set(index))
    extra = sorted(set(index) - expected)
    if missing or extra:
        raise ValueError(
            f"{label}: missing iterations {missing[:10]} ({len(missing)} total), unexpected {extra[:10]} ({len(extra)} total). Never analyse an active run."
        )


class ExtendedRun(RecordedRun):
    def __init__(self, original, extension, step):
        self.original = Path(original).resolve()
        self.path = Path(extension).resolve()
        self.label = "Double injection 1 mm"
        self.is_double = True
        record = read_json(self.original / "run_config.json")
        old = record["parameters"]
        manifest = read_json(self.path / "extension_manifest.json")
        if manifest.get("kind") != "FBPIC_second_injection_1mm_checkpoint_extension_v1":
            raise ValueError("Unexpected extension manifest kind")
        if manifest.get("status") != "complete" or manifest.get("completed_iteration") != TARGET:
            raise ValueError(
                "Extension not recorded complete at 20000. Wait until the simulation stops."
            )
        if record.get("completed_iteration") != 10800 or old.get("profile_name") != DOUBLE_PROFILE:
            raise ValueError(
                "Original double-injection input is not the complete 10800-step reference"
            )
        if manifest.get("original_parameters") != old or manifest.get(
            "original_fingerprint"
        ) != record.get("input_fingerprint"):
            raise ValueError(
                "Extension source configuration/fingerprint disagrees with original run"
            )
        if Path(manifest["source_run"]).resolve() != self.original:
            raise ValueError(
                "Extension manifest source_run does not match original input directory"
            )
        if manifest.get("source_checkpoint_iteration") != RESTART:
            raise ValueError("Expected source checkpoint at iteration 10000")
        config = manifest["extension_parameters"]
        permitted = {"p_zmax", "window_travel", "N_step", "last_snapshot"}
        if set(old) != set(config) or {k for k in old if old[k] != config[k]} != permitted:
            raise ValueError("Unexpected change(s) in extension parameters")
        if not (
            config["N_step"] == TARGET
            and config["last_snapshot"] == 19950
            and np.isclose(config["p_zmax"], 0.0012)
            and np.isclose(config["window_travel"], 0.001)
        ):
            raise ValueError("Extension is not the intended 1 mm / 1.2 mm plasma configuration")
        self.config = config
        self.entrance_um = config["p_zmin"] * 1e6
        self.manifest = manifest
        cadence = config["diag_period"]
        if step < cadence or step % cadence:
            raise ValueError(f"Scan step must be a positive multiple of {cadence}")
        self.original_index = measurements.file_index(self.original / "diags/hdf5")
        self.extension_index = measurements.file_index(self.path / "diags/hdf5")
        cadence_check(self.original_index, 0, old["last_snapshot"], cadence, "Original fields")
        cadence_check(
            self.extension_index, RESTART, config["last_snapshot"], cadence, "Extension fields"
        )
        self.index = merge_index(self.original_index, self.extension_index)
        validate_times(self.original_index, config["dt"], "Original")
        validate_times(self.extension_index, config["dt"], "Extension")
        self.latest = max(self.index)
        self.complete = True
        self.missing = []
        self.chosen = sorted(
            i for i in self.index if i % step == 0 or i in STAGES or i == self.latest
        )
        self.panels = {}
        self.laser = self.beam = self.snapshots = self.sensitivity = self.first_bucket_entry = None
        self.history_index = merge_index(
            measurements.file_index(self.original / "particle_history/hdf5"),
            measurements.file_index(self.path / "particle_history/hdf5"),
        )
        hcad = int(config["history_period"])
        cadence_check(
            self.history_index,
            0,
            (TARGET - 1) // hcad * hcad,
            hcad,
            "Merged particle history",
            extra_final=config["last_snapshot"],
        )
        validate_times(self.history_index, config["dt"], "Merged particle history")
        self.chosen = sorted(set(self.chosen) | set(self.history_index))

    def source(self):
        record = super().source()
        record.update(
            original_run=str(self.original),
            extension_run=str(self.path),
            restart_iteration=RESTART,
            merge_rule="original < 10000; extension >= 10000",
            overlap_iterations=sorted(set(self.original_index) & set(self.extension_index)),
            manifest=self.manifest,
        )
        return record
