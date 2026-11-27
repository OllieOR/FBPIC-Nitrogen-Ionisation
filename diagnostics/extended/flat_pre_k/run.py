"""Read the FBPIC diagnostics and measure each run on its saved cadence."""

from dataclasses import dataclass
import json

import numpy as np
import pandas as pd
from openpmd_viewer import OpenPMDTimeSeries

from . import injection
from .fields import read_frame
from .laser import laser_measure
from .measurements import file_index
from .particles import beam_rows, marker_points, snapshot_particles, nitrogen_snapshot

SEED = 6000
WAKE_STAGES = (1000, 2000, 2200, 2400, 3000, 4000, 6000, 8000, 10750, 14000, 17000)
PHASE_STAGES = (2000, 6000, 10750, 14000, 17000)
FLAT_PROFILE = "N100_T10_He_compensated_pre_K_density"
ORIGINAL_PROFILE = "N100_T10_He_compensated_full_density"


@dataclass
class Panel:
    frame: object
    particles: list
    compact_phase: tuple


def panel(frame, nitrogen):
    keep = (nitrogen["q"] > 0) & (nitrogen["uz"] >= 1.) & (np.hypot(nitrogen["x"], nitrogen["y"]) <= 2.)
    return Panel(frame, marker_points(nitrogen, frame),
                 (nitrogen["z"][keep] - frame.laser_um, nitrogen["uz"][keep], nitrogen["q"][keep]))


def frame_record(frame, config):
    lower, upper = frame.bucket or (np.nan, np.nan)
    return dict(iteration=frame.iteration, time_ps=frame.time_ps, laser_z_um=frame.laser_um,
                distance_from_entrance_um=frame.laser_um - config["p_zmin"] * 1e6,
                bucket_low_xi_um=lower, bucket_high_xi_um=upper, status=frame.bucket_status,
                laser_peak_at_edge=frame.laser_peak_at_edge)


class Run:
    def __init__(self, path, label, profile, allow_partial, *, track_peak=False, track_capture=False):
        self.path, self.label = path, label
        config_path = path / "run_config.json"
        if not config_path.is_file():
            raise FileNotFoundError(f"Missing run configuration: {config_path}")
        record = json.loads(config_path.read_text())
        self.config = cfg = record.get("parameters", record)
        if cfg.get("profile_name") != profile:
            raise ValueError(f"Expected profile {profile} in {config_path}.")
        self.entrance_um = cfg["p_zmin"] * 1e6
        self.files = file_index(path / "diags/hdf5")
        if not self.files:
            raise FileNotFoundError(f"No saved diagnostic snapshots under {path / 'diags/hdf5'}.")
        self.latest = max(self.files)
        period = int(cfg["diag_period"])
        self.expected = int(cfg.get("last_snapshot", (cfg["N_step"] - 1) // period * period))
        if self.latest > self.expected:
            raise ValueError(f"Saved iterations extend beyond the configured last snapshot {self.expected}.")
        self.missing = sorted(set(range(0, self.expected + 1, period)) - self.files.keys())
        if self.missing and not allow_partial:
            raise ValueError(f"Missing {len(self.missing)} regular snapshots, beginning at {self.missing[0]} "
                             f"(last expected {self.expected}, latest saved {self.latest}). "
                             "Use --allow-partial to analyse the available snapshots.")
        for it, (_, time) in self.files.items():
            if not np.isclose(time, it * cfg["dt"], rtol=1e-7, atol=1e-18):
                raise ValueError(f"Iteration {it} has a saved time inconsistent with {config_path}.")
        self.series = OpenPMDTimeSeries(str(path / "diags/hdf5"), check_all_files=False, backend="h5py")
        if set(self.series.iterations) != self.files.keys():
            raise ValueError("openPMD-viewer and HDF5 disagree on the saved field iterations.")
        self.panels = {}
        self.wake_steps = sorted((set(WAKE_STAGES) | {self.latest}) & self.files.keys())
        self.phase_steps = (set(PHASE_STAGES) | {self.latest}) & self.files.keys()
        self.cohort = None
        self.leaders = []
        self.capture = injection.FirstBucketCapture(period, self.entrance_um) if track_capture else None
        self.scan(track_peak)

    def scan(self, track_peak):
        snapshots, laser, beam, maxima = [], [], [], []
        seed, identity_issue = None, ""
        for index, it in enumerate(sorted(self.files), 1):
            if index == 1 or index % 20 == 0 or index == len(self.files):
                print(f"  {self.label}: {index}/{len(self.files)} snapshots (iteration {it})", flush=True)
            save_maps = it in self.wake_steps
            frame = read_frame(self.series, it, self.config, save_maps=save_maps)
            snapshots.append(frame_record(frame, self.config))
            laser.append(laser_measure(self.series, frame, self.config))
            nitrogen, background_max, leader = snapshot_particles(
                self.files[it][0], frame, with_ids=it <= SEED or save_maps, inspect_peak=track_peak,
                capture=self.capture)
            if leader is not None:
                self.leaders.append(leader)
            rows, maximum = beam_rows(nitrogen, background_max, frame)
            beam.extend(rows)
            maxima.append(maximum)
            if it <= SEED and not identity_issue:
                ids = nitrogen["id"]
                if ids is None or len(np.unique(ids)) != len(ids):
                    identity_issue = f"Nitrogen IDs missing or duplicated in selected iteration {it}."
            if it == SEED:
                seed = nitrogen, frame
            if save_maps:
                self.panels[it] = panel(frame, nitrogen)

        self.snapshots = pd.DataFrame(snapshots).set_index("iteration", drop=False)
        self.laser, self.beam, self.maxima = (pd.DataFrame(rows) for rows in (laser, beam, maxima))
        self.laser["energy_fraction_of_first_saved"] = self.laser.optical_energy_mJ / self.laser.optical_energy_mJ.iat[0]
        for table in (self.laser, self.beam, self.maxima):
            table["distance_from_entrance_um"] = table.laser_z_um - self.entrance_um
        self.density = pd.DataFrame(injection.density_table(self.config))
        self.cohort_status = "Computed from unfiltered nitrogen histories through iteration 6000."
        try:
            if identity_issue:
                raise ValueError(identity_issue)
            if seed is None:
                raise ValueError(f"No saved diagnostic at the cohort selection iteration {SEED}.")
            histories = file_index(self.path / "particle_history/hdf5")
            origins, history = injection.cohort(*seed, histories, int(self.config["history_period"]),
                                                self.snapshots.laser_z_um.to_dict())
            self.cohort = pd.DataFrame(origins), pd.DataFrame(history)
        except (ValueError, OSError, KeyError) as error:
            self.cohort_status = f"Cohort figures skipped. {error}"
            print(f"  {self.label}: {self.cohort_status}", flush=True)

    def at(self, it):
        if it not in self.panels:
            frame = read_frame(self.series, it, self.config, save_maps=True)
            nitrogen = nitrogen_snapshot(self.files[it][0], it)
            self.panels[it] = panel(frame, nitrogen)
        return self.panels[it]

    def source(self):
        return dict(run=str(self.path), parameters=self.config, saved_iterations=sorted(self.files),
                    expected_last_snapshot=self.expected, missing_iterations=self.missing,
                    cohort_status=self.cohort_status)
