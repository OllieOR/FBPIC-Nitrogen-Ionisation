"""Read-only diagnostic scan for baseline/restricted/double injection runs."""

from dataclasses import dataclass
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from .core import bunch as bunch_math
from .core import fields, laser, measurements, particles

SOURCE_NAMES = ("nitrogen_electrons", "second_nitrogen_electrons")
ALL_NAMES = ("electrons", *SOURCE_NAMES)
DOUBLE_PROFILE = "N100_T10_SecondN175_205_n02_preK_compensated"
RESTRICTED_PROFILE = "N100_T10_He_compensated_full_density"
STAGES = (2000, 3500, 4000, 4500, 6000, 8000, 10750)
PLOT_STAGES = (2000, 4000, 6000, 10750)


def empty_particles():
    return {
        key: np.array([], dtype=np.uint64 if key == "id" else float)
        for key in ("q", "x", "y", "z", "ux", "uy", "uz", "K", "id")
    }


def read_population(path, it, name, required=True):
    with h5py.File(path, "r") as source:
        group = source.get(f"data/{it}/particles/{name}")
        if group is None:
            if required:
                raise KeyError(f"Missing {name} at iteration {it} in {path}")
            return empty_particles()
        return particles.load(group, with_ids=True)


def combine(first, second):
    out = {}
    for k in first:
        if k == "id":
            # Species may reuse IDs. Never join or track by this synthetic array.
            out[k] = np.arange(len(first["q"]) + len(second["q"]), dtype=np.uint64)
        else:
            out[k] = np.concatenate([first[k], second[k]])
    return out


def selection(data, frame, kind):
    if kind == "leading":
        return particles.bunch_selection(data, frame)
    if kind == "bucket":
        return particles.first_bucket_selection(data, frame)
    if kind == "forward":
        return particles.forward_inside(data, frame)
    raise ValueError(kind)


def stats_record(data, frame, case, origin, area, threshold, compact_only=False):
    mask = selection(data, frame, area)
    mask &= data["K"] >= threshold
    if compact_only:
        mask &= np.hypot(data["x"], data["y"]) <= 2
    values = measurements.statistics(data, mask)
    if area == "leading" and not frame.bunch.resolved:
        values = {key: np.nan for key in values}
    compact = (
        float(data["q"][mask & (np.hypot(data["x"], data["y"]) <= 2)].sum())
        if (area != "leading" or frame.bunch.resolved)
        else np.nan
    )
    charge = values["charge_pC"]
    score = bunch_math.figure_of_merit(values)
    return dict(
        case=case,
        origin=origin,
        iteration=frame.iteration,
        time_ps=frame.time_ps,
        laser_z_um=frame.laser_um,
        scope=area,
        energy_min_MeV=threshold,
        compact_only=compact_only,
        selection_status=(
            frame.bunch.status
            if area == "leading"
            else frame.bucket_status if area == "bucket" else "forward window"
        ),
        compact_charge_pC=compact,
        compact_fraction=compact / charge if charge > 0 else np.nan,
        **values,
        **score,
    )


def markers(populations, frame):
    out = []
    for label, p in populations.items():
        choose = particles.bunch_selection(p, frame) & (np.hypot(p["x"], p["y"]) <= 2)
        for i in np.flatnonzero(choose):
            out.append(
                (
                    float(p["z"][i] - frame.laser_um),
                    -float(p["uz"][i]),
                    f"{label}:{int(p['id'][i])}",
                    float(p["uz"][i]),
                    int(i),
                )
            )
    out.sort(key=lambda item: (-item[0], item[1]))
    return [(idstr, xi, uz, i) for xi, _neg, idstr, uz, i in out[:5]]


@dataclass
class Panel:
    frame: object
    populations: dict
    markers: list


class RecordedRun:
    def __init__(self, path, label, expected_profile, step, require_complete=True):
        self.path = Path(path).resolve()
        self.label = label
        cfg_file = self.path / "run_config.json"
        if not cfg_file.is_file():
            raise ValueError(f"Missing run configuration: {cfg_file}")
        record = json.loads(cfg_file.read_text())
        self.config = config = record.get("parameters", record)
        if expected_profile != config.get("profile_name"):
            raise ValueError(
                f"Unexpected profile {config.get('profile_name')!r} for {label}; expected {expected_profile!r}"
            )
        self.is_double = expected_profile == DOUBLE_PROFILE
        self.entrance_um = float(config["p_zmin"] * 1e6)
        self.index = measurements.file_index(self.path / "diags/hdf5")
        if not self.index:
            raise ValueError(f"No diagnostic HDF5 files under {self.path}/diags/hdf5")
        self.latest = max(self.index)
        cadence = int(config["diag_period"])
        expected = int(config.get("last_snapshot", 10750))
        if step % cadence or step < cadence:
            raise ValueError(f"--scan-step must be a multiple of {cadence}")
        if self.latest > expected:
            raise ValueError("Saved diagnostic iteration exceeds run configuration")
        self.missing = sorted(set(range(0, expected + 1, cadence)) - set(self.index))
        done = (
            record.get("completed_iteration", 0) == int(config["N_step"])
            and self.latest == expected
        )
        if require_complete and (not done or self.missing):
            raise ValueError(
                f"{label}: run not complete, or missing {len(self.missing)} snapshots; avoid reading active diagnostics"
            )
        self.complete = done and not self.missing
        for iteration, (_p, time) in self.index.items():
            if not np.isclose(time, iteration * config["dt"], rtol=1e-7, atol=1e-18):
                raise ValueError(f"{label}: saved time inconsistent at {iteration}")
        self.chosen = sorted(
            it for it in self.index if it % step == 0 or it == self.latest or it in STAGES
        )
        self.panels = {}
        self.laser, self.beam, self.snapshots, self.sensitivity = None, None, None, None
        self.first_bucket_entry = None
        self._series = None

    def scan(self):
        try:
            from openpmd_viewer import OpenPMDTimeSeries
        except ImportError as ex:
            raise RuntimeError(
                "Activate your fbpic environment, which must include openPMD-viewer"
            ) from ex
        series = OpenPMDTimeSeries(
            str(self.path / "diags/hdf5"), check_all_files=False, backend="h5py"
        )
        self._series = series
        scalar, lasers, snapshot, entries, sensitivity = [], [], [], [], []
        seen = {}
        for i, it in enumerate(self.chosen, 1):
            if i == 1 or i % 20 == 0 or i == len(self.chosen):
                print(f"  {self.label}: {i}/{len(self.chosen)} at iteration {it}", flush=True)
            frame = fields.read_frame(
                series, it, self.config, save_maps=it in STAGES or it == self.latest
            )
            f = self.index[it][0]
            n1 = read_population(f, it, SOURCE_NAMES[0])
            n2 = read_population(f, it, SOURCE_NAMES[1]) if self.is_double else empty_particles()
            nitrogen = combine(n1, n2)
            frame.bunch = particles.detect_bunch(nitrogen, frame)
            sensitivity.extend(
                dict(row, case=self.label)
                for row in particles.rear_cut_sensitivity(nitrogen, frame)
            )
            lasers.append(laser.laser_measure(series, frame, self.config))
            lo, hi = frame.bucket or (np.nan, np.nan)
            snapshot.append(
                dict(
                    case=self.label,
                    iteration=it,
                    time_ps=frame.time_ps,
                    laser_z_um=frame.laser_um,
                    first_bucket_rear_xi_um=lo,
                    first_bucket_front_xi_um=hi,
                    bucket_status=frame.bucket_status,
                    bunch_rear_xi_um=frame.bunch.low,
                    bunch_front_xi_um=frame.bunch.high,
                    bunch_status=frame.bunch.status,
                    laser_peak_at_edge=frame.laser_peak_at_edge,
                )
            )
            populations = {"N1": n1, **({"N2": n2} if self.is_double else {}), "N_total": nitrogen}
            for name, p in populations.items():
                cuts = (20.0, 50.0, 100.0) if name == "N2" else (20.0, 100.0)
                for threshold in cuts:
                    scalar.append(
                        stats_record(p, frame, self.label, name, "leading", threshold, False)
                    )
            for name, p in (("nitrogen_electrons", n1), ("second_nitrogen_electrons", n2)):
                if name == "second_nitrogen_electrons" and not self.is_double:
                    continue
                for area in ("bucket", "leading"):
                    sel = selection(p, frame, area) & (p["K"] >= 20)
                    ids = p["id"]
                    if ids is None or len(np.unique(ids)) != len(ids):
                        entries.append(
                            dict(
                                case=self.label,
                                iteration=it,
                                origin=name,
                                scope=area,
                                observed_new_qualifying_pC=np.nan,
                                status="missing or duplicate IDs",
                            )
                        )
                        continue
                    key = (name, area)
                    seen.setdefault(key, set())
                    fresh = np.array([int(pid) not in seen[key] for pid in ids[sel]], bool)
                    newids = ids[sel][fresh]
                    newq = float(p["q"][sel][fresh].sum())
                    seen[key].update(map(int, newids))
                    entries.append(
                        dict(
                            case=self.label,
                            iteration=it,
                            origin=name,
                            scope=area,
                            observed_new_qualifying_pC=newq,
                            status="first saved qualified observation, not injection time",
                        )
                    )
            if it in STAGES or it == self.latest:
                self.panels[it] = Panel(
                    frame,
                    populations,
                    markers({"N1": n1, **({"N2": n2} if self.is_double else {})}, frame),
                )
        self.laser = pd.DataFrame(lasers)
        self.laser["energy_fraction_of_first_saved"] = (
            self.laser.optical_energy_mJ / self.laser.optical_energy_mJ.iloc[0]
        )
        self.beam = pd.DataFrame(scalar)
        self.snapshots = pd.DataFrame(snapshot)
        self.first_bucket_entry = pd.DataFrame(entries)
        self.sensitivity = (
            pd.DataFrame(
                sensitivity, columns=["case", "iteration", "laser_z_um", "selection", "charge_pC"]
            )
            if not sensitivity
            else pd.DataFrame(sensitivity)
        )
        for table in (self.laser, self.beam, self.snapshots, self.sensitivity):
            table["distance_from_entrance_um"] = table.laser_z_um - self.entrance_um
        self.first_bucket_entry = self.first_bucket_entry.merge(
            self.snapshots[["iteration", "distance_from_entrance_um"]], on="iteration", how="left"
        )
        self._series = None

    def scope(self, origin="N_total", area="leading", threshold=20.0, compact=False):
        return self.beam.loc[
            (self.beam.origin == origin)
            & (self.beam.scope == area)
            & self.beam.energy_min_MeV.eq(threshold)
            & self.beam.compact_only.eq(compact)
        ].copy()

    def source(self):
        return dict(
            label=self.label,
            run=str(self.path),
            parameters=self.config,
            saved_iterations=len(self.index),
            selected_iterations=self.chosen,
            missing_iterations=self.missing,
            complete=self.complete,
        )
