"""Read the saved fields and measure the particle-defined leading window."""

from dataclasses import dataclass
import json
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
from .core import fields, measurements, particles, band

SOURCE_NAMES = ("nitrogen_electrons", "second_nitrogen_electrons")
DOUBLE_PROFILE = "N100_T10_SecondN175_205_n02_preK_compensated"
STAGES = (
    2000,
    3500,
    4000,
    4500,
    6000,
    8000,
    10000,
    10750,
    12000,
    14000,
    16000,
    17000,
    18000,
    19950,
)
PLOT_STAGES = (2000, 6000, 10750, 14000, 18000, 19950)


def empty_particles():
    return {
        key: np.array([], dtype=np.uint64 if key == "id" else float)
        for key in ("q", "x", "y", "z", "ux", "uy", "uz", "K", "id")
    }


def read_population(path, it, name, required=True):
    with h5py.File(path, "r") as h:
        group = h.get(f"data/{it}/particles/{name}")
        if group is None:
            if required:
                raise KeyError(f"Missing species {name} in {path}, iteration {it}")
            return empty_particles()
        return particles.load(group, with_ids=True)


def combine(a, b):
    result = {}
    for key in a:
        # IDs are species-local. Never pretend concatenated IDs identify the same species.
        result[key] = (
            np.arange(len(a["q"]) + len(b["q"]), dtype=np.uint64)
            if key == "id"
            else np.concatenate([a[key], b[key]])
        )
    return result


def selected(p, frame, *, threshold=20.0, rear_shift=0.0, front_shift=0.0, compact=False):
    m = particles.bunch_selection(p, frame, rear_shift, front_shift) & (p["K"] >= threshold)
    if compact:
        m &= np.hypot(p["x"], p["y"]) <= 2
    return m


def stats_record(p, frame, case, origin, threshold=20.0, compact=False):
    m = selected(p, frame, threshold=threshold, compact=compact)
    values = measurements.statistics(p, m)
    if not frame.bunch.resolved:
        values = dict.fromkeys(values, np.nan)
    rc = np.hypot(p["x"], p["y"]) <= 2
    compact_q = float(p["q"][m & rc].sum()) if frame.bunch.resolved else np.nan
    q = values["charge_pC"]
    return dict(
        case=case,
        origin=origin,
        iteration=frame.iteration,
        time_ps=frame.time_ps,
        laser_z_um=frame.laser_um,
        scope="leading",
        energy_min_MeV=threshold,
        compact_only=bool(compact),
        selection_status=frame.bunch.status,
        compact_charge_pC=compact_q,
        compact_fraction=compact_q / q if q > 0 else np.nan,
        **values,
    )


@dataclass
class Panel:
    frame: object
    populations: dict


class RecordedRun:
    def __init__(self, path, label, expected_profile, step, require_complete=True):
        self.path = Path(path).resolve()
        self.label = label
        cfg_file = self.path / "run_config.json"
        if not cfg_file.is_file():
            raise ValueError(f"Missing run configuration: {cfg_file}")
        record = json.loads(cfg_file.read_text())
        self.config = cfg = record.get("parameters", record)
        if expected_profile != cfg.get("profile_name"):
            raise ValueError(f'Unexpected gas profile in {cfg_file}: {cfg.get("profile_name")}')
        self.is_double = expected_profile == DOUBLE_PROFILE
        self.entrance_um = float(cfg["p_zmin"] * 1e6)
        self.index = measurements.file_index(self.path / "diags/hdf5")
        if not self.index:
            raise ValueError(f"No field diagnostics in {self.path}")
        self.latest = max(self.index)
        cadence = int(cfg["diag_period"])
        expected = int(cfg.get("last_snapshot", 10750))
        if step < cadence or step % cadence:
            raise ValueError("Scan step must be a positive multiple of diagnostic cadence")
        if self.latest > expected:
            raise ValueError("Saved fields exceed configuration")
        self.missing = sorted(set(range(0, expected + 1, cadence)) - set(self.index))
        complete = (
            record.get("completed_iteration", 0) == int(cfg["N_step"]) and self.latest == expected
        )
        if require_complete and (not complete or self.missing):
            raise ValueError(
                f"{label} has incomplete diagnostics: {len(self.missing)} missing snapshots"
            )
        self.complete = complete and not self.missing
        for it, (_path, t) in self.index.items():
            if not np.isclose(t, it * cfg["dt"], rtol=1e-7, atol=1e-18):
                raise ValueError(f"{label}: time mismatch at {it}")
        self.chosen = sorted(
            it for it in self.index if it % step == 0 or it in STAGES or it == self.latest
        )
        self.panels = {}
        self.snapshots = self.beam = self.band = self.sensitivity = self.laser = None
        self.history_index = {}
        self.leaders = []

    def scan(self, *, collect_context=False):
        try:
            from openpmd_viewer import OpenPMDTimeSeries
        except ImportError as exc:
            raise RuntimeError(
                "Activate the fbpic conda environment, including openPMD-viewer"
            ) from exc
        ts_cache = {}
        snapshots = []
        records = []
        band_rows = []
        sensitivity = []
        laser_rows = []
        if collect_context:
            from .core import laser
        self.panels = {}
        self.leaders = []
        for ix, it in enumerate(self.chosen, 1):
            if ix == 1 or ix % 25 == 0 or ix == len(self.chosen):
                print(f"  {self.label}: {ix}/{len(self.chosen)} · iteration {it}", flush=True)
            path = self.index[it][0]
            parent = path.parent
            if parent not in ts_cache:
                ts_cache[parent] = OpenPMDTimeSeries(
                    str(parent), check_all_files=False, backend="h5py"
                )
            frame = fields.read_frame(
                ts_cache[parent],
                it,
                self.config,
                save_maps=collect_context and (it in STAGES or it == self.latest),
            )
            if collect_context:
                laser_rows.append(laser.laser_measure(ts_cache[parent], frame, self.config))
            n1 = read_population(path, it, SOURCE_NAMES[0])
            n2 = read_population(path, it, SOURCE_NAMES[1]) if self.is_double else empty_particles()
            union = combine(n1, n2)
            frame.bunch = particles.detect_bunch(union, frame)
            previous = snapshots[-1] if snapshots else None
            peak_jump = (
                frame.bunch.peak - previous["bunch_peak_xi_um"]
                if frame.bunch.resolved and previous and np.isfinite(previous["bunch_peak_xi_um"])
                else np.nan
            )
            seg = (
                "fresh"
                if getattr(self, "is_fresh", False)
                else ("extension" if hasattr(self, "original") and it >= 10000 else "original")
            )
            snapshots.append(
                dict(
                    case=self.label,
                    iteration=it,
                    source_segment=seg,
                    time_ps=frame.time_ps,
                    laser_z_um=frame.laser_um,
                    bunch_rear_xi_um=frame.bunch.low,
                    bunch_front_xi_um=frame.bunch.high,
                    bunch_peak_xi_um=frame.bunch.peak,
                    bunch_status=frame.bunch.status,
                    rear_gap_low_um=frame.bunch.gap_low,
                    rear_gap_high_um=frame.bunch.gap_high,
                    front_gap_low_um=frame.bunch.front_gap_low,
                    front_gap_high_um=frame.bunch.front_gap_high,
                    gap_relative_level=frame.bunch.gap_level,
                    peak_shift_um=peak_jump,
                    review_peak_jump=bool(np.isfinite(peak_jump) and abs(peak_jump) > 1.5),
                    laser_peak_at_edge=frame.laser_peak_at_edge,
                )
            )
            populations = (
                {"N1": n1, "N2": n2, "N_total": union}
                if self.is_double
                else {"N1": n1, "N_total": union}
            )
            for name, p in populations.items():
                for thr in ((20.0, 50.0, 100.0) if name == "N2" else (20.0, 100.0)):
                    records.append(stats_record(p, frame, self.label, name, thr))
                if name != "N_total":
                    records.append(stats_record(p, frame, self.label, name, 20.0, compact=True))
                b = (
                    band.band_metrics(p, selected(p, frame, threshold=0.0))
                    if frame.bunch.resolved
                    else band.missing_metrics()
                )
                band_rows.append(
                    dict(
                        case=self.label,
                        origin=name,
                        iteration=it,
                        time_ps=frame.time_ps,
                        scope="leading",
                        **b,
                    )
                )
                if name == "N_total":
                    continue
                # The energetic leading window defines the candidates for fixed-ID tracking.
                m = selected(p, frame, threshold=20.0)
                if m.any():
                    js = np.flatnonzero(m)
                    j = js[np.argmax(p["K"][js])]
                    self.leaders.append(
                        dict(
                            origin=name,
                            iteration=it,
                            id=str(int(p["id"][j])) if p["id"] is not None else None,
                            energy_MeV=float(p["K"][j]),
                            xi_um=float(p["z"][j] - frame.laser_um),
                            weight_pC=float(p["q"][j]),
                        )
                    )
                for name_shift, rshift, fshift in [
                    ("default", 0.0, 0.0),
                    ("rear_minus_0p5", -0.5, 0.0),
                    ("rear_plus_0p5", 0.5, 0.0),
                    ("front_minus_0p5", 0.0, -0.5),
                    ("front_plus_0p5", 0.0, 0.5),
                ]:
                    m = selected(p, frame, threshold=20.0, rear_shift=rshift, front_shift=fshift)
                    val = measurements.statistics(p, m)
                    sensitivity.append(
                        dict(
                            case=self.label,
                            iteration=it,
                            origin=name,
                            cut=name_shift,
                            charge_pC=val["charge_pC"] if frame.bunch.resolved else np.nan,
                            mean_K_MeV=val["mean_K_MeV"] if frame.bunch.resolved else np.nan,
                            relative_rms_spread=(
                                val["relative_rms_spread"] if frame.bunch.resolved else np.nan
                            ),
                        )
                    )
            if it in STAGES or it == self.latest:
                self.panels[it] = Panel(frame, populations)
        self.snapshots = pd.DataFrame(snapshots)
        self.beam = pd.DataFrame(records)
        self.band = pd.DataFrame(band_rows)
        self.sensitivity = pd.DataFrame(sensitivity)
        self.laser = self.snapshots[["iteration", "laser_z_um"]].copy()
        self.laser_full = pd.DataFrame(laser_rows) if collect_context else None
        if collect_context:
            self.laser_full["energy_fraction_of_first_saved"] = (
                self.laser_full.optical_energy_mJ / self.laser_full.optical_energy_mJ.iloc[0]
            )
            self.laser_full["distance_from_entrance_um"] = (
                self.laser_full.laser_z_um - self.entrance_um
            )
        for table in (self.snapshots, self.beam, self.band, self.sensitivity, self.laser):
            table["distance_from_entrance_um"] = (
                table.iteration.map(self.snapshots.set_index("iteration").laser_z_um)
                - self.entrance_um
            )
        for table in (self.beam, self.band, self.sensitivity, self.laser):
            table["source_segment"] = table.iteration.map(
                self.snapshots.set_index("iteration").source_segment
            )

    def scope(self, origin="N_total", area="leading", threshold=20.0, compact=False):
        if area != "leading":
            raise ValueError("This diagnostic package only supports the leading bunch")
        return self.beam.loc[
            self.beam.origin.eq(origin)
            & self.beam.energy_min_MeV.eq(threshold)
            & self.beam.compact_only.eq(compact)
        ].copy()

    def source(self):
        return dict(
            label=self.label,
            original_run=str(getattr(self, "original", self.path)),
            extension_run=str(self.path),
            configuration=self.config,
            joined_indices=len(self.index),
            selected_iterations=self.chosen,
            complete=self.complete,
            selection="particle-defined leading bunch from combined near-axis K>=20 MeV charge; no wake/bucket selection",
        )
