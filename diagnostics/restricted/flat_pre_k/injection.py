"""Prescribed composition, cohort histories and first observations in the wake."""

import numpy as np
import pandas as pd

from .fields import SPECIES
from .particles import first_bucket_selection, forward_inside, history_particles

CAPTURE_CUTS_MEV = (5., 20.)
CAPTURE_INTERVAL_STEPS = 200


def density_table(config):
    entrance = config["p_zmin"]
    z = entrance + np.linspace(0., 165e-6, 661)
    rise = np.clip((z - entrance) / config["ramp_length"], 0, 1)
    ramp = np.sin(.5 * np.pi * rise)**2
    fraction = np.ones_like(z)
    if "nitrogen_full_end" in config:
        taper = (z - config["nitrogen_full_end"]) / config["nitrogen_taper_length"]
        fraction = .5 * (1 + np.cos(np.pi * np.clip(taper, 0, 1)))
    n = ramp * config["n_N"] * fraction
    he = ramp * (config["n_He"] * fraction + config.get("n_He_accelerator", config["n_He"]) * (1 - fraction))
    return dict(z_um=z * 1e6, nitrogen_nuclei_m3=n, helium_nuclei_m3=he,
                initially_free_ne_m3=config["helium_level_start"] * he + config["nitrogen_level_start"] * n,
                pre_K_ne_m3=2 * he + config["nitrogen_level_start"] * n,
                fully_stripped_ne_m3=2 * he + 7 * n)


def cohort(nitrogen, frame, histories, period, laser_positions):
    through_seed = [it for it in sorted(histories) if it <= frame.iteration]
    if not through_seed:
        raise ValueError("No unfiltered nitrogen histories through the cohort selection.")
    missing = set(range(0, frame.iteration + 1, period)) - set(through_seed)
    if missing:
        raise ValueError(f"Unfiltered nitrogen history is missing regular iteration {min(missing)}.")
    if nitrogen["id"] is None or len(np.unique(nitrogen["id"])) != len(nitrogen["id"]):
        raise ValueError("Nitrogen IDs are unavailable or duplicated at the cohort selection.")
    keep = forward_inside(nitrogen, frame) & (nitrogen["z"] < frame.laser_um) & (nitrogen["K"] >= 5.)
    order = np.argsort(nitrogen["id"][keep])
    ids = nitrogen["id"][keep][order].astype(np.uint64)
    q, energy = (nitrogen[name][keep][order] for name in ("q", "K"))
    first_it = np.full(len(ids), -1, int)
    first_z = np.full(len(ids), np.nan)
    rows = []
    for it in through_seed:
        path, time = histories[it]
        data = history_particles(path, it)
        raw = data["id"]
        if raw is None:
            raise ValueError(f"Missing nitrogen IDs in unfiltered iteration {it}.")
        raw = raw.astype(np.uint64, copy=False)
        if len(np.unique(raw)) != len(raw):
            raise ValueError(f"Duplicate nitrogen IDs in unfiltered iteration {it}.")
        locations = np.searchsorted(ids, raw)
        hit = locations < len(ids)
        hit[hit] &= ids[locations[hit]] == raw[hit]
        indices = locations[hit]
        if not np.allclose(data["q"][hit], q[indices], rtol=1e-7, atol=1e-12):
            raise ValueError(f"Nitrogen cohort weights changed at iteration {it}.")
        new = first_it[indices] < 0
        first_it[indices[new]] = it
        first_z[indices[new]] = data["z"][hit][new]
        rows.append(dict(iteration=it, time_ps=time*1e12, laser_z_um=laser_positions.get(it, np.nan),
                         Q_recorded_pC=float(q[indices].sum()),
                         Q_first_observed_pC=float(q[indices[new]].sum()),
                         Q_cumulative_observed_pC=float(q[first_it >= 0].sum())))
    return dict(id=ids, charge_pC=q, K_at_selection_MeV=energy, first_iteration=first_it,
                first_z_um=first_z, left_censored=first_it == through_seed[0]), rows


class FirstBucketCapture:
    """Count each species and particle ID once for each energy cut."""

    def __init__(self, period, entrance_um):
        self.period = period
        self.entrance_um = entrance_um
        self.seen = {(species, cut): {} for species in SPECIES for cut in CAPTURE_CUTS_MEV}
        self.last_usable = dict.fromkeys(self.seen)
        self.rows = []

    def observe(self, frame, populations):
        for species, particles in zip(SPECIES, populations, strict=True):
            if frame.bucket is None:
                in_wake = forward_inside(particles, frame) & (particles["z"] < frame.laser_um)
            else:
                in_wake = first_bucket_selection(particles, frame)
            raw_ids = particles["id"]
            duplicates = np.empty(0, dtype=np.uint64)
            if raw_ids is not None and frame.bucket is not None:
                if np.any(in_wake & (particles["K"] >= min(CAPTURE_CUTS_MEV))):
                    ids, counts = np.unique(raw_ids, return_counts=True)
                    duplicates = ids[counts > 1]
            for cut in CAPTURE_CUTS_MEV:
                selected = in_wake & (particles["K"] >= cut)
                if not selected.any():
                    candidates = ()
                elif frame.bucket is None:
                    self.record(frame, species, cut, None, "unresolved bucket")
                    continue
                elif raw_ids is None:
                    self.record(frame, species, cut, None, "missing IDs")
                    continue
                elif np.intersect1d(duplicates, raw_ids[selected]).size:
                    self.record(frame, species, cut, None, "ambiguous IDs")
                    continue
                else:
                    candidates = zip(raw_ids[selected].tolist(), particles["q"][selected].tolist(), strict=True)
                self.record(frame, species, cut, candidates)

    def record(self, frame, species, cut, candidates, status="measured"):
        key = species, cut
        previous = self.last_usable[key]
        first = {}
        if candidates is not None:
            seen = self.seen[key]
            for identity, weight in candidates:
                if identity not in seen:
                    first[identity] = weight
                elif abs(seen[identity] - weight) > 1e-7 * weight:
                    status, candidates = "particle weight changed", None
                    break
            if candidates is not None:
                seen.update(first)
        if candidates is None:
            self.last_usable[key] = None
            charge, count, censored = np.nan, np.nan, np.nan
        else:
            self.last_usable[key] = frame.iteration
            charge, count, censored = sum(first.values()), len(first), 0.
            if previous != frame.iteration - self.period:
                status = "no usable preceding snapshot"
                charge, count, censored = np.nan, np.nan, charge
        self.rows.append(dict(iteration=frame.iteration,
                              laser_distance_um=frame.laser_um - self.entrance_um,
                              species=species, threshold_MeV=cut, new_particles=count,
                              newly_qualified_pC=charge, censored_pC=censored, status=status))

    def intervals(self, snapshots):
        records = pd.DataFrame(self.rows)
        snapshots = snapshots.loc[~snapshots.laser_peak_at_edge]
        rows = []
        for cut in CAPTURE_CUTS_MEV:
            charge = records[records.threshold_MeV.eq(cut)].pivot(
                index="iteration", columns="species", values="newly_qualified_pC")
            for end in range(CAPTURE_INTERVAL_STEPS, int(records.iteration.max()) + 1, CAPTURE_INTERVAL_STEPS):
                steps = range(end - CAPTURE_INTERVAL_STEPS + self.period, end + 1, self.period)
                block = charge.reindex(steps)
                totals = block.sum(min_count=len(steps))
                x = float(snapshots.at[end, "distance_from_entrance_um"]) if end in snapshots.index else np.nan
                rows.append(dict(interval_start_iteration=end - CAPTURE_INTERVAL_STEPS,
                                 interval_end_iteration=end, laser_distance_um=x, threshold_MeV=cut,
                                 all_electrons_pC=float(totals.sum(min_count=len(SPECIES))),
                                 nitrogen_electrons_pC=float(totals[SPECIES[1]])))
        return records, pd.DataFrame(rows, columns=("interval_start_iteration", "interval_end_iteration",
                                                    "laser_distance_um", "threshold_MeV", "all_electrons_pC",
                                                    "nitrogen_electrons_pC"))
