"""Density profile and sampled first observations at the cohort landmark."""

import numpy as np

from .particles import bunch_selection, history_particles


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
    if not frame.bunch.resolved:
        raise ValueError("The leading-bunch window is unresolved at cohort selection.")
    keep = bunch_selection(nitrogen, frame)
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
