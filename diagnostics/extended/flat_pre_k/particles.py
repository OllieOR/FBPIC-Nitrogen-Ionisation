"""Nitrogen populations, particle records and foremost snapshot markers."""

import h5py
import numpy as np
from scipy.constants import c, e, m_e

from .fields import MC2_MEV, SPECIES
from .measurements import component, edges, statistics

NITROGEN = SPECIES[1]


def foremost(data, frame):
    if frame.bucket is None:
        return np.empty(0, dtype=int)
    xi = data["z"] - frame.laser_um
    energy = MC2_MEV * (np.sqrt(1 + data["ux"]**2 + data["uy"]**2 + data["uz"]**2) - 1)
    low, high = frame.bucket
    rows = np.flatnonzero((xi >= low) & (xi <= high) & (np.hypot(data["x"], data["y"]) <= 2)
                          & (data["q"] > 0) & (energy >= 20) & (data["uz"] >= 1))
    order = np.lexsort((rows, -data["uz"][rows], -xi[rows]))
    return rows[order[:5]]


def load(group, *, with_ids=False, positions_only=False):
    n = len(group["weighting"])
    result = {"q": component(group["weighting"], n) * e * 1e12}
    for axis in ("z" if positions_only else "xyz"):
        position = component(group[f"position/{axis}"], n)
        offset = f"positionOffset/{axis}"
        if offset in group:
            position += component(group[offset], n)
        result[axis] = position * 1e6
        if not positions_only:
            result["u" + axis] = component(group[f"momentum/{axis}"], n) / (m_e * c)
    if with_ids:
        ids = np.asarray(group["id"][()]) if "id" in group else None
        if ids is not None and (ids.shape != (n,) or ids.dtype.kind not in "ui" or np.any(ids < 0)):
            raise ValueError(f"{group.name}: particle IDs must be nonnegative integers.")
        result["id"] = ids
    if any(not np.all(np.isfinite(v)) for k, v in result.items() if k != "id") or np.any(result["q"] < 0):
        raise ValueError(f"{group.name}: invalid particle data or charge weights.")
    if not positions_only:
        result["K"] = kinetic_energy(result)
    return result


def kinetic_energy(particles):
    momentum_sq = sum(particles["u" + axis]**2 for axis in "xyz")
    return MC2_MEV * (np.sqrt(1 + momentum_sq) - 1)


def saved_forward_maximum(group):
    n = len(group["weighting"])
    u = {f"u{axis}": component(group[f"momentum/{axis}"], n) / (m_e * c) for axis in "xyz"}
    keep = (component(group["weighting"], n) > 0) & (u["uz"] >= 1)
    energy = kinetic_energy(u)[keep]
    return float(energy.max()) if len(energy) else np.nan


def history_particles(path, iteration):
    with h5py.File(path, "r") as source:
        key = f"data/{iteration}/particles/{NITROGEN}"
        if key not in source:
            return dict(id=np.empty(0, np.uint64), q=np.empty(0), z=np.empty(0))
        return load(source[key], with_ids=True, positions_only=True)


def nitrogen_snapshot(path, iteration):
    with h5py.File(path, "r") as source:
        return load(source[f"data/{iteration}/particles/{NITROGEN}"], with_ids=True)


def snapshot_particles(path, frame, *, with_ids=False, inspect_peak=False, capture=None):
    with h5py.File(path, "r") as source:
        groups = source[f"data/{frame.iteration}/particles"]
        nitrogen = load(groups[NITROGEN], with_ids=with_ids or capture is not None)
        background_group = groups[SPECIES[0]]
        leader = None
        if capture is not None or (inspect_peak and frame.bucket is not None):
            background = load(background_group, with_ids=capture is not None)
            keep = (background["q"] > 0) & (background["uz"] >= 1.)
            background_max = float(background["K"][keep].max()) if keep.any() else np.nan
        else:
            background_max = saved_forward_maximum(background_group)
        if capture is not None:
            capture.observe(frame, (background, nitrogen))
        if inspect_peak and frame.bucket is not None:
            candidates = [first_bucket_leader(data, frame, groups[species], species)
                          for data, species in zip((background, nitrogen), SPECIES)]
            leader = max((row for row in candidates if row is not None),
                         key=lambda row: row["energy_MeV"], default=None)
    return nitrogen, background_max, leader


def forward_inside(particles, frame):
    z = particles["z"]
    bounds = edges(frame.xi) + frame.laser_um
    radius = np.hypot(particles["x"], particles["y"])
    return ((particles["q"] > 0) & (particles["uz"] >= 1) & (z >= bounds[0])
            & (z <= bounds[-1]) & (radius <= edges(frame.r)[-1]))


def first_bucket_selection(particles, frame):
    if frame.bucket is None:
        return np.zeros(len(particles["q"]), bool)
    xi = particles["z"] - frame.laser_um
    low, high = frame.bucket
    return forward_inside(particles, frame) & (xi >= low) & (xi <= high)


def first_bucket_leader(particles, frame, group, species):
    rows = np.flatnonzero(first_bucket_selection(particles, frame))
    if not len(rows):
        return None
    row = int(rows[np.argmax(particles["K"][rows])])
    track_id = str(int(group["id"][row])) if "id" in group else ""
    return dict(iteration=frame.iteration, species=species, id=track_id, row=row,
                weight_pC=float(particles["q"][row]), energy_MeV=float(particles["K"][row]),
                z_um=float(particles["z"][row]), xi_um=float(particles["z"][row]-frame.laser_um),
                r_um=float(np.hypot(particles["x"][row], particles["y"][row])))


def marker_points(nitrogen, frame):
    ids = nitrogen["id"]
    return [(int(ids[j]) if ids is not None else None, float(nitrogen["z"][j] - frame.laser_um),
             float(nitrogen["uz"][j]), int(j)) for j in foremost(nitrogen, frame)]


def beam_rows(nitrogen, background_max, frame):
    q, energy = nitrogen["q"], nitrogen["K"]
    core = np.hypot(nitrogen["x"], nitrogen["y"]) <= 2.
    first = first_bucket_selection(nitrogen, frame)
    base = dict(iteration=frame.iteration, time_ps=frame.time_ps, laser_z_um=frame.laser_um,
                selection_status="resolved" if frame.bucket is not None else "unresolved")
    rows = []
    for selection, cut in (("energetic", 5.), ("beam", 20.)):
        chosen = first & (energy >= cut)
        values = statistics(nitrogen, chosen)
        total = values["charge_pC"]
        compact = float(q[chosen & core].sum())
        if frame.bucket is None:
            values = dict.fromkeys(values, np.nan)
            compact = np.nan
        rows.append(dict(base, selection=selection, energy_cut_MeV=cut, **values,
                         compact_charge_pC=compact,
                         compact_fraction=compact / total if total > 0 else np.nan))
    saved = (q > 0) & (nitrogen["uz"] >= 1)
    nitrogen_max = float(energy[saved].max()) if saved.any() else np.nan
    maxima = dict(base,
                  first_bucket_maximum_K_MeV=float(energy[first].max()) if first.any() else np.nan,
                  maximum_saved_forward_K_MeV=float(np.fmax(nitrogen_max, background_max)))
    return rows, maxima
