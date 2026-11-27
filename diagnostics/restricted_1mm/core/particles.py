"""Nitrogen populations, particle records and foremost snapshot markers."""

import numpy as np
from scipy.constants import c, e, m_e

from .bunch import BunchCut, charge_gap
from .fields import MC2_MEV, SPECIES
from .measurements import component, edges

NITROGEN = SPECIES[1]


def foremost(data, frame):
    xi = data["z"] - frame.laser_um
    rows = np.flatnonzero(bunch_selection(data, frame) & (np.hypot(data["x"], data["y"]) <= 2))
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
    if any(not np.all(np.isfinite(v)) for k, v in result.items() if k != "id") or np.any(
        result["q"] < 0
    ):
        raise ValueError(f"{group.name}: invalid particle data or charge weights.")
    if not positions_only:
        result["K"] = kinetic_energy(result)
    return result


def kinetic_energy(particles):
    momentum_sq = sum(particles["u" + axis] ** 2 for axis in "xyz")
    return MC2_MEV * (np.sqrt(1 + momentum_sq) - 1)


def forward_inside(particles, frame):
    z = particles["z"]
    bounds = edges(frame.xi) + frame.laser_um
    radius = np.hypot(particles["x"], particles["y"])
    return (
        (particles["q"] > 0)
        & (particles["uz"] >= 1)
        & (z >= bounds[0])
        & (z <= bounds[-1])
        & (radius <= edges(frame.r)[-1])
    )


def first_bucket_selection(particles, frame):
    if frame.bucket is None:
        return np.zeros(len(particles["q"]), bool)
    xi = particles["z"] - frame.laser_um
    low, high = frame.bucket
    return forward_inside(particles, frame) & (xi >= low) & (xi <= high)


def detect_bunch(nitrogen, frame):
    if getattr(frame, "laser_peak_at_edge", False):
        return BunchCut("optical peak at mesh edge")
    xi = nitrogen["z"] - frame.laser_um
    left, front = float(frame.xi[0]), min(0.0, float(frame.xi[-1]))
    near = forward_inside(nitrogen, frame) & (xi >= left) & (xi <= front) & (nitrogen["K"] >= 20)
    core = near & (np.hypot(nitrogen["x"], nitrogen["y"]) <= 2)
    return charge_gap(xi[core], nitrogen["q"][core], left, front)


def bunch_selection(nitrogen, frame, rear_shift=0.0, front_shift=0.0):
    cut = frame.bunch
    if not cut.resolved:
        return np.zeros(len(nitrogen["q"]), bool)
    xi = nitrogen["z"] - frame.laser_um
    return (
        forward_inside(nitrogen, frame)
        & (xi >= cut.low + rear_shift)
        & (xi <= cut.high + front_shift)
    )


def nitrogen_snapshot(path, iteration):
    import h5py

    with h5py.File(path, "r") as source:
        return load(source[f"data/{iteration}/particles/{NITROGEN}"], with_ids=True)


def history_particles(path, iteration):
    import h5py

    with h5py.File(path, "r") as source:
        group = source.get(f"data/{iteration}/particles/{NITROGEN}")
        if group is None:
            return {"id": np.empty(0, np.uint64), "q": np.empty(0), "z": np.empty(0)}
        return load(group, with_ids=True, positions_only=True)
