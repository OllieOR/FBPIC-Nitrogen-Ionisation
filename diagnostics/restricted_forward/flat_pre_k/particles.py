"""Nitrogen populations, particle records and foremost snapshot markers."""

import h5py
import numpy as np
from scipy.constants import c, e, m_e

from .bunch import BunchCut, figure_of_merit, rear_gap, search_limit
from .band import band_metrics, missing_metrics
from .fields import MC2_MEV, SPECIES
from .measurements import component, edges, statistics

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


def history_particles(path, iteration):
    with h5py.File(path, "r") as source:
        key = f"data/{iteration}/particles/{NITROGEN}"
        if key not in source:
            return dict(id=np.empty(0, np.uint64), q=np.empty(0), z=np.empty(0))
        return load(source[key], with_ids=True, positions_only=True)


def nitrogen_snapshot(path, iteration):
    with h5py.File(path, "r") as source:
        return load(source[f"data/{iteration}/particles/{NITROGEN}"], with_ids=True)


def snapshot_particles(path, frame, capture):
    with h5py.File(path, "r") as source:
        groups = source[f"data/{frame.iteration}/particles"]
        nitrogen = load(groups[NITROGEN], with_ids=True)
        frame.bunch = detect_bunch(nitrogen, frame)
        background = load(groups[SPECIES[0]], with_ids=True) if frame.bunch.resolved else None
        capture.observe(frame, (background, nitrogen))
    return nitrogen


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
    if frame.bucket is None:
        return BunchCut("unresolved wake front")
    front = frame.bucket[1]
    xi = nitrogen["z"] - frame.laser_um
    left = search_limit(front, frame.xi[0], frame.density)
    near = forward_inside(nitrogen, frame) & (xi >= left) & (xi <= front) & (nitrogen["K"] >= 20)
    if not near.any():
        return BunchCut("no eligible energetic nitrogen")
    core = near & (np.hypot(nitrogen["x"], nitrogen["y"]) <= 2)
    return rear_gap(xi[core], nitrogen["q"][core], front, frame.xi[0], frame.density)


def bunch_selection(nitrogen, frame, rear_shift=0.0):
    cut = frame.bunch
    if not cut.resolved:
        return np.zeros(len(nitrogen["q"]), bool)
    xi = nitrogen["z"] - frame.laser_um
    return forward_inside(nitrogen, frame) & (xi >= cut.low + rear_shift) & (xi <= cut.high)


def marker_points(nitrogen, frame):
    ids = nitrogen["id"]
    return [
        (
            int(ids[j]) if ids is not None else None,
            float(nitrogen["z"][j] - frame.laser_um),
            float(nitrogen["uz"][j]),
            int(j),
        )
        for j in foremost(nitrogen, frame)
    ]


def beam_row(nitrogen, frame):
    core = np.hypot(nitrogen["x"], nitrogen["y"]) <= 2.0
    chosen = bunch_selection(nitrogen, frame)
    values = statistics(nitrogen, chosen)
    compact = float(nitrogen["q"][chosen & core].sum())
    if not frame.bunch.resolved:
        values = dict.fromkeys(values, np.nan)
        compact = np.nan
    charge = values["charge_pC"]
    return dict(
        iteration=frame.iteration,
        time_ps=frame.time_ps,
        laser_z_um=frame.laser_um,
        selection_status=frame.bunch.status,
        selection="leading_bunch",
        min_uz=1.0,
        **values,
        **figure_of_merit(values),
        **(band_metrics(nitrogen, chosen) if frame.bunch.resolved else missing_metrics()),
        compact_charge_pC=compact,
        compact_fraction=compact / charge if charge > 0 else np.nan,
    )


def rear_cut_sensitivity(nitrogen, frame):
    if not frame.bunch.resolved:
        return []
    compact = np.hypot(nitrogen["x"], nitrogen["y"]) <= 2.0
    cases = (
        ("wake period", first_bucket_selection(nitrogen, frame)),
        ("rear cut −0.5 µm", bunch_selection(nitrogen, frame, -0.5)),
        ("rear cut +0.5 µm", bunch_selection(nitrogen, frame, 0.5)),
    )
    rows = []
    for label, selected in cases:
        values = statistics(nitrogen, selected)
        rows.append(
            dict(
                iteration=frame.iteration,
                laser_z_um=frame.laser_um,
                selection=label,
                **values,
                **figure_of_merit(values),
                **band_metrics(nitrogen, selected),
                compact_charge_pC=nitrogen["q"][selected & compact].sum(),
            )
        )
    return rows
