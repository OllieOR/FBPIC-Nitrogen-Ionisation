"""Low-charge radial-gap rule from the four-way comparison."""

import numpy as np

from .bunch import MIN_EFFECTIVE_COUNT

NEAR_AXIS_UM = 2.0
RADIAL_BIN_UM = 0.25
MIN_GAP_UM = 1.0
MIN_INNER_FRACTION = 0.05


def low_charge_radial_gap(radius, charge, max_gap_charge):
    """Find the first weakly occupied 1 µm interval before any outer charge."""
    weights = charge[radius <= NEAR_AXIS_UM]
    if not np.any(weights > 0) or weights.sum() ** 2 < MIN_EFFECTIVE_COUNT * (weights @ weights):
        return None
    bins = np.floor(radius / RADIAL_BIN_UM).astype(int)
    charge_by_bin = np.bincount(bins, weights=charge)
    cumulative = np.r_[0., charge_by_bin.cumsum()]
    width = round(MIN_GAP_UM / RADIAL_BIN_UM)
    starts = np.arange(round(NEAR_AXIS_UM / RADIAL_BIN_UM), len(cumulative) - width)
    ends = starts + width
    inside = cumulative[starts]
    gap_charge = cumulative[ends] - inside
    last_occupied = np.flatnonzero(charge_by_bin > 0)[-1]
    min_inner = MIN_INNER_FRACTION * cumulative[-1]
    valid = np.flatnonzero((gap_charge <= max_gap_charge)
                           & (inside >= min_inner) & (ends <= last_occupied))
    if valid.size:
        i = valid[0]
        return float(starts[i] * RADIAL_BIN_UM), float(ends[i] * RADIAL_BIN_UM)
    return None
