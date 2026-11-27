"""Longitudinal selection for the main accelerated nitrogen bunch."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

BIN_UM = 0.10
SMOOTH_UM = 0.20
MIN_GAP_UM = 0.80
MAX_PADDING_UM = 4.0
MIN_EFFECTIVE_COUNT = 20


@dataclass
class BunchCut:
    status: str
    low: float = np.nan
    high: float = np.nan
    peak: float = np.nan
    gap_low: float = np.nan
    gap_high: float = np.nan
    front_gap_low: float = np.nan
    front_gap_high: float = np.nan
    gap_level: float = np.nan

    @property
    def resolved(self):
        return self.status == "resolved"


# Selection uses energetic near-axis particles only to locate the window.
# All saved radii and the requested energy threshold are used for beam metrics.
# Neither wakefield sign nor zero-crossings participate in the selection.
GAP_LEVELS = (0.025, 0.05, 0.10)
MIN_CORE_FRACTION = 0.02


def charge_profile(xi, weights, left, front, bin_width=BIN_UM):
    if front <= left:
        return np.array([left, left + bin_width]), np.zeros(1), np.zeros(1)
    cells = max(1, int(np.ceil((front - left) / bin_width)))
    edges = np.linspace(left, front, cells + 1)
    dx = edges[1] - edges[0]
    charge = np.histogram(xi, bins=edges, weights=weights)[0]
    smooth = gaussian_filter1d(charge, SMOOTH_UM / dx, mode="constant")
    return edges, charge / dx, smooth / dx


def _quiet_runs(quiet, edges):
    endpoints = np.flatnonzero(np.diff(np.r_[False, quiet, False]))
    return [
        (edges[lo], edges[hi])
        for lo, hi in endpoints.reshape(-1, 2)
        if edges[hi] - edges[lo] >= MIN_GAP_UM - 1e-9
    ]


def charge_gap(xi, weights, left, front, *, bin_width=BIN_UM):
    """Find the foremost significant compact energetic peak and its isolating gaps.

    Coordinates are relative to the optical peak, search all saved space behind
    the laser. A gap is a sustained low-density interval, not a field crossing.
    If ambiguity remains, explicitly fail rather than fill with all-forward charge.
    """
    xi, weights = np.asarray(xi), np.asarray(weights)
    keep = (xi >= left) & (xi <= front) & (weights > 0) & np.isfinite(xi) & np.isfinite(weights)
    xi, weights = xi[keep], weights[keep]
    if front <= left or not len(weights):
        return BunchCut("no energetic core")
    if weights.sum() ** 2 / np.square(weights).sum() < MIN_EFFECTIVE_COUNT:
        return BunchCut("insufficient effective core particles")
    edges, raw, charge = charge_profile(xi, weights, left, front, bin_width)
    strongest = charge.max()
    if strongest <= 0:
        return BunchCut("no resolved core peak")
    centres = (edges[:-1] + edges[1:]) / 2
    peaks, _ = find_peaks(
        np.r_[0.0, charge, 0.0], height=0.10 * strongest, prominence=0.08 * strongest
    )
    significant = []
    for peak in peaks - 1:
        local = weights[np.abs(xi - centres[peak]) <= 0.6]
        if (
            len(local)
            and local.sum() >= MIN_CORE_FRACTION * weights.sum()
            and local.sum() ** 2 / np.square(local).sum() >= MIN_EFFECTIVE_COUNT
        ):
            significant.append(peak)
    if not significant:
        return BunchCut("no significant core peak")
    peak = significant[-1]
    peak_xi = centres[peak]
    # Do not jump to a rear peak if the leading one lacks a defensible gap.
    for level in GAP_LEVELS:
        quiet = charge < level * charge[peak]
        rear = _quiet_runs(quiet[:peak], edges[: peak + 1])
        ahead = _quiet_runs(quiet[peak + 1 :], edges[peak + 1 :])
        if not rear or not ahead:
            continue
        gap_low, gap_high = rear[-1]
        front_low, front_high = ahead[0]
        low = gap_high - min((gap_high - gap_low) / 2, MAX_PADDING_UM)
        high = front_low + min((front_high - front_low) / 2, MAX_PADDING_UM)
        if not low < peak_xi < high:
            continue
        return BunchCut(
            "resolved", low, high, peak_xi, gap_low, gap_high, front_low, front_high, level
        )
    return BunchCut("no isolated leading peak (charge gaps unresolved)", peak=peak_xi)


def figure_of_merit(values):
    """Use the charge-weighted mean kinetic energy and relative RMS energy spread."""
    energy = values["mean_K_MeV"]
    delta = values["relative_rms_spread"]
    emittance = np.sqrt(
        values["normalised_emittance_x_mm_mrad"] * values["normalised_emittance_y_mm_mrad"]
    )
    score = np.nan
    if values["effective_macroparticles"] >= MIN_EFFECTIVE_COUNT and delta > 0 and emittance > 0:
        score = values["charge_pC"] * energy / (emittance * delta)
    return dict(
        geometric_mean_normalised_emittance_mm_mrad=emittance, F_mean_pC_MeV_per_mm_mrad=score
    )
