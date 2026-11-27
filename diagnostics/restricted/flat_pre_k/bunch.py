"""Longitudinal selection for the main accelerated nitrogen bunch."""

from dataclasses import dataclass

import numpy as np
from scipy.constants import c, e, epsilon_0, m_e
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

    @property
    def resolved(self):
        return self.status == "resolved"


def search_limit(front, grid_left, density):
    plasma_wavelength_um = 2 * np.pi * c * np.sqrt(epsilon_0 * m_e / (density * e**2)) * 1e6
    return max(grid_left, front - 2 * plasma_wavelength_um)


def rear_gap(xi, weights, front, grid_left, density, *, bin_width=BIN_UM):
    """Use the first sustained longitudinal charge minimum behind the leading core peak."""
    if not len(weights):
        return BunchCut("no energetic core")
    if weights.sum()**2 / np.square(weights).sum() < MIN_EFFECTIVE_COUNT:
        return BunchCut("insufficient effective core particles")

    left = search_limit(front, grid_left, density)
    if front <= left:
        return BunchCut("empty wake search interval")
    cells = max(1, int(np.ceil((front - left) / bin_width)))
    edges = np.linspace(left, front, cells + 1)
    dx = edges[1] - edges[0]
    charge, _ = np.histogram(xi, bins=edges, weights=weights)
    charge = gaussian_filter1d(charge, SMOOTH_UM / dx, mode="constant")
    strongest = charge.max()
    if strongest <= 0:
        return BunchCut("no resolved core peak")
    peaks, _ = find_peaks(np.r_[0., charge, 0.], height=.25 * strongest,
                          prominence=.12 * strongest)
    if not len(peaks):
        return BunchCut("no resolved core peak")
    peak = peaks[-1] - 1
    peak_xi = (edges[peak] + edges[peak + 1]) / 2
    quiet = charge[:peak] < .025 * charge[peak]
    endpoints = np.flatnonzero(np.diff(np.r_[False, quiet, False]))
    for low, high in endpoints.reshape(-1, 2)[::-1]:
        gap_low, gap_high = edges[low], edges[high]
        if gap_high - gap_low >= MIN_GAP_UM:
            rear = gap_high - min((gap_high - gap_low) / 2, MAX_PADDING_UM)
            return BunchCut("resolved", rear, front, peak_xi, gap_low, gap_high)
    return BunchCut("no resolved rear gap", peak=peak_xi)


def figure_of_merit(values):
    """Use maximum kinetic energy and normalise the RMS spread by that energy."""
    energy = values["maximum_K_MeV"]
    spread = values["rms_spread_MeV"]
    emittance = np.sqrt(values["normalised_emittance_x_mm_mrad"]
                        * values["normalised_emittance_y_mm_mrad"])
    delta = spread / energy if energy > 0 else np.nan
    score = np.nan
    if values["effective_macroparticles"] >= MIN_EFFECTIVE_COUNT and delta > 0 and emittance > 0:
        score = values["charge_pC"] * energy / (emittance * delta)
    return dict(delta_E_over_E_peak=delta, F_pC_MeV_per_mm_mrad=score)
