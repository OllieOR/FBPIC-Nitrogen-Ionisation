"""Read the saved density, longitudinal wake and measured optical envelope."""

from dataclasses import dataclass

import numpy as np
from scipy.constants import c, e, epsilon_0, m_e
from scipy.ndimage import gaussian_filter1d
from scipy.signal import hilbert

from .bunch import BunchCut
from .measurements import first_bucket, mesh

MC2_MEV = m_e * c**2 / e / 1e6
XI_LABEL = "Position relative to the laser, ξ (µm)"
SPECIES = ("electrons", "nitrogen_electrons")


def shared_xi_limits(frames):
    """Return the longitudinal range sampled in every frame."""
    frames = tuple(frames)
    left = max(frame.xi[0] for frame in frames)
    right = min(frame.xi[-1] for frame in frames)
    if left >= right:
        raise ValueError(
            f"Wake panels at iterations {', '.join(str(f.iteration) for f in frames)} "
            "have no common longitudinal range."
        )
    return left, right


@dataclass
class Frame:
    iteration: int
    time_ps: float
    laser_um: float
    xi: np.ndarray
    r: np.ndarray
    ez: np.ndarray | None
    ne: np.ndarray | None
    ez_axis: np.ndarray
    a2: np.ndarray
    density: float
    beta: float
    bucket: tuple | None
    bucket_status: str
    laser_peak_at_edge: bool
    bunch: BunchCut | None = None

    def title(self, label):
        return f"{label} · iteration {self.iteration} · {self.time_ps:.3f} ps"


def on_axis(values, r):
    # The R8 model extrapolates the even radial profile in r².
    zero = np.flatnonzero(np.isclose(r, 0, rtol=0, atol=1e-10))
    if len(zero):
        return values[zero[0]]
    positive = np.flatnonzero(r > 0)
    if len(positive) < 2:
        raise ValueError("Need two positive radial cells for the on-axis field.")
    i, j = positive[:2]
    return (r[j] ** 2 * values[i] - r[i] ** 2 * values[j]) / (r[j] ** 2 - r[i] ** 2)


def profile(config, z_m):
    """Prescribed plateau composition, before release of the N K-shell electrons."""
    if "n_He" not in config:
        drop = (z_m - config["downramp_start"]) / config["downramp_length"]
        return config["n_e"] * (1 - (1 - config["lower_density_factor"]) * np.clip(drop, 0, 1))
    n_he, n_n = config["n_He"], config["n_N"]
    fraction = np.ones_like(z_m, dtype=float)
    if "nitrogen_full_end" in config:
        taper = (z_m - config["nitrogen_full_end"]) / config["nitrogen_taper_length"]
        fraction = 0.5 * (1 + np.cos(np.pi * np.clip(taper, 0, 1)))
        n_he = fraction * n_he + (1 - fraction) * config["n_He_accelerator"]
    return 2 * n_he + config["nitrogen_level_start"] * n_n * fraction


def read_frame(series, it, config, *, save_maps):
    ez, r, z = mesh(series, it, "E", "z", mode=0)

    def same_grid(name, coord=None, mode="all"):
        values, rr, zz = mesh(series, it, name, coord, mode=mode)
        if not np.array_equal(rr, r) or not np.array_equal(zz, z):
            raise ValueError(f"Iteration {it}: incompatible {name} and wake grids.")
        return values

    angle = config.get("theta_pol", 0.0)
    optical = np.cos(angle) * on_axis(same_grid("E", "x", mode=1), r)
    if abs(np.sin(angle)) > 1e-12:
        optical += np.sin(angle) * on_axis(same_grid("E", "y", mode=1), r)
    dz = np.median(np.diff(z)) * 1e-6
    if not np.allclose(np.diff(z) * 1e-6, dz, rtol=1e-6, atol=1e-15):
        raise ValueError(f"Iteration {it}: optical FFT needs a uniform longitudinal grid.")
    wavelength = config["lambda0"]
    k0 = 2 * np.pi / wavelength
    ratio = np.fft.rfftfreq(len(z), dz) * wavelength
    if ratio[-1] < 2.5:
        raise ValueError(f"Iteration {it}: optical filter is under-resolved.")
    spectrum = np.fft.rfft(optical - optical.mean())
    spectrum[(ratio < 0.25) | (ratio > 2.5)] = 0
    envelope = abs(hilbert(np.fft.irfft(spectrum, n=len(z))))
    peak = int(envelope.argmax())
    if envelope[peak] <= 0:
        raise ValueError(f"Iteration {it}: no measurable optical envelope.")
    peak_at_edge = min(peak, len(z) - 1 - peak) < 3
    a2 = gaussian_filter1d(0.5 * (envelope / (MC2_MEV * 1e6 * k0)) ** 2, 0.1e-6 / dz)

    laser = float(z[peak])
    xi = z - laser
    density = float(profile(config, laser * 1e-6))
    ncrit = epsilon_0 * m_e * (c * k0) ** 2 / e**2
    if not 0 < density < ncrit:
        raise ValueError(f"Iteration {it}: reference density is outside the underdense range.")
    beta = float(np.sqrt(1 - density / ncrit))
    ez_axis = on_axis(ez, r) / 1e9
    density_fields = (
        tuple(
            "rho_" + name
            for name in (
                SPECIES + (("second_nitrogen_electrons",) if "n_N_second" in config else ())
            )
        )
        if "n_He" in config
        else ("rho",)
    )
    ne = -sum(same_grid(name) for name in density_fields) / e if save_maps else None

    try:
        if peak_at_edge:
            raise ValueError("Optical envelope peak at the mesh edge.")
        bucket = first_bucket(xi, ez_axis, xi[0], xi[-1], density)
        status = "resolved"
    except ValueError as error:
        bucket = None
        status = str(error)
    index = np.flatnonzero(series.iterations == it)
    if len(index) != 1:
        raise ValueError(f"Iteration {it}: expected exactly one field snapshot.")
    return Frame(
        it,
        float(series.t[index[0]] * 1e12),
        laser,
        xi,
        r,
        ez / 1e9 if save_maps else None,
        ne,
        ez_axis,
        a2,
        density,
        beta,
        bucket,
        status,
        peak_at_edge,
    )
