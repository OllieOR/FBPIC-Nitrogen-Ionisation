"""Optical-band field energy, spot radius and peak field from the ionisation analysis."""

import numpy as np
from scipy.constants import c, e, epsilon_0, m_e, mu_0

from .measurements import edges, mesh, optical_masks


def laser_measure(series, frame, config):
    """All-mode optical E/B energy with cylindrical cell areas and Parseval check.

    Signed-r samples supply opposite azimuths. 2*Nm angular samples suffice
    for the energy and centroid moments of the saved cylindrical modes.
    Optical analytic fields use eps0/4 and 1/(4 mu0) for averaged energy.
    """
    iteration = frame.iteration
    nmodes = int(config["Nm"])
    nplanes = max(2, nmodes)
    bands = {name: 0.0 for name in ("main", "wide", "strict")}
    profile = r2 = xm = ym = None
    r = z = area = band = None
    radial_edge_energy = 0.0
    amplitude = 0.0
    for angle in np.arange(nplanes) * np.pi / nplanes:
        density = None
        electric = {}
        for field in ("E", "B"):
            coefficient = epsilon_0 / 4 if field == "E" else 1 / (4 * mu_0)
            for coord in "xyz":
                values, rr, zz = mesh(series, iteration, field, coord, theta=float(angle))
                rr, zz = rr * 1e-6, zz * 1e-6
                if profile is None:
                    r, z = rr, zz
                    dr, dz = np.mean(np.diff(r)), float(np.mean(np.diff(z)))
                    if not np.allclose(
                        np.diff(r), dr, rtol=1.0e-7, atol=1.0e-15
                    ) or not np.allclose(r, -r[::-1], rtol=1.0e-7, atol=1.0e-15):
                        raise ValueError(
                            "Optical integration needs a uniform symmetric signed-r grid."
                        )
                    area = np.pi / nplanes * 0.5 * abs(np.diff(edges(r) ** 2))
                    band = optical_masks(z, config["lambda0"])
                    profile, r2, xm, ym = [np.zeros(len(z)) for _ in range(4)]
                if not np.array_equal(r, rr) or not np.array_equal(z, zz):
                    raise ValueError("Laser E/B components have different grids.")
                spectrum = np.fft.fft(values, axis=1)
                spectral_energy = (
                    4
                    * coefficient
                    * dz
                    / len(z)
                    * np.sum(area[:, None] * abs(spectrum) ** 2, axis=0)
                )
                for name, mask in band.items():
                    bands[name] += float(spectral_energy[mask].sum())
                spectrum[:, ~band["main"]] = 0
                optical = np.fft.ifft(2 * spectrum, axis=1)
                contribution = coefficient * abs(optical) ** 2
                density = contribution if density is None else density + contribution
                if field == "E" and coord in "xy":
                    electric[coord] = optical
        pol = float(config.get("theta_pol", 0.0))
        amplitude = max(
            amplitude, float(abs(electric["x"] * np.cos(pol) + electric["y"] * np.sin(pol)).max())
        )
        weighted = density * area[:, None]
        profile += weighted.sum(axis=0)
        r2 += (weighted * r[:, None] ** 2).sum(axis=0)
        xm += (weighted * r[:, None] * np.cos(angle)).sum(axis=0)
        ym += (weighted * r[:, None] * np.sin(angle)).sum(axis=0)
        radial_edge_energy += float(weighted[abs(r) >= 0.9 * max(abs(edges(r)))].sum() * dz)
    energy = float(profile.sum() * dz)
    if (
        not np.isfinite(energy)
        or energy <= 0
        or not np.isclose(energy, bands["main"], rtol=1.0e-10, atol=0)
    ):
        raise ValueError(f"Iteration {iteration}: optical energy failed positivity/Parseval check.")
    peak = int(np.argmax(profile))
    xbar, ybar = xm[peak] / profile[peak], ym[peak] / profile[peak]
    variance = r2[peak] / profile[peak] - xbar * xbar - ybar * ybar
    near_z = np.minimum(z - edges(z)[0], edges(z)[-1] - z) < 2.0e-6
    radial_fraction = radial_edge_energy / energy
    longitudinal_fraction = float(profile[near_z].sum() * dz / energy)
    return dict(
        iteration=int(iteration),
        time_ps=frame.time_ps,
        laser_z_um=frame.laser_um,
        optical_energy_mJ=energy * 1000,
        wide_band_energy_mJ=bands["wide"] * 1000,
        strict_band_energy_mJ=bands["strict"] * 1000,
        relative_cutoff_spread=(bands["wide"] - bands["strict"]) / energy,
        spot_radius_um=float(np.sqrt(2 * max(0.0, variance)) * 1.0e6),
        energy_profile_peak_z_um=float(z[peak] * 1.0e6),
        centroid_x_um=float(xbar * 1.0e6),
        centroid_y_um=float(ybar * 1.0e6),
        a_E_input_frequency=amplitude * e / (m_e * c * (2 * np.pi * c / config["lambda0"])),
        radial_edge_energy_fraction=radial_fraction,
        longitudinal_edge_energy_fraction=longitudinal_fraction,
        boundary_flag=bool(
            max(radial_fraction, longitudinal_fraction) >= 0.01 or frame.laser_peak_at_edge
        ),
    )
