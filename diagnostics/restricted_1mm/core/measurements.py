"""Beam statistics and field/particle readers shared with the ionisation analysis."""

import h5py
import numpy as np
from scipy.constants import c, e, epsilon_0, m_e
from scipy.ndimage import gaussian_filter1d


def first_bucket(xi_um, ez_gvm, grid_low_um, grid_high_um, reference_ne_m3):
    """Nearest complete period between robust negative-to-positive Ez crossings."""
    xi, ez = np.asarray(xi_um, float), np.asarray(ez_gvm, float)
    dz = float(np.median(np.diff(xi)))
    if dz <= 0 or not np.allclose(np.diff(xi), dz, rtol=1.0e-6, atol=1.0e-9):
        raise ValueError("Common wake selection requires uniform longitudinal cells.")
    smooth = gaussian_filter1d(ez, 0.2 / dz, mode="nearest")
    amplitude = float(np.max(abs(smooth[xi < 0]), initial=0.0))
    if amplitude <= 0 or not np.isfinite(amplitude):
        raise ValueError("No longitudinal wake resolved behind the laser.")
    period = 2 * np.pi * c * np.sqrt(epsilon_0 * m_e / (reference_ne_m3 * e * e)) * 1.0e6
    roots = []
    for j in np.flatnonzero((smooth[:-1] <= 0) & (smooth[1:] > 0))[::-1]:
        root = float(xi[j] - smooth[j] * dz / (smooth[j + 1] - smooth[j]))
        left = smooth[(xi >= root - period / 8) & (xi < root)]
        right = smooth[(xi > root) & (xi <= root + period / 8)]
        if root >= 0 or not len(left) or not len(right):
            continue
        if left.min() >= -0.03 * amplitude or right.max() <= 0.03 * amplitude:
            continue
        if roots and roots[-1] - root < period / 4:
            continue
        roots.append(root)
    if len(roots) < 2:
        raise ValueError("First complete wake period is not resolved in the saved field window.")
    high, low = roots[:2]
    if low < grid_low_um or high > min(0.0, grid_high_um) or high <= low:
        raise ValueError("The first wake period is clipped by the saved field window.")
    return low, high


def moment(values, q):
    values, q = np.asarray(values, np.longdouble), np.asarray(q, np.longdouble)
    if q.sum() <= 0:
        return np.nan, np.nan
    mean = np.sum(q * values) / q.sum()
    return float(mean), float(np.sqrt(np.sum(q * (values - mean) ** 2) / q.sum()))


def emittance(position_um, u, q):
    if len(q) < 2 or np.sum(q) <= 0:
        return np.nan
    x, u, q = (np.asarray(a, np.longdouble) for a in (position_um, u, q))
    x, u = x - np.sum(q * x) / q.sum(), u - np.sum(q * u) / q.sum()
    xx, uu, xu = (np.sum(q * a) / q.sum() for a in (x * x, u * u, x * u))
    return float(np.sqrt(max(np.longdouble(0.0), xx * uu - xu * xu)))


def statistics(data, keep):
    q, energy = data["q"][keep], data["K"][keep]
    Q = float(q.sum())
    mean, sigma = moment(energy, q)
    result = dict(
        N_macroparticles=int(keep.sum()),
        effective_macroparticles=float(Q * Q / np.sum(q * q)) if Q > 0 else 0.0,
        charge_pC=Q,
        mean_K_MeV=mean,
        rms_spread_MeV=sigma,
        relative_rms_spread=sigma / mean if mean > 0 else np.nan,
        maximum_K_MeV=float(energy.max()) if len(energy) else np.nan,
    )
    for axis in "xy":
        x, u = data[axis][keep], data["u" + axis][keep]
        result[f"rms_{axis}_um"] = moment(x, q)[1]
        result[f"rms_divergence_{axis}_mrad"] = moment(np.arctan2(u, data["uz"][keep]) * 1000, q)[1]
        result[f"normalised_emittance_{axis}_mm_mrad"] = emittance(x, u, q)
    return result


def file_index(folder):
    index = {}
    if not folder.is_dir():
        return index
    paths = sorted({*folder.glob("*.h5"), *folder.glob("*.hdf5")})
    for path in paths:
        with h5py.File(path, "r") as handle:
            if "data" not in handle:
                raise ValueError(f"{path}: expected FBPIC /data iteration groups.")
            for key, group in handle["data"].items():
                it = int(key)
                if it in index:
                    raise ValueError(f"Duplicate iteration {it} in {folder}.")
                index[it] = (
                    path,
                    float(group.attrs["time"]) * float(group.attrs.get("timeUnitSI", 1.0)),
                )
    return index


def component(node, n, indices=None):
    """Read a standard openPMD scalar/component, including constant records."""
    if isinstance(node, h5py.Dataset):
        data = np.asarray(node[()])
        if data.shape != (n,):
            raise ValueError(f"{node.name}: expected {n} particle values.")
        if indices is not None:
            data = data[indices]
    else:
        if "value" not in node.attrs:
            raise ValueError(f"{node.name}: unsupported constant record.")
        shape = np.asarray(node.attrs.get("shape", [n])).reshape(-1)
        # FBPIC writes positionOffset as shape=[1], a broadcast constant,
        # including for empty species. Other writers use shape=[N].
        if len(shape) != 1 or int(shape[0]) not in (1, n):
            raise ValueError(f"{node.name}: inconsistent constant-record shape.")
        data = np.full(n if indices is None else len(indices), node.attrs["value"])
    return np.asarray(data, float) * float(node.attrs.get("unitSI", 1.0))


def optical_masks(z, wavelength):
    dz = float(np.mean(np.diff(z)))
    if not np.allclose(np.diff(z), dz, rtol=1.0e-7, atol=1.0e-15):
        raise ValueError("The optical filter needs uniformly spaced longitudinal cells.")
    ratio = np.fft.fftfreq(len(z), dz) * wavelength
    if 0.5 / dz * wavelength < 2.5:
        raise ValueError("The saved grid does not resolve the optical filter upper cutoff.")
    return {
        name: (ratio >= low) & (ratio <= 2.5)
        for name, low in [("main", 0.25), ("wide", 0.15), ("strict", 0.40)]
    }


def mesh(series, iteration, field, coord=None, mode="all", theta=0.0):
    args = dict(field=field, iteration=int(iteration), m=mode, theta=theta)
    if coord is not None:
        args["coord"] = coord
    values, info = series.get_field(**args)
    values, r, z = np.asarray(values, float), np.asarray(info.r, float), np.asarray(info.z, float)
    if getattr(info, "axes", {}).get(0) == "z" or (
        values.shape == (len(z), len(r)) and values.shape != (len(r), len(z))
    ):
        values = values.T
    if (
        values.shape != (len(r), len(z))
        or min(values.shape) < 2
        or np.any(np.diff(r) <= 0)
        or np.any(np.diff(z) <= 0)
        or not np.all(np.isfinite(values))
    ):
        raise ValueError(f"Invalid comparison field grid at {iteration}.")
    return values, r * 1.0e6, z * 1.0e6


def edges(x):
    return np.r_[x[0] - 0.5 * (x[1] - x[0]), 0.5 * (x[:-1] + x[1:]), x[-1] + 0.5 * (x[-1] - x[-2])]
