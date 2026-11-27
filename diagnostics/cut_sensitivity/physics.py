"""OpenPMD particle readers and charge-weighted diagnostics.

Conventions deliberately match flat_pre_k.measurements and particles from the
user's existing restricted-comparison diagnostics. This module is independent
of those imports so the patch does not modify existing scripts.
"""

from __future__ import annotations

from pathlib import Path
import h5py
import numpy as np
from scipy.constants import c, e, m_e

MC2_MEV = m_e * c * c / (e * 1e6)


def record(node, n):
    """Read an openPMD scalar array or a broadcast constant record in SI."""
    if isinstance(node, h5py.Dataset):
        arr = np.asarray(node[()])
        if arr.shape != (n,):
            raise ValueError(f"{node.name} has shape {arr.shape}; expected ({n},)")
    else:
        if "value" not in node.attrs:
            raise ValueError(f"{node.name}: unsupported constant particle record")
        shape = np.asarray(node.attrs.get("shape", [n])).reshape(-1)
        if len(shape) != 1 or int(shape[0]) not in (1, n):
            raise ValueError(f"{node.name}: invalid constant-record shape {shape}")
        arr = np.full(n, node.attrs["value"])
    return np.asarray(arr, dtype=np.float64) * float(node.attrs.get("unitSI", 1))


def find_snapshots(folder: Path, species="nitrogen_electrons"):
    """Index only files which contain a complete saved nitrogen-particle record."""
    if not folder.is_dir():
        raise FileNotFoundError(f"Particle diagnostic directory not found: {folder}")
    out = {}
    for path in sorted(set(folder.glob("*.h5")) | set(folder.glob("*.hdf5"))):
        with h5py.File(path, "r") as f:
            for key, group in f.get("data", {}).items():
                if f"particles/{species}" not in group:
                    continue
                step = int(key)
                if step in out:
                    raise ValueError(f"Duplicate nitrogen snapshot {step} in {folder}")
                out[step] = path
    return out


def read_nitrogen(path: Path, step: int, species="nitrogen_electrons"):
    """Returns x,y,z in micrometres, u=p/mc and q in positive pC."""
    with h5py.File(path, "r") as f:
        group = f[f"data/{step}/particles/{species}"]
        n = len(group["weighting"])
        output = {"q": record(group["weighting"], n) * e * 1e12}
        for ax in "xyz":
            pos = record(group[f"position/{ax}"], n)
            if f"positionOffset/{ax}" in group:
                pos += record(group[f"positionOffset/{ax}"], n)
            output[ax] = pos * 1e6
            output["u" + ax] = record(group[f"momentum/{ax}"], n) / (m_e * c)
        u2 = sum(output["u" + ax] ** 2 for ax in "xyz")
        output["K"] = MC2_MEV * np.expm1(0.5 * np.log1p(u2))
    if np.any(output["q"] < 0) or any(not np.all(np.isfinite(a)) for a in output.values()):
        raise ValueError(f"{path}, iteration {step}: nonfinite or negative-weight particle data")
    return output


def moments(v, q):
    if len(q) == 0:
        return np.nan, np.nan
    x, w = np.asarray(v, np.longdouble), np.asarray(q, np.longdouble)
    s = w.sum()
    if s <= 0:
        return np.nan, np.nan
    mean = (w * x).sum() / s
    var = (w * (x - mean) ** 2).sum() / s
    return float(mean), float(np.sqrt(max(0, var)))


def emittance(x, u, q):
    if len(q) < 2 or np.sum(q) <= 0:
        return np.nan
    x, u, w = [np.asarray(a, np.longdouble) for a in (x, u, q)]
    s = w.sum()
    x = x - (w * x).sum() / s
    u = u - (w * u).sum() / s
    xx, uu, xu = (w * x * x).sum() / s, (w * u * u).sum() / s, (w * x * u).sum() / s
    return float(np.sqrt(max(0, xx * uu - xu * xu)))


def metrics(data, mask):
    q = data["q"][mask]
    k = data["K"][mask]
    Q = float(q.sum())
    mu, sigma = moments(k, q)
    neff = float(Q * Q / np.sum(q * q)) if Q > 0 else 0.0
    result = dict(
        N_macroparticles=int(mask.sum()),
        effective_macroparticles=neff,
        charge_pC=Q,
        mean_K_MeV=mu,
        rms_spread_MeV=sigma,
        relative_rms_spread_pct=100 * sigma / mu if mu > 0 else np.nan,
        maximum_K_MeV=float(k.max()) if len(k) else np.nan,
    )
    for ax in "xy":
        x, u, uz = data[ax][mask], data["u" + ax][mask], data["uz"][mask]
        result[f"rms_{ax}_um"] = moments(x, q)[1]
        result[f"normalised_emittance_{ax}_mm_mrad"] = emittance(x, u, q)
        result[f"rms_divergence_{ax}_mrad"] = moments(np.arctan2(u, uz) * 1000, q)[1]
    result["rms_transverse_size_um"] = float(np.hypot(result["rms_x_um"], result["rms_y_um"]))
    near = np.hypot(data["x"], data["y"]) <= 2.0
    result["near_axis_charge_pC"] = float(data["q"][mask & near].sum())
    result["near_axis_fraction_pct"] = 100 * result["near_axis_charge_pC"] / Q if Q > 0 else np.nan
    return result
