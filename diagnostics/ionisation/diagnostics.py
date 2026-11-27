"""Read the fields and particles used by the wake and phase-space figures."""

from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.constants import c, e, epsilon_0, m_e
from scipy.ndimage import gaussian_filter1d
from scipy.signal import hilbert


MC2_MEV = m_e * c**2 / e / 1e6
XI_LABEL = "Position relative to the laser, ξ (µm)"
SPECIES = ("electrons", "nitrogen_electrons")


def shared_xi_limits(frames):
    """Return the longitudinal range sampled in every frame."""
    frames = tuple(frames)
    left = max(frame.xi[0] for frame in frames)
    right = min(frame.xi[-1] for frame in frames)
    if left >= right:
        raise ValueError(f"Wake panels at iterations {', '.join(str(f.iteration) for f in frames)} "
                         "have no common longitudinal range.")
    return left, right


@dataclass
class Frame:
    iteration: int
    time_ps: float
    laser_um: float
    xi: np.ndarray
    r: np.ndarray
    ez: np.ndarray
    ne: np.ndarray
    ez_axis: np.ndarray
    a2: np.ndarray
    density: float
    beta: float
    bucket: tuple | None
    bucket_status: str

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
    return (r[j]**2 * values[i] - r[i]**2 * values[j]) / (r[j]**2 - r[i]**2)


def profile(config, z_m):
    """Prescribed plateau composition, before release of the N K-shell electrons."""
    if "n_He" not in config:
        drop = (z_m - config["downramp_start"]) / config["downramp_length"]
        return config["n_e"] * (1 - (1 - config["lower_density_factor"]) * np.clip(drop, 0, 1))
    n_he, n_n = config["n_He"], config["n_N"]
    fraction = np.ones_like(z_m, dtype=float)
    if "nitrogen_full_end" in config:
        taper = (z_m - config["nitrogen_full_end"]) / config["nitrogen_taper_length"]
        fraction = .5 * (1 + np.cos(np.pi * np.clip(taper, 0, 1)))
        n_he = fraction * n_he + (1 - fraction) * config["n_He_accelerator"]
    return 2 * n_he + config["nitrogen_level_start"] * n_n * fraction


def read_frame(series, it, config):
    ez, r, z = mesh(series, it, "E", "z", mode=0)

    def same_grid(name, coord=None, mode="all"):
        values, rr, zz = mesh(series, it, name, coord, mode=mode)
        if not np.array_equal(rr, r) or not np.array_equal(zz, z):
            raise ValueError(f"Iteration {it}: incompatible {name} and wake grids.")
        return values

    angle = config.get("theta_pol", 0.)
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
    spectrum[(ratio < .25) | (ratio > 2.5)] = 0
    envelope = abs(hilbert(np.fft.irfft(spectrum, n=len(z))))
    peak = int(envelope.argmax())
    if envelope[peak] <= 0 or min(peak, len(z)-1-peak) < 3:
        raise ValueError(f"Iteration {it}: no interior optical envelope peak.")
    a2 = gaussian_filter1d(.5 * (envelope / (MC2_MEV * 1e6 * k0))**2, .1e-6 / dz)

    laser = float(z[peak])
    xi = z - laser
    density = float(profile(config, laser * 1e-6))
    ncrit = epsilon_0 * m_e * (c*k0)**2 / e**2
    if not 0 < density < ncrit:
        raise ValueError(f"Iteration {it}: reference density is outside the underdense range.")
    beta = float(np.sqrt(1 - density/ncrit))
    ez_axis = on_axis(ez, r) / 1e9
    density_fields = tuple("rho_" + name for name in SPECIES) if "n_He" in config else ("rho",)
    ne = -sum(same_grid(name) for name in density_fields) / e

    try:
        bucket = first_bucket(xi, ez_axis, xi[0], xi[-1], density)
        status = "resolved"
    except ValueError as error:
        bucket = None
        status = str(error)
    index = np.flatnonzero(series.iterations == it)
    if len(index) != 1:
        raise ValueError(f"Iteration {it}: expected exactly one field snapshot.")
    return Frame(it, float(series.t[index[0]] * 1e12), laser, xi, r, ez/1e9, ne,
                 ez_axis, a2, density, beta, bucket, status)


def mesh(series, iteration, field, coord=None, mode='all'):
    args = dict(field=field, iteration=int(iteration), m=mode, theta=0.)
    if coord is not None:
        args['coord'] = coord
    values, info = series.get_field(**args)
    values, r, z = np.asarray(values, float), np.asarray(info.r, float), np.asarray(info.z, float)
    if getattr(info, 'axes', {}).get(0) == 'z' or (values.shape == (len(z), len(r)) and values.shape != (len(r), len(z))):
        values = values.T
    if values.shape != (len(r), len(z)) or min(values.shape) < 2 or np.any(np.diff(r) <= 0) or np.any(np.diff(z) <= 0) or not np.all(np.isfinite(values)):
        raise ValueError(f'Invalid comparison field grid at {iteration}.')
    return values, r*1.e6, z*1.e6


def first_bucket(xi_um, ez_gvm, grid_low_um, grid_high_um, reference_ne_m3):
    """Nearest complete period between robust negative-to-positive Ez crossings."""
    xi, ez = np.asarray(xi_um, float), np.asarray(ez_gvm, float)
    dz = float(np.median(np.diff(xi)))
    if dz <= 0 or not np.allclose(np.diff(xi), dz, rtol=1.e-6, atol=1.e-9):
        raise ValueError('Common wake selection requires uniform longitudinal cells.')
    smooth = gaussian_filter1d(ez, .2/dz, mode='nearest')
    amplitude = float(np.max(abs(smooth[xi < 0]), initial=0.))
    if amplitude <= 0 or not np.isfinite(amplitude):
        raise ValueError('No longitudinal wake resolved behind the laser.')
    period = 2*np.pi*c*np.sqrt(epsilon_0*m_e/(reference_ne_m3*e*e))*1.e6
    roots = []
    for j in np.flatnonzero((smooth[:-1] <= 0) & (smooth[1:] > 0))[::-1]:
        root = float(xi[j]-smooth[j]*dz/(smooth[j+1]-smooth[j]))
        left = smooth[(xi >= root-period/8) & (xi < root)]
        right = smooth[(xi > root) & (xi <= root+period/8)]
        if root >= 0 or not len(left) or not len(right):
            continue
        if left.min() >= -.03*amplitude or right.max() <= .03*amplitude:
            continue
        if roots and roots[-1]-root < period/4:
            continue
        roots.append(root)
    if len(roots) < 2:
        raise ValueError('First complete wake period is not resolved in the saved field window.')
    high, low = roots[:2]
    if low < grid_low_um or high > min(0., grid_high_um) or high <= low:
        raise ValueError('The first wake period is clipped by the saved field window.')
    return low, high


def time_series(run):
    folder = run / "diags" / "hdf5"
    if not any(folder.glob("*.h5")):
        raise FileNotFoundError(f"No field diagnostics in {folder}. Use --tables-only for CSV plots.")
    from openpmd_viewer import OpenPMDTimeSeries

    return OpenPMDTimeSeries(str(folder), check_all_files=False, backend="h5py")


def diagnostic(run, iteration):
    candidates = [p for p in (run / "diags/hdf5").glob("data*.h5")
                  if p.stem[4:].isdigit() and int(p.stem[4:]) == iteration]
    if len(candidates) != 1:
        raise FileNotFoundError(f"Expected one selected particle diagnostic for iteration {iteration} in {run}.")
    return candidates[0]


def read_particles(run, iteration, species):
    """Return coordinates in µm, momenta in m_e c and charge weights in pC."""
    import h5py

    def component(node):
        value = node[()] if isinstance(node, h5py.Dataset) else node.attrs["value"]
        return np.asarray(value, float) * float(node.attrs.get("unitSI", 1))

    with h5py.File(diagnostic(run, iteration), "r") as source:
        group = source[f"data/{iteration}/particles/{species}"]
        data = {}
        for axis in "xyz":
            offset = f"positionOffset/{axis}"
            position = component(group[f"position/{axis}"])
            if offset in group:
                position = position + component(group[offset])
            data[axis] = position * 1e6
            data["u" + axis] = component(group[f"momentum/{axis}"]) / (m_e * c)
        data["q"] = component(group["weighting"]) * e * 1e12
        ids = np.asarray(group["id"][()]) if "id" in group else None
    if ids is not None and (ids.shape != data["z"].shape or ids.dtype.kind not in "ui"):
        raise ValueError(f"Iteration {iteration}: invalid particle IDs.")
    return data, ids


def foremost(data, ids, frame):
    """Rank eligible particles by ξ within one snapshot."""
    if frame.bucket is None:
        return []
    xi = data["z"] - frame.laser_um
    uz = data["uz"]
    energy = MC2_MEV * (np.sqrt(1 + data["ux"]**2 + data["uy"]**2 + uz**2) - 1)
    low, high = frame.bucket
    rows = np.flatnonzero(
        (xi >= low) & (xi <= high) & (np.hypot(data["x"], data["y"]) <= 2)
        & (data["q"] > 0) & (energy >= 20) & (uz >= 1)
    )
    order = np.lexsort((rows, -uz[rows], -xi[rows]))
    return [
        (None if ids is None else int(ids[row]), float(xi[row]), float(uz[row]), int(row))
        for row in rows[order[:5]]
    ]


def phase_histogram(data, frame, x_edges, u_edges):
    xi = data["z"] - frame.laser_um
    valid = (data["q"] > 0) & (np.hypot(data["x"], data["y"]) <= 2.)
    charge, _, _ = np.histogram2d(xi[valid], data["uz"][valid], bins=(x_edges, u_edges),
                                  weights=data["q"][valid])
    return charge.T


@dataclass
class Snapshot:
    frame: Frame
    markers: list
    histogram: np.ndarray | None = None

    def save(self, path):
        """Save plot inputs with numeric arrays and exact integer IDs."""
        fields = vars(self.frame).copy()
        fields["bucket"] = self.frame.bucket or ()
        ids, xi, uz, rows = zip(*self.markers) if self.markers else ((), (), (), ())
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as temporary:
            staged = Path(temporary) / path.name
            np.savez_compressed(staged, **fields,
                                marker_ids=["" if pid is None else str(pid) for pid in ids],
                                marker_xi=xi, marker_uz=uz, marker_rows=np.asarray(rows, dtype=np.int64),
                                histogram=self.histogram if self.histogram is not None else ())
            staged.replace(path)

    @classmethod
    def load(cls, path):
        with np.load(path) as saved:
            fields = {name: saved[name] for name in Frame.__dataclass_fields__}
            for name in ("iteration", "time_ps", "laser_um", "density", "beta", "bucket_status"):
                fields[name] = fields[name].item()
            fields["bucket"] = tuple(fields["bucket"]) or None
            markers = [(int(pid) if pid != "" else None, float(xi), float(uz), int(row))
                       for pid, xi, uz, row in zip(saved["marker_ids"], saved["marker_xi"],
                                                   saved["marker_uz"], saved["marker_rows"])]
            histogram = saved["histogram"]
        return cls(Frame(**fields), markers, histogram if histogram.size else None)
