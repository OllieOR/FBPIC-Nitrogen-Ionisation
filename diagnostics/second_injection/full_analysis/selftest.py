"""Synthetic HDF5, selection and plotting checks (no real simulation required)."""

from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import h5py
import pandas as pd

from .reader import combine, read_population, stats_record, markers
from .core.bunch import BunchCut
from . import present


class Frame:
    iteration = 6000
    time_ps = 1.001
    laser_um = 300.0
    xi = np.linspace(-30, 10, 161)
    r = np.linspace(-10, 10, 51)
    bucket = (-20.0, -3.0)
    bucket_status = "resolved"
    bunch = BunchCut("resolved", -15.0, -3.0, -10.0, -18.0, -16.0)


def write_species(parent, name, ids, uz):
    group = parent.create_group(name)
    n = len(ids)
    group.create_dataset("id", data=np.array(ids, dtype=np.uint64))
    group.create_dataset("weighting", data=np.ones(n) * 3e7)
    position = group.create_group("position")
    momentum = group.create_group("momentum")
    for ax in "xyz":
        position.create_dataset(ax, data=(np.ones(n) * 290e-6 if ax == "z" else np.zeros(n)))
        momentum.create_dataset(
            ax, data=(np.array(uz) * 9.1093837139e-31 * 299792458.0 if ax == "z" else np.zeros(n))
        )


def test_all():
    with TemporaryDirectory() as directory:
        file = Path(directory) / "data00000600.h5"
        with h5py.File(file, "w") as h:
            root = h.create_group("data/6000/particles")
            write_species(root, "nitrogen_electrons", [42, 43], [100.0, 101.0])
            write_species(root, "second_nitrogen_electrons", [42, 44], [110.0, 111.0])
        a = read_population(file, 6000, "nitrogen_electrons")
        b = read_population(file, 6000, "second_nitrogen_electrons")
        assert list(a["id"]) == [42, 43] and list(b["id"]) == [42, 44]
        joined = combine(a, b)
        assert joined["q"].size == 4 and len(np.unique(joined["id"])) == 4
        assert np.isclose(joined["q"].sum(), 4 * 3e7 * 1.602176634e-19 * 1e12)
        report = stats_record(joined, Frame(), "double", "N_total", "bucket", 20.0)
        assert report["N_macroparticles"] == 4 and report["charge_pC"] > 0
        assert np.isclose(report["compact_charge_pC"], report["charge_pC"])
        m = markers({"N1": a, "N2": b}, Frame())
        assert (
            len(m) == 4
            and any(tag.startswith("N1:42") for tag, *_ in m)
            and any(tag.startswith("N2:42") for tag, *_ in m)
        )
        # Dataframe and core plot-series smoke test.
        rows = []
        for origin in ("N1", "N2", "N_total"):
            row = report.copy()
            row.update(
                origin=origin,
                scope="bucket",
                energy_min_MeV=20.0,
                compact_only=False,
                distance_from_entrance_um=300,
            )
            rows.append(row)

        class R:
            config = {
                "p_zmin": 0.0,
                "nitrogen_full_end": 100e-6,
                "nitrogen_taper_length": 10e-6,
                "second_start": 175e-6,
                "second_end": 205e-6,
            }
            beam = pd.DataFrame(rows)

            def scope(self, origin, area, threshold):
                return self.beam.loc[self.beam.origin.eq(origin)].copy()

        out = Path(directory) / "figures"
        out.mkdir()
        present.plot_origin_curves(R(), out, "bucket", 20)
        assert len(list(out.glob("*.png"))) == 5
        density_path = Path(directory) / "run"
        density_path.mkdir()
        (density_path / "prescribed_density_profile.csv").write_text(
            "z_um,helium_nuclei_m-3,first_N_nuclei_m-3,second_N_nuclei_m-3,initial_free_electrons_m-3,preK_reference_electrons_m-3,fully_stripped_reference_electrons_m-3\n"
            "0,2e24,1e24,0,7e24,9e24,11e24\n190,5e24,0,0.2e24,6e24,11e24,11.4e24\n"
        )

        class DensityRun:
            path = density_path

        (out / "data").mkdir(exist_ok=True)
        present.density_profile(DensityRun(), out)
        assert (out / "01_Density_profile.png").is_file()
        print(
            "Synthetic HDF5 records, reused species IDs, weighted beam statistics and plot style passed."
        )
