"""End-to-end self-test using fabricated diagnostic files, never user runs."""

from pathlib import Path
import json
from tempfile import TemporaryDirectory
import h5py
import numpy as np
import pandas as pd
from scipy.constants import c, m_e


def make_particles(folder: Path, it: int, case: str, rng):
    n = 5000
    high = rng.choice([False, True], size=n, p=[0.35, 0.65])
    if case == "restricted":
        # Two cleanly separated near-axis phase-space clumps.
        xi = np.where(high, rng.normal(-9, 0.33, n), rng.normal(-15, 0.30, n))
        uz = np.where(high, rng.normal(300, 13, n), rng.normal(67, 6, n))
        transverse = np.where(high, 1.0, 2.5)
    else:
        # A continuous slanted branch; the core detector may decline a cut.
        xi = rng.uniform(-16, -8, n)
        uz = 75 + 28 * (xi + 16) + rng.normal(0, 15, n)
        transverse = np.full(n, 0.9)
    x = rng.normal(0, 1, n) * transverse
    y = rng.normal(0, 1, n) * transverse
    ux = rng.normal(0, 4, n)
    uy = rng.normal(0, 4, n)
    laser_um = 100 + it * 0.04
    path = folder / f"data{it:08}.h5"
    with h5py.File(path, "w") as f:
        top = f.create_group(f"data/{it}")
        top.attrs["time"] = it * 1.0e-16
        species = top.create_group("particles/nitrogen_electrons")
        weight = species.create_dataset("weighting", data=np.full(n, 2e5))
        weight.attrs["unitSI"] = 1.0
        pos = species.create_group("position")
        mom = species.create_group("momentum")
        for axis, vec, nu in (("x", x, ux), ("y", y, uy), ("z", xi + laser_um, uz)):
            a = pos.create_dataset(axis, data=vec * 1e-6)
            a.attrs["unitSI"] = 1.0
            b = mom.create_dataset(axis, data=nu * m_e * c)
            b.attrs["unitSI"] = 1.0
        offset = species.create_group("positionOffset")
        for axis in "xyz":
            group = offset.create_group(axis)
            group.attrs["value"] = 0.0
            group.attrs["shape"] = np.array([1], dtype="uint64")
            group.attrs["unitSI"] = 1.0
    return laser_um


def run_test(execute, parse_args):
    rng = np.random.default_rng(7152026)
    with TemporaryDirectory(prefix="nitrogen_cut_sensitivity_test_") as tmp:
        p = Path(tmp)
        rows = []
        for case, folder, label in (
            ("baseline", "ionization_run", "Unrestricted ionisation"),
            ("restricted", "restricted_100um_run", "Original restricted"),
        ):
            root = p / "runs" / folder
            diags = root / "diags" / "hdf5"
            diags.mkdir(parents=True)
            (root / "run_config.json").write_text(
                json.dumps(
                    dict(
                        parameters=dict(
                            p_zmin=0.0,
                            rmax=30e-6,
                            diag_period=200,
                            profile_name="synthetic_test_not_a_physical_run",
                        )
                    )
                )
            )
            for it in (6000, 8000, 10750):
                laser = make_particles(diags, it, case, rng)
                rows.append(
                    dict(
                        case=label,
                        iteration=it,
                        laser_z_um=laser,
                        distance_from_entrance_um=laser,
                        bunch_rear_xi_um=-18.0,
                        bunch_front_xi_um=-6.0,
                        bunch_status="resolved",
                    )
                )
        metadata = p / "saved_windows.csv"
        pd.DataFrame(rows).to_csv(metadata, index=False)
        args = parse_args(["--project", str(p), "--windows-csv", str(metadata), "--dry-run"])
        assert execute(args) is None
        assert not (p / "results").exists(), "Dry run must not create outputs"
        args = parse_args(["--project", str(p), "--windows-csv", str(metadata)])
        out = execute(args)
        table = pd.read_csv(out / "data" / "cut_sensitivity.csv")
        assert len(table) > 0
        sub = table[(table.case == "restricted") & (table.iteration == 10750)]
        q20 = float(sub.loc[sub.selection == "K_ge_20_MeV", "charge_pC"].iloc[0])
        q50 = float(sub.loc[sub.selection == "K_ge_50_MeV", "charge_pC"].iloc[0])
        q100 = float(sub.loc[sub.selection == "K_ge_100_MeV", "charge_pC"].iloc[0])
        assert q20 >= q50 >= q100 > 0, "Energy thresholds must be monotonic in charge"
        assert set(sub.selection) == {
            "K_ge_20_MeV",
            "K_ge_50_MeV",
            "K_ge_100_MeV",
            "K_ge_20_MeV_r_le_2_um",
        }
        assert len(list(out.glob("*/*.png"))) == 9
        print("Cut sensitivity checks passed.")
