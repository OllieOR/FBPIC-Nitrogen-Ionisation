"""Synthetic integration of restored run context + independent N1/N2 beam selection."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import sys
import numpy as np
import pandas as pd

from . import tests, context
from .core import fields, laser
from .joined import ExtendedRun
from .figures import audit, evolution, plot_spectra, plot_phase, field_vs_charge, cut_sensitivity
from .tracking import overlap_report, track


def fake_frame(series, it, cfg, save_maps=False):
    frame = tests.fake_frame(series, it, cfg, save_maps)
    if save_maps:
        frame.ez = np.cos(frame.r[:, None] / 23.0) * frame.ez_axis[None, :]
        frame.ne = np.broadcast_to(
            9e24 * (1 + 0.12 * np.cos(frame.r[:, None] / 3.0) + 0 * frame.xi), frame.ez.shape
        ).copy()
    return frame


def fake_laser(series, frame, config):
    it = frame.iteration
    return dict(
        iteration=it,
        time_ps=frame.time_ps,
        laser_z_um=frame.laser_um,
        optical_energy_mJ=90.0 - it / 5000.0,
        wide_band_energy_mJ=90.0 - it / 5000.0,
        strict_band_energy_mJ=90.0 - it / 5000.0,
        spot_radius_um=5 + it / 4000.0,
        a_E_input_frequency=4 - it / 15000.0,
        relative_cutoff_spread=0.0,
        radial_edge_energy_fraction=0.0,
        longitudinal_edge_energy_fraction=0.0,
        boundary_flag=False,
    )


def run_tests():
    tests.run_tests()
    with TemporaryDirectory() as td:
        root = Path(td)
        old, new = tests.make_project(root)
        # The original archived gas profile must be used rather than a guessed reconstruction.
        z = np.arange(0.0, 250.1, 2.0)
        profile = pd.DataFrame(
            dict(
                z_um=z,
                helium_nuclei_m3=np.full_like(z, 2e24),
                first_N_nuclei_m3=np.where(z <= 110, 1e24, 0.0),
                second_N_nuclei_m3=np.where((z >= 175) & (z <= 205), 0.2e24, 0.0),
                preK_reference_electrons_m3=np.full_like(z, 11e24),
                fully_stripped_reference_electrons_m3=np.full_like(z, 11.4e24),
                initial_free_electrons_m3=np.full_like(z, 7e24),
            )
        )
        profile.to_csv(old / "prescribed_density_profile.csv", index=False)
        r = ExtendedRun(old, new, 200)
        r.chosen = sorted(set([0, 2000, 6000, 10750, 14000, 18000, 19950]))

        class FakeSeries:
            def __init__(self, *args, **kw):
                pass

        with patch.dict(
            sys.modules, {"openpmd_viewer": SimpleNamespace(OpenPMDTimeSeries=FakeSeries)}
        ), patch.object(fields, "read_frame", side_effect=fake_frame), patch.object(
            laser, "laser_measure", side_effect=fake_laser
        ):
            r.scan(collect_context=True)
        assert r.laser_full is not None and len(r.laser_full) == len(r.chosen)
        assert "bucket" not in set(r.beam.scope)
        assert r.beam.scope.eq("leading").all()
        assert set(r.scope("N1", threshold=20).origin) == {"N1"}
        result = root / "result"
        result.mkdir()
        audit(r, result / "03_electrons/01_Leading_selection")
        cut_sensitivity(r, result / "03_electrons/01_Leading_selection")
        evolution(r, result / "03_electrons/02_N1_vs_N2_evolution")
        plot_spectra(r, result / "03_electrons/03_Spectra_and_phase")
        plot_phase(r, result / "03_electrons/03_Spectra_and_phase")
        field_vs_charge(r, result / "07_Field_and_charge")
        context.band_figures(r, result / "06_F_band")
        context.restore_laser(r, result / "02_laser")
        context.restore_wake_and_separatrix(r, result / "01_wake", result / "05_separatrix")
        context.density_profile(r, result / "04_injection")
        context.release_history(r, result / "04_injection")
        context.seed_cohort(r, result / "04_injection")
        track(r, result / "08_peak_electron")
        with patch.dict(
            sys.modules, {"openpmd_viewer": SimpleNamespace(OpenPMDTimeSeries=FakeSeries)}
        ), patch.object(fields, "read_frame", side_effect=fake_frame):
            overlap_report(r, result / "00_Restart_validation")
        must_have = [
            "00_Restart_validation",
            "01_wake",
            "02_laser",
            "03_electrons",
            "04_injection",
            "05_separatrix",
            "06_F_band",
            "07_Field_and_charge",
            "08_peak_electron",
        ]
        for folder in must_have:
            assert (
                list((result / folder).rglob("*.png")) or folder == "00_Restart_validation"
            ), folder
        paths = list(result.rglob("*.png"))
        # The leading-only electron section must never generate any bucket-derived panel.
        assert not any(
            "bucket" in p.name.lower() or "separatrix" in p.name.lower()
            for p in (result / "03_electrons").rglob("*.png")
        )
        assert (result / "01_wake/density_02000.png").is_file()
        assert (result / "02_laser/02_Laser_spot_radius.png").is_file()
        assert (result / "04_injection/06_Seed_6000_origin_history.png").is_file()
        assert (result / "07_Field_and_charge/Field_and_charge_19950.png").is_file()
        assert (result / "08_peak_electron/fixed_id_trajectories.csv").is_file()
        print(
            f"COMPLETE SYNTHETIC TEST PASSED: {len(paths)} PNGs; original 00–08 sections, "
            "focused N1/N2 beam, no bucket cuts in electron metrics, single joined reader.",
            flush=True,
        )
