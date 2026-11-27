#!/usr/bin/env python3
"""Read-only validation of the three executed source-profile layouts.

Usage: python -u diagnostics/injection_1mm/check_density_profiles.py
"""

from pathlib import Path
import importlib.util
import json
import sys
import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
from diagnostics.injection_1mm.analysis.three_figures import prescribed_density_table

CASES = (
    ("Double injection", "second_injection_175_205um_run", 7, True),
    ("Restricted control", "restricted_100um_run", 5, False),
    ("Flat pre-K", "restricted_100um_flat_pre_k_1mm_run", 6, False),
)


def main():
    for i, (name, folder, ncols, is_double) in enumerate(CASES):
        root = PROJECT / "runs" / folder
        source = root / "run_input.py"
        cfg = root / "run_config.json"
        if not source.is_file() or not cfg.is_file():
            raise RuntimeError(
                f"{name}: expected executed input and saved configuration under {root}"
            )
        spec = importlib.util.spec_from_file_location(f"check_density_input_{i}", source)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        saved = json.loads(cfg.read_text())
        if mod.parameters() != saved["parameters"]:
            raise RuntimeError(
                f"{name}: source parameters mismatch archived executed configuration"
            )
        if mod.code_fingerprint() != saved.get("input_fingerprint"):
            raise RuntimeError(f"{name}: archived source code fingerprint mismatch")
        z = np.linspace(0, 270e-6, 541)
        arr = mod.density_columns(z)
        if np.asarray(arr).shape != (len(z), ncols):
            raise RuntimeError(f"{name}: expected {ncols} columns, got {np.asarray(arr).shape}")
        t = prescribed_density_table(arr, is_double=is_double)
        if not np.allclose(t.z_um.values, z * 1e6):
            raise RuntimeError(f"{name}: z coordinate mismatch")
        print(
            f"{name}: {ncols} native columns -> 7 standard columns; "
            f"pre-K at 200 µm = {float(t.preK_reference_electrons_m3.iloc[400])/1e24:.3f} × 10²⁴ m⁻³"
        )
    print("PASSED: all three executed density profiles are compatible. Read-only check.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        sys.exit(f"DENSITY-PROFILE CHECK FAILED: {exc}")
