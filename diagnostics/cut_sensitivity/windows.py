"""Discover the saved, previously validated leading-bunch longitudinal windows.

No guessed position cut is introduced: the existing bunch-finder's rear and
front planes are reused from CSV exports. Both cases must be represented.
"""

from pathlib import Path
import pandas as pd

REQUIRED = {"iteration", "bunch_rear_xi_um", "bunch_front_xi_um"}


def normalize_case(label):
    s = str(label).strip().lower().replace("_", " ").replace("-", " ")
    if any(x in s for x in ("unrestricted", "baseline", "ionization run", "ionisation run")):
        return "baseline"
    if "original" in s and "restricted" in s:
        return "restricted"
    if "restricted" in s and "unrestricted" not in s and "mid" not in s and "flat" not in s:
        return "restricted"
    return None


def load(path):
    frame = pd.read_csv(path)
    if not REQUIRED.issubset(frame.columns):
        raise ValueError(f"{path}: missing columns {sorted(REQUIRED - set(frame.columns))}")
    if "case" not in frame.columns:
        raise ValueError(f"{path}: needs a case column covering both original runs")
    frame["canonical_case"] = frame["case"].map(normalize_case)
    frame = frame[frame.canonical_case.isin(("baseline", "restricted"))].copy()
    if frame.empty:
        raise ValueError(
            f"{path}: no recognised unrestricted/baseline and original restricted cases"
        )
    frame["iteration"] = pd.to_numeric(frame["iteration"], errors="raise").astype(int)
    for col in ("bunch_rear_xi_um", "bunch_front_xi_um", "laser_z_um", "distance_from_entrance_um"):
        if col in frame:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
    if "bunch_status" not in frame:
        frame["bunch_status"] = "resolved"
    frame["bunch_status"] = frame["bunch_status"].fillna("unresolved").astype(str)
    if frame.duplicated(["canonical_case", "iteration"]).any():
        raise ValueError(f"{path}: duplicate windows for the same case and iteration")
    if set(frame.canonical_case) != {"baseline", "restricted"}:
        raise ValueError(
            f"{path}: does not contain both the baseline and the original restricted case"
        )
    return frame


def locate(project: Path, specified=None):
    path = (
        (
            specified
            or project
            / "results/02_comparisons/02_restricted_injection/restricted_profiles_four_way_forward/01_wake/snapshots.csv"
        )
        .expanduser()
        .resolve()
    )
    return path, load(path)


def case_steps(windows, case, index):
    part = windows[windows.canonical_case == case].copy()
    return part.loc[part.iteration.isin(index)].sort_values("iteration")
