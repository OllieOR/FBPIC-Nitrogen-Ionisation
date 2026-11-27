"""Exactly specified iteration-6000 nitrogen cohorts and their sampled first appearances.

The 6000-step cohort is all forward, behind-laser nitrogen with K>=5 MeV,
consistent with the original complete-leading package's cohort definition.
Never interpret first observation as an exact release/trapping time.
"""

from pathlib import Path
import h5py
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .reader import SOURCE_NAMES
from .core import particles, measurements
from .three_figures import STYLE, save


def cohort_6000(runs, dest):
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    first_rows = []
    trend_rows = []
    names = [
        ("Double N1", runs[0], "N1"),
        ("Double N2", runs[0], "N2"),
        ("Restricted N1", runs[1], "N1"),
        ("Flat pre-K N1", runs[2], "N1"),
    ]
    for label, run, origin in names:
        panel = run.panels[6000]
        f = panel.frame
        p = panel.populations[origin]
        select = particles.forward_inside(p, f) & (p["z"] < f.laser_um) & (p["K"] >= 5.0)
        indices = np.flatnonzero(select)
        ids = np.asarray(p["id"][indices], np.uint64)
        charge = np.asarray(p["q"][indices], float)
        order = np.argsort(ids)
        ids = ids[order]
        charge = charge[order]
        if len(np.unique(ids)) != len(ids):
            raise ValueError(f"Duplicate source cohort IDs for {label}")
        first = np.full(len(ids), -1, int)
        where = np.full(len(ids), np.nan)
        species = SOURCE_NAMES[0 if origin == "N1" else 1]
        for it, (path, time) in sorted(run.history_index.items()):
            if it > 6000:
                break
            with h5py.File(path, "r") as h:
                g = h.get(f"data/{it}/particles/{species}")
                if g is None or "id" not in g:
                    raise ValueError(f"{label}: missing unfiltered cohort IDs at {it}: {path}")
                observed = np.asarray(g["id"][()])
                loc = np.searchsorted(ids, observed)
                ok = loc < len(ids)
                ok[ok] &= ids[loc[ok]] == observed[ok]
                idx = loc[ok]
                if len(np.unique(idx)) != len(idx):
                    raise ValueError(f"{label}: duplicate cohort IDs at {it}")
                newly = first[idx] < 0
                first[idx[newly]] = it
                if np.any(newly):
                    z_all = measurements.component(g["position/z"], len(observed)) * 1e6
                    if "positionOffset/z" in g:
                        z_all += measurements.component(g["positionOffset/z"], len(observed)) * 1e6
                    where[idx[newly]] = z_all[ok][newly]
                trend_rows.append(
                    dict(
                        case=run.label,
                        origin=origin,
                        iteration=it,
                        recorded_charge_pC=float(charge[idx].sum()),
                        first_seen_charge_pC=float(charge[idx[newly]].sum()),
                        cumulative_seen_charge_pC=float(charge[first >= 0].sum()),
                        nominal_travel_um=it * run.config["dt"] * run.config["v_window"] * 1e6,
                    )
                )
        first_rows.extend(
            dict(
                case=run.label,
                origin=origin,
                id=str(int(pid)),
                charge_pC=float(q),
                iteration_first_recorded=int(i),
                z_first_recorded_um=float(z),
                left_censored=bool(i == 0),
            )
            for pid, q, i, z in zip(ids, charge, first, where)
        )
    samples = pd.DataFrame(first_rows)
    trend = pd.DataFrame(trend_rows)
    samples.to_csv(dest / "cohort6000_first_recorded.csv", index=False)
    trend.to_csv(dest / "cohort6000_history.csv", index=False)
    fig, axs = plt.subplots(2, 1, figsize=(10, 7.4), layout="constrained")
    bins = np.arange(-30, 321, 2)
    for name, r, o in names:
        s = samples[samples.case.eq(r.label) & samples.origin.eq(o)]
        valid = s[s.iteration_first_recorded.gt(0) & np.isfinite(s.z_first_recorded_um)]
        h = np.histogram(valid.z_first_recorded_um, bins=bins, weights=valid.charge_pC)[0]
        axs[0].stairs(h, bins, label=name, color=STYLE[name][0], ls=STYLE[name][1], lw=1.5)
        t = trend[trend.case.eq(r.label) & trend.origin.eq(o)]
        axs[1].plot(
            t.nominal_travel_um,
            t.cumulative_seen_charge_pC,
            color=STYLE[name][0],
            ls=STYLE[name][1],
            label=name,
            lw=1.5,
        )
    axs[0].set(xlabel="First recorded laboratory z (µm)", ylabel="Cohort charge per 2 µm bin (pC)")
    axs[1].set(
        xlabel="Nominal moving-window travel (µm)", ylabel="Cumulative observed cohort charge (pC)"
    )
    axs[0].legend(frameon=False, ncol=2, fontsize=9)
    fig.suptitle(
        "Iteration-6000 forward K ≥ 5 MeV cohort · first sampled appearances\n"
        "Unobserved and iteration-zero records not assigned a spurious birth coordinate"
    )
    save(fig, dest / "04_Seed6000_cohort_history.png")
