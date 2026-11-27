"""High-energy spectral charge concentration for the *existing* forward leading bunch.

F_band is charge in the most populated fixed-width kinetic-energy window,
subject to a fixed minimum lower edge. The maximising interval can differ
between runs, and its location must always be reported with the score.

No arbitrary mean-energy or emittance multiplier is applied. The full-bunch
quality diagnostics remain separately reported.
"""

import numpy as np

BAND_WIDTH_MEV = 20.0
BAND_MIN_MEV = 100.0
SECONDARY_MIN_MEV = 150.0
MIN_EFFECTIVE_MACROPARTICLES = 20.0


def best_band(energy, charge, floor, width=BAND_WIDTH_MEV):
    """Max weighted charge in any [low, low+width) interval, with low >= floor.

    Uses kinetic energies, not longitudinal momentum; O(N log N) sort then
    O(N log N) searchsorted. Windows must contain >=20 effective macroparticles.
    A resolved bunch with no eligible particles has score 0, not NaN.
    Under-resolved eligible populations are reported as NaN.
    """
    energy, charge = np.asarray(energy, float), np.asarray(charge, float)
    if energy.shape != charge.shape or energy.ndim != 1:
        raise ValueError("Expected matching one-dimensional kinetic-energy and charge arrays.")
    if not (np.isfinite(floor) and np.isfinite(width) and width > 0):
        raise ValueError("Invalid spectral-band energy bounds.")
    if np.any(~np.isfinite(energy)) or np.any(~np.isfinite(charge)) or np.any(charge < 0):
        raise ValueError("Non-finite kinetic energy or invalid particle charge.")
    eligible = (energy >= floor) & (charge > 0)
    if not np.any(eligible):
        return dict(
            charge_pC=0.0,
            low_MeV=np.nan,
            high_MeV=np.nan,
            center_MeV=np.nan,
            effective_macroparticles=0.0,
            status="none_above_floor",
        )
    order = np.argsort(energy[eligible], kind="stable")
    k = energy[eligible][order]
    q = charge[eligible][order]
    right = np.searchsorted(k, k + width, side="left")
    sums = np.r_[0.0, np.cumsum(q, dtype=np.float64)]
    squares = np.r_[0.0, np.cumsum(q * q, dtype=np.float64)]
    masses = sums[right] - sums[np.arange(len(k))]
    weights2 = squares[right] - squares[np.arange(len(k))]
    neff = np.divide(masses * masses, weights2, out=np.zeros_like(masses), where=weights2 > 0)
    valid = neff >= MIN_EFFECTIVE_MACROPARTICLES
    if not np.any(valid):
        return dict(
            charge_pC=np.nan,
            low_MeV=np.nan,
            high_MeV=np.nan,
            center_MeV=np.nan,
            effective_macroparticles=float(neff.max()),
            status="undersampled",
        )
    candidates = np.flatnonzero(valid)
    # The final point in an equally good plateau is preferred: it represents
    # the highest-energy location of the same charge concentration.
    high_charge = masses[candidates].max()
    close = candidates[np.isclose(masses[candidates], high_charge, rtol=1.0e-12, atol=1.0e-12)]
    j = int(close[-1])
    return dict(
        charge_pC=float(masses[j]),
        low_MeV=float(k[j]),
        high_MeV=float(k[j] + width),
        center_MeV=float(k[j] + width / 2),
        effective_macroparticles=float(neff[j]),
        status="resolved",
    )


def band_metrics(nitrogen, selected):
    """Measure within the *unchanged* longitudinal leading-bunch selection."""
    K = np.asarray(nitrogen["K"][selected], float)
    q = np.asarray(nitrogen["q"][selected], float)
    rad = np.hypot(nitrogen["x"][selected], nitrogen["y"][selected])
    main = best_band(K, q, BAND_MIN_MEV)
    secondary = best_band(K, q, SECONDARY_MIN_MEV)
    chosen = (
        ((K >= main["low_MeV"]) & (K < main["high_MeV"]))
        if main["status"] == "resolved"
        else np.zeros(K.shape, bool)
    )
    total_charge = float(q.sum())
    f = main["charge_pC"]
    return dict(
        F_band_pC=f,
        F_band_low_MeV=main["low_MeV"],
        F_band_high_MeV=main["high_MeV"],
        F_band_center_MeV=main["center_MeV"],
        F_band_effective_macroparticles=main["effective_macroparticles"],
        F_band_fraction_of_leading=(
            float(f / total_charge) if total_charge > 0 and np.isfinite(f) else np.nan
        ),
        F_band_r2_pC=(
            float(q[chosen & (rad <= 2.0)].sum())
            if main["status"] == "resolved"
            else (0.0 if f == 0 else np.nan)
        ),
        F_band_status=main["status"],
        F_band_150_pC=secondary["charge_pC"],
        F_band_150_center_MeV=secondary["center_MeV"],
        F_band_150_status=secondary["status"],
        Q_K100_pC=float(q[K >= 100.0].sum()),
        Q_K150_pC=float(q[K >= 150.0].sum()),
        Q_fixed_100_150_pC=float(q[(K >= 100.0) & (K < 150.0)].sum()),
        Q_fixed_150_200_pC=float(q[(K >= 150.0) & (K < 200.0)].sum()),
        Q_fixed_200_250_pC=float(q[(K >= 200.0) & (K < 250.0)].sum()),
    )


def missing_metrics():
    """Unknown window is missing data, never a zero-charge measurement."""
    empty = dict(
        K=np.array([], float), q=np.array([], float), x=np.array([], float), y=np.array([], float)
    )
    answer = band_metrics(empty, np.zeros(0, bool))
    return {
        key: ("unresolved_bunch_window" if key.endswith("status") else np.nan) for key in answer
    }


def self_test():
    sample = dict(
        K=np.r_[np.repeat(110.0, 40), np.repeat(178.0, 30), np.repeat(205.0, 25)],
        q=np.ones(95),
        x=np.zeros(95),
        y=np.zeros(95),
    )
    ans = band_metrics(sample, np.ones(95, bool))
    assert np.isclose(ans["F_band_pC"], 40.0) and np.isclose(ans["F_band_150_pC"], 30.0)
    assert np.isclose(ans["Q_fixed_150_200_pC"], 30.0)
    assert np.isclose(ans["Q_K100_pC"], 95.0)
    ans = band_metrics(sample, np.r_[np.ones(40, bool), np.zeros(55, bool)])
    assert np.isclose(ans["F_band_pC"], 40.0) and ans["F_band_150_pC"] == 0.0
    # A resolved, sparse population must not acquire a spurious high F.
    assert np.isnan(best_band(np.array([201.0, 204.0]), np.array([3.0, 4.0]), 100)["charge_pC"])
    assert best_band(np.array([10.0]), np.array([1.0]), 100)["charge_pC"] == 0.0
    # Half-open window: right edge excluded, and no macroparticle is double-counted.
    assert best_band(np.arange(100.0, 141.0), np.ones(41), 100)["charge_pC"] == 20.0
    print("F_band mathematical self-test passed.")


if __name__ == "__main__":
    self_test()
