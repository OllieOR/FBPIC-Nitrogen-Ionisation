# Flat pre-K 1 mm

Flat pre-K 1 mm has 400 saved field snapshots through iteration 19,950.

Flat pre-K 1 mm cohort. Computed from unfiltered nitrogen histories through iteration 6000.

Peak energy in the main-population window was 239.50 MeV at iteration 19,950 for ID 48990 in `nitrogen_electrons`. Position figures are in `06_peak_electron/`.

## Figure guide

| Folder | Contents |
| --- | --- |
| `01_wake` | Separate free-electron density and mode-0 longitudinal field maps, with the on-axis field lineout below each field map. Dashed lines mark the on-axis E_z zero crossings used for the longitudinal selection. The dotted line marks the optical peak and amber marks the taper. |
| `02_laser` | Optical energy relative to the first saved frame, spot radius and peak electric-field amplitude. The CSV reports field energy in mJ and flags optical power near the saved mesh boundary. |
| `03_electrons` | Eight numbered figures for main accelerated charge, longitudinal phase space, mean energy, relative spread, maximum energy, compact fraction, RMS divergence and normalised emittance. |
| `04_injection` | Prescribed density references, first observed nitrogen positions and evolution of the cohort selected at iteration 6000. The comparison also tracks charge newly meeting the main-population selection with K ≥ 5 MeV, for all electrons and for nitrogen electrons. |
| `05_separatrix` | Frozen on-axis contours and up to five foremost eligible nitrogen electrons. The data tables record solver status and plotted particle rows. |
| `06_peak_electron` | Extended run only. Longitudinal and transverse trajectories, energy and gathered field, and every `01_wake` figure with the tracked electron projected onto its centred transverse plane. |

Main-population statistics are charge-weighted. They use nitrogen electrons
inside the dashed boundaries, with `u_z ≥ 1` and `K ≥ 20 MeV`. The charge figure shows all radii and
`r ≤ 2 µm` in separate panels. The mean, spread, compact fraction, divergence
and emittance plots show gaps below 20 effective macroparticles.
The CSV also retains the 5 MeV cut and unmasked RMS spread and size.
The maximum figure includes maxima for all saved forward electrons
and for nitrogen electrons in the selected window. Both maxima use the forward-momentum cut.

Phase-space panels share bins and a colour scale within each figure.
The compact phase-space selection uses `r ≤ 2 µm`. The extended set
includes 10,750, 14,000, 17,000 and 19,950 when the files are present.
The momentum range expands where the longer run requires it.

The nitrogen cohort uses saved electrons behind the optical peak with
`u_z ≥ 1` and `K ≥ 5 MeV` at iteration 6000. Its first observed positions
come from the 200-step unfiltered histories. Particles already present in
the first saved history are excluded from the origins figure.

The separatrix uses the mode-0 on-axis field, the mode-1 optical envelope
and the cold-plasma group-velocity reference for the local prescribed
pre-K-shell density. It uses `r = 0` and `u⊥ = 0`. The overlay takes the
five foremost positive-weight nitrogen electrons in the selected window
with `u_z ≥ 1`, `K ≥ 20 MeV` and `r ≤ 2 µm`. Ranks are recalculated for
each saved snapshot.
