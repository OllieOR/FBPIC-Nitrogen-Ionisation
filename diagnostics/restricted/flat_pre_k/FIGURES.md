## Figure guide

| Folder | Contents |
| --- | --- |
| `01_wake` | Matched free-electron density and mode-0 longitudinal field maps. Dashed lines show the first wake period and the dotted line marks the optical peak. The snapshot CSV gives the wake boundaries and the independently selected main-bunch rear cut. |
| `02_laser` | Optical energy relative to the first saved frame, spot radius and peak electric-field amplitude. |
| `03_electrons` | Main-bunch charge, phase space, mean energy, relative RMS energy spread, maximum energy, compact fraction, RMS divergence, normalised emittance, F and rear-cut sensitivity. |
| `04_injection` | Prescribed profiles, observed nitrogen origins and the iteration-6000 cohort. The comparison also shows first qualifying particle observations inside the field-defined wake period. |
| `05_separatrix` | Frozen on-axis contours with up to five foremost eligible compact nitrogen electrons in the main-bunch window. The contour solver uses the field-defined wake interval. |

The main-bunch cut uses the leading compact peak of forward nitrogen
electrons with K ≥ 20 MeV and the first sustained gap behind it. The same
rule is applied to all runs. See the diagnostic README for its thresholds.
Beam quantities are charge-weighted. Quality metrics are masked below 20
effective macroparticles. The CSV includes 5 MeV rows for the same plane.
The F score uses the bunch maximum kinetic energy and RMS spread divided
by that maximum. The main energy-spread figure retains RMS spread divided
by mean energy.

The separatrix uses the mode-0 on-axis field, the mode-1 optical envelope
and the cold-plasma group-velocity reference for the local prescribed
pre-K-shell density. It uses r = 0 and zero transverse normalised momentum.
The markers are reranked at each snapshot. The origins data use the
unfiltered 200-step nitrogen histories through the iteration-6000 cohort.
