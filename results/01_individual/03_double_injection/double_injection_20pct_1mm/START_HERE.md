# Double injection 1 mm — original run context + concise N1/N2 leading-bunch comparison

This merges the original **run-level** diagnostics with the focused **particle-selected** N1 versus N2 analysis. No additional simulations are run.

- `00_Restart_validation`: original vs restart continuity, with CSVs.
- `01_wake`: original-style density, mode-0 Ez maps and on-axis profiles at saved stages.
- `02_laser`: original-style optical energy, spot radius and peak a_E.
- `03_electrons`: **ONLY** particle-defined leading N1/N2 evolution, selected spectra, phase and boundary audit.
- `04_injection`: archived gas profile, first recorded nitrogen and iteration-6000 injection cohort.
- `05_separatrix`: older frozen wake model as standalone physics context. Missing closed contours are marked as unresolved, not invented; model is not used for N1/N2 beam selection.
- `06_F_band`: exact particle-level optimal 20 MeV band, leading only, individual N1/N2.
- `07_Field_and_charge`: matching smoothed on-axis Ez and particle dQ/dξ within the same leading window.
- `08_peak_electron`: fixed-ID selected leading N1/N2 trajectories and gathered Ez.
- `09_Source_data`: cut sensitivities, selected all-energy-cut metrics and full origin table.

Main beam-quality selection: K≥20 MeV within the same particle-defined longitudinal interval identified using combined K≥20 MeV, r≤2 µm charge. The reported beam metrics include all saved radii. Selection boundaries change with propagation and particle membership is not a fixed cohort.

The first-bucket model in 01/05 is for wake interpretation ONLY. It does not determine charge, energy, emittance, spectral band, phase or the N1-vs-N2 field-and-charge panels.

Optical energy uses original all-mode E/B spectral integration and all saved sampled stages. The `07_Field_and_charge` annotation is an on-axis field proxy, not particle-gathered field.
N1/N2 are injection-origin populations, not two longitudinally isolated bunches.
