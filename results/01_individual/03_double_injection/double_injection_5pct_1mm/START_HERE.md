# N1 5% double injection · full 1 mm, complete leading-bunch analysis

This uses the **same analysis functions and leading-bunch selection** as `double_1mm_complete_leading`, but reads one fresh 20000-step run instead of joining an original and checkpoint extension.

N1 and N2 are separate injection-origin electron species and are compared inside one common particle-defined leading interval using K≥20 MeV.

`00_Run_validation`: fresh-run configuration and diagnostic cadence.
`01_wake`: wake density and Ez context.
`02_laser`: laser evolution.
`03_electrons`: leading N1/N2 charge gaps, energy, energy spread, size, emittance, spectra and phase.
`04_injection`: prescribed gas density, released charge, fixed iteration-6000 cohorts.
`05_separatrix`: independent frozen-wake model; NOT used for N1/N2 beam selection.
`06_F_band`: exact particle-level optimal 20-MeV bands.
`07_Field_and_charge`: smoothed on-axis Ez and leading charge profiles.
`08_peak_electron`: selected fixed electron ID histories.
`09_Source_data`: CSVs including boundary sensitivities.
