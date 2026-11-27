# N1 20% versus 5% nitrogen, complete leading-bunch comparison

The two runs use identical simulation length, numerical resolution, laser and N2 source. The N1 nitrogen and helium mixture differs while its fully stripped electron reference density remains 11×10²⁴ m⁻³. Pre-K and initial electron densities therefore differ; do not attribute differences to dopant concentration alone.

0. `00_Run_validation`: original 20% checkpoint overlap; fresh 5% input verified.
1. `01_wake`: shared scales, matched 20%/5% density and field maps.
2. `02_laser`: laser spot size, peak a_E and optical energy.
3. `03_electrons`: four traces (20% N1/N2; 5% N1/N2), independently detected leading intervals, spectra, full phase-space and charge-gap overlays.
4. `04_injection`: exact archived density profiles, first-recorded histories, iteration-6000 cohort.
5. `05_separatrix`: separate wake-physics context, not used to choose electron populations.
6. `06_F_band`: same particle-level 20-MeV-band metrics.
7. `07_Field_and_charge`: side-by-side total and separate N1/N2 for each run.
8. `08_peak_electron`: fixed species-local IDs and gathered fields.
9. `09_Source_data`: underlying comparative CSVs.

Both runs use a common K≥20 MeV forward-electron threshold and independently detect the leading interval in each run using the combined near-axis energetic nitrogen charge distribution. The reported beam properties integrate all radii within that interval. Initial results should be inspected with `--mode selection-check` to ensure the gap selects the intended peak in each case.
