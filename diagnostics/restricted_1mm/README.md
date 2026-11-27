# Flat, midpoint and original restricted profiles over 1 mm

This comparison uses the three single-window nitrogen runs.

| Case | Run directory | Continuation |
|---|---|---|
| Flat pre-K | runs/restricted_100um_flat_pre_k_1mm_run | Fresh 1 mm run |
| Mid pre-K | runs/restricted_100um_mid_pre_k_1mm_extension | From runs/restricted_100um_mid_pre_k_run |
| Original restricted | runs/restricted_100um_1mm_matched_control | From runs/restricted_100um_run |

From the VS Code WSL terminal, run

    conda activate fbpic &&
      cd "$HOME/fbpic-projects/nitrogen-ionization" &&
      unzip -n "/mnt/c/Users/ollie/Downloads/Restricted_Three_Way_1mm_Diagnostics.zip" -d . &&
      python -B -u diagnostics/restricted_1mm/compare.py --dry-run &&
      python -B -u diagnostics/restricted_1mm/compare.py

The dry run verifies completion and requests 400 matched field snapshots per
case. For the midpoint and original restricted runs, snapshots below 10,000
come from the original runs and snapshots from 10,000 onward come from their
extensions. Each evolution curve uses every saved snapshot and its measured
laser distance. Detailed panels compare the same saved iteration across runs.

| Iteration | Reason |
|---:|---|
| 2,000, 2,200, 2,400 | Before, through and after the nitrogen taper |
| 4,000, 6,000, 6,900, 8,000 | Bunch development, cohort selection and the onset of radial separation |
| 10,750 | Last regular snapshot of the original short runs |
| 14,000, 17,000 | Later acceleration and wake evolution |
| 19,950 | Final common saved snapshot |

Use --iterations followed by multiples of 50 to change the detailed panels.
Iteration 19,950 is always included.

## Selection

The leading window uses the four-way charge-gap selector. Forward nitrogen
electrons with u_z ≥ 1, K ≥ 20 MeV and r ≤ 2 µm locate the frontmost
significant charge peak and its longitudinal gaps. The energetic population
at all radii within that window is then used to look for a radial gap. Starting
at or outside 2 µm, the first qualifying 1 µm gap may contain at most 0.1% of the
window charge. As in the updated four-way analysis, the radial test requires at
least 20 effective macroparticles within 2 µm, at least 5% of the window charge
inside the start of the gap and some charge beyond its end. The midpoint of the
gap is the radial limit. If no gap qualifies, the longitudinal-window values
are used and the status is recorded. Unresolved longitudinal windows have
missing values. The CSVs record the full-window and final selected values.

Figure 09 uses F = Q × mean K / (relative RMS energy spread × geometric mean
normalised emittance). The energy-band plots report spectral charge separately.

## Results

The final terminal line gives the path under
results/02_comparisons/02_restricted_injection/restricted_three_way_1mm_radial_*.

- 00_selection_check contains longitudinal and radial bounds, the change
  caused by the radial cut and a ±0.5 µm longitudinal boundary check.
- 01_wake and 02_laser contain density, mode-zero and on-axis longitudinal
  fields, laser energy, spot radius and peak field.
- 03_electrons contains the four-way beam diagnostic figures 01–09,
  radial selection maps, transverse phase space and energy spectra.
  final_beam_summary_19950.csv contains the three final rows.
- 04_injection contains the prescribed densities and first saved observations
  of nitrogen electrons, including the selected 6,000-step cohort where its
  unfiltered history is available.
- 05_separatrix and 06_energy_bands contain the frozen-wake reference and
  high-energy spectral diagnostics.
