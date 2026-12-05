# Nitrogen Ionisation Injection in FBPIC

Following the work carried out on [density downramp injection](https://github.com/OllieOR/FBPIC-R8-Downramp), the next injection method I wanted to investigate was ionisation injection. Whilst the addition of the density downramp had considerably increased the quantity of charge reaching relatively high energies, there were still significant limitations in terms of the quality of the accelerated electron population.

The initial focus of this investigation was therefore to compare ionisation injection with the results obtained from R8, before looking at how the properties of the accelerated electrons could be improved by changing the injection configuration.

This repository contains the simulation and analysis code for Sections 2.3, 2.5, 3.1 and 3.2 of my MPhys logbook, *Optimising Laser Wakefield Acceleration*. The subsequent [double-injection investigation](https://github.com/OllieOR/FBPIC-Double-Injection) is contained in a separate repository.

## Comparing ionisation injection with R8

The original ionisation simulation used a mixture of helium and nitrogen, with the two innermost nitrogen electrons able to undergo further ionisation in the fields of the laser. This allowed electrons to be introduced into the wake under different conditions to those investigated in the density downramp simulations.

The analysis initially focused on the differences in wake structure, laser evolution and the properties of the accelerated electrons between the two injection methods. I also wanted to investigate where the electrons which went on to reach relatively high energies originated, and how their positions in longitudinal phase space evolved.

![Longitudinal phase space in the ionisation and R8 simulations](results/comparisons/ionisation_vs_r8/03_electrons/02_Longitudinal_phase_space.png)

[Ionisation and R8 comparison](results/comparisons/ionisation_vs_r8/) · [Original ionisation simulation results](results/individual/ionisation_baseline/)

## Restricting the injection region

The original reason for limiting the nitrogen injection region was to reduce the range of acceleration histories experienced by the nitrogen electrons, with the idea that this could potentially reduce the relative RMS energy spread of the electron beam. I therefore decided to carry out an additional simulation in which the nitrogen density was reduced to zero between 100 and 110 µm.

One of the more interesting results from this comparison was the formation of a distinct high-momentum bunch in the restricted run, whilst the unrestricted run continued to show charge extending from relatively low momenta up to the highest-momentum electrons.

However, when comparing the relative RMS energy spread of electrons above 20 MeV, the spread was actually larger in the restricted run over much of the propagation distance. This was particularly interesting given how clearly separated the high-momentum bunch appeared in longitudinal phase space.

I therefore decided to investigate how sensitive the results were to the lower energy cutoff used when selecting the accelerated electrons, as well as the effects of including charge further from the axis.

![Relative RMS energy spread above 100 MeV in the unrestricted and restricted runs](results/comparisons/ionisation_vs_restricted/10_cut_sensitivity/01_comparison_100mev/03_Energy_spread.png)

Using a lower energy cutoff of 100 MeV, the restricted run finishes with around 42 pC of charge and a relative RMS energy spread of 7.7%, compared with around 24 pC and 14.7% in the unrestricted run. The 100 MeV cutoff was particularly useful in this comparison as it corresponded well with the lower edge of the isolated high-momentum bunch at the final snapshot.

The results obtained from this analysis highlighted the importance of how the accelerated population was selected when comparing the properties of the bunches produced by different simulations.

[Restricted and unrestricted comparison](results/comparisons/ionisation_vs_restricted/) · [Energy and radial cut sensitivity](results/comparisons/ionisation_vs_restricted/10_cut_sensitivity/)

## Investigating the density profile through the nitrogen taper

When initially restricting the nitrogen injection region, the helium density was increased through the taper to compensate for the reduction in the number of nitrogen electrons. Whilst this maintained a constant reference density when considering fully ionised nitrogen, the prescribed electron density prior to the ionisation of the nitrogen K-shell electrons actually increased from 9 to 11 × 10²⁴ m⁻³.

This meant that it was difficult to distinguish the effects of restricting the injection region from the effects of introducing a density upramp.

I therefore decided to carry out two additional simulations, keeping the nitrogen injection region the same whilst varying the quantity of helium added through the taper.

| Run | Prescribed pre-K electron density through the taper (10²⁴ m⁻³) |
| --- | --- |
| Flat pre-K | 9 → 9 |
| Mid pre-K | 9 → 10 |
| Original restricted | 9 → 11 |

The unrestricted ionisation baseline was also included in the comparison.

![Longitudinal phase space at iteration 10750 for the four density-profile configurations](results/comparisons/restricted_profiles_four_way_forward/03_electrons/02_Longitudinal_phase_space/phase_space_10750_all_radii.png)

### Developing a method of selecting the accelerated bunch

One of the difficulties which emerged during this comparison was that the same lower energy cutoff wasn't necessarily appropriate for each run, particularly given how much the properties of the accelerated populations changed over the propagation distance.

This led me to develop a method of selecting the leading accelerated population based on the longitudinal distribution of the near-axis charge, before investigating whether a radial cut could be used to exclude charge which had become separated from the bunch closer to the axis.

The longitudinal window is identified using nitrogen electrons with K ≥ 20 MeV, u_z ≥ 1 and r ≤ 2 µm. The radial cut is then determined using the energetic population at all radii within this window.

The radial selection used for the main comparison looks for the first qualifying 1 µm radial interval, starting at or beyond 2 µm, which contains at most 0.1% of the charge within the longitudinal window. The cut is placed at the midpoint of this interval. Additional requirements on the effective number of macroparticles and the distribution of charge inside and outside the gap are used to avoid identifying a radial separation where there isn't one.

If no radial interval satisfies these conditions, the full longitudinal selection is retained. Where the longitudinal window itself cannot be resolved, the corresponding beam measurements are left undefined.

![Relative RMS energy spread using the 0.1% radial-gap selection](results/comparisons/restricted_profiles_four_way_forward/03_electrons/04_Relative_energy_spread.png)

The original restricted run produced the highest mean energy and lowest relative RMS energy spread, whilst retaining considerably less charge than the mid and flat pre-K runs.

What was particularly interesting was the extent to which the properties of the selected population in the original restricted run changed when the radial cut was introduced. The charge being excluded was predominantly lower-momentum charge at larger radii, meaning that despite the reduction in the quantity of selected charge, there was a considerable improvement in the properties of the selected bunch.

[Three-way density-profile comparison](results/comparisons/restricted_profiles_three_way/) · [Four-way comparison](results/comparisons/restricted_profiles_four_way_forward/)

## Extending the restricted simulations

Following the results obtained from the four-way comparison, I wanted to investigate how the properties of the three restricted populations would evolve over a larger propagation distance. In particular, the lower downstream densities of the mid and flat pre-K runs might allow these runs to compensate for some of the advantages of the original restricted run over a larger acceleration distance.

The three restricted simulations were therefore extended to approximately 1 mm. The original restricted and mid pre-K runs were restarted from their checkpoints at iteration 10000, whilst the flat pre-K run was repeated from iteration zero.

Before comparing the extended simulations, the consistency of the restarted and repeated runs was investigated over the range of iterations shared with the original simulations.

[Reproducibility and checkpoint continuity](results/comparisons/restricted_1mm_comparison/00_consistency_check/)

### Evolution of the accelerated populations

The additional propagation distance revealed significant effects which weren't captured over the original 10750 iterations, allowing the effects of dephasing on the quality of the accelerated populations to be investigated.

![Mean kinetic energy of the selected populations over the extended propagation distance](results/comparisons/restricted_1mm_comparison/03_electrons/03_Mean_kinetic_energy.png)

Perhaps the most positive result from this comparison was how stable the properties of the isolated bunch in the original restricted run remained, even after dephasing. Whilst the mean energy began to decrease at around 888 µm, there was very little change in the selected charge, absolute energy spread or normalised emittance accompanying this.

| Run at iteration 19950 | Charge (pC) | Mean kinetic energy (MeV) | Relative RMS energy spread (%) |
| --- | ---: | ---: | ---: |
| Flat pre-K | 186.48 | 98.32 | 68.16 |
| Mid pre-K | 142.67 | 144.85 | 44.33 |
| Original restricted | 42.18 | 242.53 | 6.49 |

To compare the overall quality of the accelerated populations, I used a figure of merit proportional to the selected charge and mean kinetic energy, and inversely proportional to the relative RMS energy spread and the geometric mean of the normalised transverse emittances.

![Figure of merit for the three extended restricted simulations](results/comparisons/restricted_1mm_comparison/03_electrons/09_Figure_of_merit.png)

Whilst it was initially expected that the lower downstream density of the mid and flat pre-K runs might allow these runs to compensate for some of the advantages of the original restricted run, this wasn't the case. In fact, the advantage of the original restricted run in terms of figure of merit increased considerably over the additional propagation distance.

The extended simulations also allowed an optimum propagation distance of around 893 µm to be identified for the original restricted configuration according to the figure of merit over the range investigated. The figure of merit at this point was around 55.5% greater than that achieved at the end of the original propagation distance.

[Extended comparison](results/comparisons/restricted_1mm_comparison/) · [Final beam properties](results/comparisons/restricted_1mm_comparison/03_electrons/final_beam_summary_19950.csv) · [Separatrix and phase-space comparisons](results/comparisons/restricted_1mm_comparison/05_separatrix/)

### Limitations and further investigations

The main limitation of the comparisons carried out between the three restricted configurations is that both the density transition and the downstream density are varied between the three runs. Whilst the results strongly suggest that the configuration with the largest density upramp is the most favourable, it hasn't yet been established which of these two factors is primarily responsible for the formation of the isolated high-momentum bunch.

This distinction is particularly important from an optimisation perspective, as the extended simulations also highlighted potential disadvantages associated with the higher downstream density, such as earlier dephasing and greater loss of optical energy.

If the formation of the isolated bunch can be attributed primarily to the density upramp, it may be possible to retain the advantages associated with this mechanism whilst reducing the downstream density, potentially allowing for a greater useful acceleration distance.

## Figures and analysis

| Path | Contents |
| --- | --- |
| [simulation/](simulation/) | Simulation inputs, launchers and extensions |
| [diagnostics/](diagnostics/) | Diagnostic code for the individual investigations |
| [diagnostics/common/](diagnostics/common/) | Diagnostic functions shared between investigations |
| [results/individual/](results/individual/) | Individual simulation results |
| [Ionisation vs R8](results/comparisons/ionisation_vs_r8/) | Comparison of the two injection methods |
| [Restricted injection](results/comparisons/ionisation_vs_restricted/) | Restricted and unrestricted ionisation runs |
| [Density-profile comparison](results/comparisons/restricted_profiles_four_way_forward/) | Comparison of the four configurations |
| [Extended restricted comparison](results/comparisons/restricted_1mm_comparison/) | Three restricted configurations over approximately 1 mm |

The earlier analyses using the first complete wake period and the later longitudinal and radial selections have been retained separately, as they represent different stages in the development of the beam analysis.

The instantaneous on-axis separatrix model is used to investigate changes in the trapping conditions, rather than to define the later beam-quality selection.

## Running the code

The original simulations were performed using FBPIC 0.27.0. The raw field and particle diagnostics are stored separately from this repository due to their size.

Run the following commands from the repository root with the FBPIC environment active.

```bash
conda activate fbpic
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
```

### Restricted injection

The scalar figures from the original restricted comparison can be reproduced using the saved numerical tables.

```bash
python diagnostics/ionisation/analysis.py --case restricted --tables-only
```

### Density-profile and extended comparisons

These comparisons require the original FBPIC diagnostics, with the original run directory names retained under `runs/`.

```bash
python diagnostics/restricted_forward/analyse.py --help

python diagnostics/restricted_1mm/compare.py --dry-run
python diagnostics/restricted_1mm/compare.py
```

Additional diagnostics developed for the extended comparison can be run using:

```bash
python diagnostics/restricted_1mm/phase_space_overlay.py
python diagnostics/restricted_1mm/separatrix_charge_evolution.py
python diagnostics/restricted_1mm/separatrix_phase_overlay.py

python diagnostics/restricted_1mm/wake_bunch_overlay.py \
  --maps-only --iterations 10750 14000 19950
```

The simulation inputs and launchers are contained in `simulation/`, with `--help` and `--dry-run` options available where supported.

The raw HDF5 diagnostics and checkpoints are excluded from the repository. The results directories contain the figures and processed numerical data from the investigations. Some of the analysis scripts write newly generated results to separate dated directories to avoid overwriting the original results.
