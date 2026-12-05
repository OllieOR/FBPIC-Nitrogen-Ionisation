# Nitrogen Ionisation Injection in FBPIC

Following the work carried out on [density downramp injection](https://github.com/OllieOR/FBPIC-R8-Downramp), I wanted to investigate whether ionisation injection could be used to produce a higher-energy electron bunch. This led to the original nitrogen ionisation run, before looking at the effects of restricting the nitrogen injection region and changing the density through the taper.

This repository contains the simulation and analysis code for Sections 2.3, 2.5, 3.1 and 3.2 of my MPhys logbook, *Optimising Laser Wakefield Acceleration*. The [double-injection investigation](https://github.com/OllieOR/FBPIC-Double-Injection) is being developed separately.

## Restricting the injection region

The original reason for limiting the nitrogen injection region was to reduce the range of acceleration histories experienced by the nitrogen electrons, with the idea that this could potentially reduce the relative RMS energy spread of the electron beam. I therefore reduced the nitrogen density to zero between 100 and 110 µm.

One of the more interesting results was that the restricted run developed a clearly separated high-momentum bunch, whilst the unrestricted run continued to show charge extending from relatively low momenta up to the highest-momentum electrons. Despite this, the relative energy spread above 20 MeV was larger in the restricted run over much of the propagation distance. This led me to look at the effects of the energy cutoff and the inclusion of charge further from the axis.

Using a 100 MeV cutoff, the restricted run finishes with around 42 pC and a relative RMS energy spread of 7.7%, compared with around 24 pC and 14.7% for the unrestricted run.

![Relative RMS energy spread above 100 MeV](results/comparisons/ionisation_vs_restricted/10_cut_sensitivity/01_comparison_100mev/03_Energy_spread.png)

[Ionisation and R8](results/comparisons/ionisation_vs_r8/) · [Unrestricted and restricted runs](results/comparisons/ionisation_vs_restricted/) · [Energy and radial cuts](results/comparisons/ionisation_vs_restricted/10_cut_sensitivity/)

## Changing the density through the taper

When restricting the injection region, I increased the helium density to compensate for the electrons lost as the nitrogen was removed. Whilst this maintained the fully stripped reference density, it introduced an upramp in the prescribed electron density prior to the ionisation of the nitrogen K-shell electrons (pre-K).

I therefore carried out two additional simulations which kept the nitrogen taper the same, whilst varying the helium density added through the taper.

| Run | Pre-K density through the taper (10²⁴ m⁻³) |
| --- | ---: |
| Flat pre-K | 9 → 9 |
| Mid pre-K | 9 → 10 |
| Original restricted | 9 → 11 |

The original restricted run produced the highest mean energy and lowest relative energy spread, whilst retaining considerably less charge than the other two restricted runs. The comparison also led to the development of a radial cut to distinguish the high-momentum bunch from the lower-momentum charge which was still included within the longitudinal window.

The longitudinal window is located using forward nitrogen electrons with K ≥ 20 MeV and r ≤ 2 µm. The beam properties then use all radii within this window unless a qualifying radial gap is found. The main radial selection uses the first 1 µm interval at or beyond 2 µm containing at most 0.1% of the window charge, subject to the minimum effective count and inner-charge criteria. If no gap qualifies, the full longitudinal window is retained. An unresolved longitudinal window is not treated as zero charge.

![Relative RMS energy spread for the four runs](results/comparisons/restricted_profiles_four_way_forward/03_electrons/04_Relative_energy_spread.png)

[Three-way comparison](results/comparisons/restricted_profiles_three_way/) · [Four-way comparison and selection details](results/comparisons/restricted_profiles_four_way_forward/)

## Extending the restricted runs

The next stage of the analysis focused on extending the three restricted runs to investigate whether their relative advantages remained over a larger propagation distance. The flat pre-K run was repeated from iteration zero, whilst the midpoint and original restricted runs were extended from the checkpoint at iteration 10,000. The comparison uses matched field snapshots through iteration 19,950. The consistency of the restarted and repeated runs was checked against the original results.

Whilst it was initially expected that the lower downstream density of the mid and flat pre-K runs might allow these runs to compensate for some of the advantages of the original restricted run, this wasn't the case. The original restricted run maintained a considerable advantage in terms of the figure of merit, defined as Q⟨K⟩ divided by the product of the relative RMS energy spread and the geometric mean of the two normalised transverse emittances.

![Figure of merit over the extended propagation distance](results/comparisons/restricted_1mm_comparison/03_electrons/09_Figure_of_merit.png)

| Run at iteration 19,950 | Charge (pC) | Mean energy (MeV) | Relative RMS spread (%) |
| --- | ---: | ---: | ---: |
| Flat pre-K | 186.48 | 98.32 | 68.16 |
| Mid pre-K | 142.67 | 144.85 | 44.33 |
| Original restricted | 42.18 | 242.53 | 6.49 |

The main limitation is that both the density transition and the downstream density vary between the three runs. The results suggest that the configuration with the largest upramp is favourable, but don't independently establish which of these two factors is responsible for the formation of the isolated bunch.

[Extended comparison](results/comparisons/restricted_1mm_comparison/) · [Final beam summary](results/comparisons/restricted_1mm_comparison/03_electrons/final_beam_summary_19950.csv) · [Consistency checks](results/comparisons/restricted_1mm_comparison/00_consistency_check/) · [Separatrix and phase-space overlays](results/comparisons/restricted_1mm_comparison/05_separatrix/phase_space_overlay/)

## Figures and analysis

| Path | Contents |
| --- | --- |
| [simulation/](simulation/) | Original simulation inputs, density-profile runs and extensions |
| [diagnostics/](diagnostics/) | Analysis scripts for each comparison |
| [diagnostics/common/](diagnostics/common/) | Shared diagnostic calculations |
| [results/individual/](results/individual/) | Individual simulation results |
| [results/comparisons/](results/comparisons/) | Comparisons and saved numerical data |

The earlier first-wake-period analyses and the later particle-defined longitudinal and radial selections are retained separately. The frozen on-axis separatrix model is used to investigate the trapping conditions, rather than to define the later beam-quality selection.

## Running the code

The simulations were performed using FBPIC 0.27.0. Run the following commands from the repository root with the `fbpic` environment active. The original raw field and particle diagnostics are stored separately and the scripts expect the original run directory names under `runs/`.

```bash
conda activate fbpic
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

# Replot the original restricted comparison using saved tables.
python diagnostics/ionisation/analysis.py --case restricted --tables-only

# The density-profile and extended comparisons require the original diagnostics.
python diagnostics/restricted_forward/analyse.py --help
python diagnostics/restricted_1mm/compare.py --dry-run
python diagnostics/restricted_1mm/compare.py

# Additional figures from the extended comparison.
python diagnostics/restricted_1mm/phase_space_overlay.py
python diagnostics/restricted_1mm/separatrix_charge_evolution.py
python diagnostics/restricted_1mm/separatrix_phase_overlay.py
python diagnostics/restricted_1mm/wake_bunch_overlay.py --maps-only --iterations 10750 14000 19950
```

Use the simulation launchers with `--help` or `--dry-run` to check the configurations before starting or extending a run. The raw diagnostics, checkpoints and generated working files are not included in this repository. The saved comparison folders contain the figures and processed numerical data from the investigations; a fresh scan may write a separate dated output folder to avoid replacing these results.
