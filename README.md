# Nitrogen ionisation injection in FBPIC

The original reason for limiting the nitrogen injection region was to reduce the range of acceleration histories experienced by the nitrogen electrons, with the idea that this could potentially reduce the relative RMS energy spread of the electron beam. The simulations here follow that comparison from the unrestricted ionisation baseline through to changing the density across the taper and adding a second nitrogen window farther downstream.

## Restricting the injection region

The nitrogen was reduced to zero between 100 and 110 µm. The restricted run then goes on to develop a clearly separated high-momentum bunch near the axis, whereas the baseline still shows charge extending from low momenta up to the highest-momentum electrons in the region shown.

One of the more interesting results was that the relative spread above 20 MeV was actually larger in the restricted run for much of the propagation, even after the high-momentum bunch was distinct in phase space. The 20 MeV selection includes both the high-energy core and lower-momentum electrons. Above 100 MeV, the restricted run finishes with around 42 pC and a relative RMS energy spread of 7.7%, compared with around 24 pC and 14.7% for the unrestricted baseline.

![Relative RMS energy spread of nitrogen electrons with K ≥ 100 MeV in the unrestricted and restricted runs](results/02_comparisons/02_restricted_injection/ionisation_vs_restricted/10_cut_sensitivity/01_comparison_100mev/03_Energy_spread.png)

[Restricted run and unrestricted baseline](results/02_comparisons/02_restricted_injection/ionisation_vs_restricted/) · [Energy and near-axis cuts](results/02_comparisons/02_restricted_injection/ionisation_vs_restricted/10_cut_sensitivity/) · [Ionisation injection and the R8 downramp](results/02_comparisons/01_injection_methods/ionisation_vs_r8/)

## Comparing the density profiles through the taper

The helium density through the taper was increased to make up for the electrons lost when the nitrogen was removed. This kept the fully stripped reference density constant, but if the nitrogen K-shell electrons are left out of the calculation, the reference density actually rises from 9 to 11 × 10²⁴ m⁻³. This made it difficult to separate the effects of the density upramp and the shorter injection region on the beam.

To see how much of that change came from the upramp, the next comparison keeps the nitrogen taper at 100–110 µm and varies how much helium is added. The original restricted run gives the highest mean energy and lowest relative energy spread, whilst retaining considerably less charge than the flat and mid pre-K runs. The four-way results include the radial-gap selection used for that comparison, with the 0.1% threshold used for the main beam curves.

![Relative RMS energy spread in the four density-profile runs using K ≥ 20 MeV and the 0.1% radial-gap threshold](results/02_comparisons/02_restricted_injection/restricted_profiles_four_way_forward/03_electrons/04_Relative_energy_spread.png)

[Four-way density-profile comparison](results/02_comparisons/02_restricted_injection/restricted_profiles_four_way_forward/)

## Adding a second nitrogen window

The second set of runs adds a nitrogen window at 175–205 µm after the first injection region. At 1 mm, the comparison with the restricted control and flat pre-K run gives a way to look at how the two electron populations evolve and which features of the field and charge profiles are associated with the second injection. The 20% and 5% cases vary the nitrogen fraction in the first window while keeping the second source fixed.

![On-axis longitudinal electric field and charge profiles for electrons from the first and second nitrogen windows at iteration 19,950](results/02_comparisons/03_double_injection/injection_1mm_three_way/07_field_and_charge/02_Double_N1_N2_19950.png)

The lower panels show the charge profiles of the first and second populations in the double-injection run at the final snapshot.

[Second injection and controls](results/02_comparisons/03_double_injection/second_injection_vs_controls/) · [Three runs at 1 mm](results/02_comparisons/03_double_injection/injection_1mm_three_way/) · [20% and 5% first-window comparison](results/02_comparisons/03_double_injection/injection_1mm_20_vs_5pct/)

## Figures and analysis

[Individual runs](results/01_individual/) and [comparisons](results/02_comparisons/) contain the figures and the tables used to make them. [Simulation inputs and launchers](simulation/) and [analysis scripts](diagnostics/) are included. The analyses that read particle or field snapshots expect the original FBPIC diagnostics under `runs/`.

Run these from the project root with the `fbpic` environment active.

```bash
# Redraw the scalar figures for the original restricted comparison from the tables.
python diagnostics/ionisation/analysis.py --case restricted --tables-only

# Analyse the 1 mm comparison from the saved diagnostics.
python diagnostics/injection_1mm/analyse.py three-way
```
