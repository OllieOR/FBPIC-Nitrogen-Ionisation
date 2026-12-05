# Comparing the density profile through the nitrogen taper

Two additional runs were performed to see how much of the difference from the ionisation baseline came from the density upramp. Both runs started with the same gas mixture as the original restricted run, with the nitrogen again reduced to zero between 100 and 110 µm. The laser and numerical settings were kept the same as well. What differed between the runs was how much helium was added through the taper, which gave the three runs three different prescribed density profiles after the taper. The unrestricted ionisation baseline is included as the fourth run.

| Restricted run | Helium density after the taper (10²⁴ m⁻³) | Prescribed pre-K-shell electron density across the taper (10²⁴ m⁻³) |
| --- | ---: | ---: |
| Flat pre-K | 4.5 | 9 → 9 |
| Mid pre-K | 5.0 | 9 → 10 |
| Original restricted | 5.5 | 9 → 11 |

It’s also worth noting that changing how much helium is added changes how much the density rises through the taper, as well as the density the laser then propagates through. Both changes need to be considered when comparing the runs.

## Laser evolution and longitudinal phase space

The four runs show different levels of broadening following the nitrogen taper, which corresponds to the change in the density profile. By the final snapshot, the original restricted run levels off near 8.6 µm, whilst the mid and flat pre-K runs reach around 10.0 and 11.3 µm. The baseline is still broadening at the end and reaches around 12.8 µm.

![Laser spot radius for the flat pre-K, mid pre-K, original restricted and unrestricted runs](02_laser/02_Laser_spot_radius.png)

The original restricted run kept the strongest accelerating field. The charge profile shows where the charge peaks, but it doesn’t show whether the electrons which reach the highest momenta are also at this position. By the final snapshot, the original restricted run reaches u_z ≈ 430, with the peak in the longitudinal charge profile around 2.8 µm ahead of the most negative on-axis field. The separation from the lower-momentum charge is also visible at all radii by this point. At around 194 µm, including the off-axis charge made the separation much less clear than it was within 2 µm of the axis.

![All-radii longitudinal phase space for the four runs at iteration 10,750](03_electrons/02_Longitudinal_phase_space/phase_space_10750_all_radii.png)

[Wake and on-axis field](01_wake/) · [Phase-space snapshots](03_electrons/02_Longitudinal_phase_space/) · [Separatrices](05_separatrix/)

## Comparing the accelerated bunch

The original restricted run gives the highest mean energy and lowest relative energy spread, whilst retaining considerably less charge than the flat and mid pre-K runs. The mid pre-K run generally acts as an in-between run in terms of charge, mean energy and relative energy spread. The original restricted run finishes at iteration 10,750 with around 42 pC, a mean kinetic energy of 196 MeV and a relative RMS spread of 7.7% in the 0.1% radial-gap selection. At this snapshot, those values agree with the earlier 100 MeV selection for the same run.

![Accelerated nitrogen charge across the four runs using the 0.1% radial-gap threshold](03_electrons/01_Main_accelerated_charge.png)

The beam curves start with forward nitrogen electrons at K ≥ 20 MeV inside the resolved longitudinal bunch window. To see whether the outer charge is separated from the bunch closer to the axis, the analysis looks for a 1 µm radial interval starting at or beyond 2 µm. The first qualifying interval must contain at most 0.1% of the charge in the longitudinal selection, with at least 5% of the charge inside the inner edge and some charge outside the outer edge. The cut is placed at the midpoint of that interval. If no interval meets these conditions, the curves use the full longitudinal selection. Where the longitudinal window is unresolved, the beam measurements are left blank.

The [0.5%](03_electrons/sensitivity/radial_0p5pct/), [1%](03_electrons/sensitivity/radial_1pct/) and [no radial cut](03_electrons/sensitivity/no_radial_cut/) results use the same longitudinal window and energy floor. This gives a way to see how much of the difference in charge, spread and emittance comes from the radial selection. The figure of merit multiplies charge by mean kinetic energy and divides by the product of relative RMS energy spread and the geometric mean of the two normalised transverse emittances.

[Relative RMS energy spread](03_electrons/04_Relative_energy_spread.png) · [Figure of merit](03_electrons/09_Figure_of_merit.png) · [Beam metrics and cut radii](03_electrons/data/radial_cut_beam_metrics.csv)

The [injection figures](04_injection/) show where the tracked electrons were first observed and when charge first entered the forward bunch selection. The [selection checks](00_selection_check/) and [energy-band results](06_energy_bands/) give some context for the beam measurements.

## Repeating the radial comparison

Run from the repository root in the `fbpic` environment with the original particle diagnostics available under `runs/`. The command writes separate threshold folders under `03_electrons/`. Each includes the beam measurements before the radial cut.

```bash
python -B -u diagnostics/restricted_forward/radial_cuts.py --min-energy 20 --gap-charge-percent 0.1 0.5 1
```
