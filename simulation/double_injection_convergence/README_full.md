# Full double-injection convergence diagnostics

Plot the completed original 1 mm double-injection run and the fresh three-mode
run using the diagnostic set from the earlier 20% versus 5% comparison.
Both runs here use the original 20% N1 gas profile and the same N2 injection
window. The reference uses `Nm=2, p_nt=8`, and the refined run uses
`Nm=3, p_nt=16`.

Extract this archive into the same nitrogen-ionization project where you
installed `Double_Injection_Convergence.zip`. From the project root:

```bash
conda activate fbpic
python -u simulation/double_injection_convergence/full_compare.py --case nm3-nt16
```

The command reads the original short run and its 1 mm continuation as a single
reference trajectory, with matched snapshots through iteration 19950. The
400 saved field snapshots and 101 particle history snapshots are checked for
each resolution. The fresh run starts at iteration zero. Use `--dry-run` to
check the input files and configurations before rendering.

The analysis writes a new `full_nm3-nt16_*` folder under
`results/02_comparisons/03_double_injection/convergence/`.

| Folder | Contents |
| --- | --- |
| `00_Run_validation` | Original and restarted reference overlap |
| `00_selection_check` | Leading boundaries, charge gaps and cut sensitivity |
| `01_wake` | Electron density, longitudinal field maps and on-axis field |
| `02_laser` | Optical energy, spot radius and peak field |
| `03_electrons` | Charge, energy, spread, transverse size, emittance, divergence, compact fraction and energy-cut checks. Also includes spectra and longitudinal phase space. |
| `04_injection` | Prescribed densities, first sampled appearances and the iteration-6000 cohort |
| `05_separatrix` | Frozen wake comparisons at matched stages |
| `06_energy_bands` | Best 20 MeV band and the band above 150 MeV |
| `07_field_and_charge` | On-axis field and longitudinal charge-density plots |
| `08_particle_tracking` | Fixed-ID energy, longitudinal position and particle-gathered field |
| `09_source_data` | Matched beam tables, selection sensitivity and final differences |

The main beam plots use the leading selection at K ≥ 20 MeV. Both origins
are also compared at 100 MeV, with an additional 50 MeV check for N2.
`final_spectra.png` and its CSV compare the endpoint populations directly.
The N1 and N2 species are tracked separately throughout.
