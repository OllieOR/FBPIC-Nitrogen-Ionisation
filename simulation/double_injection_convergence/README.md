# Double-injection convergence

Use the original 20% first-injector case, with its 100–110 µm taper and the
second nitrogen window at 175–205 µm. The existing 1 mm result is the
reference. The launcher reads the archived original input and the completed
extension manifest, checks their provenance, and uses the same gas profile,
laser, grid, timestep, initial seed and diagnostics.

| Case | Modes | Azimuthal sampling | Purpose |
| --- | ---: | ---: | --- |
| Existing 1 mm run | 2 | 8 | Reference |
| `nm3-nt16` | 3 | 16 | First check of the two-population result |
| `nm2-nt16` | 2 | 16 | Separate particle-sampling sensitivity from the effect of the extra mode |

Run each new case from iteration zero. Both run to iteration 20,000, with the
last regular diagnostic at iteration 19,950. The new mode count and particle
loading need to be present during injection. The only checkpoint the launcher
can resume is one produced in the chosen convergence run's own folder.

## Start the first run

From the nitrogen-ionization project root in the `fbpic` environment:

```bash
python -u simulation/double_injection_convergence/run.py --dry-run &&
python -u simulation/double_injection_convergence/run.py --run
```

The output is `runs/double_injection_20pct_1mm_nm3_nt16/`. Each run writes the
same diagnostics and checkpoint cadence as the reference. The initial
macroparticle sampling doubles, so expect higher memory and disk use. Run the
cases serially. If interrupted after a checkpoint, use `--resume` in place of
`--run`. Keep track of any restart when interpreting small differences.

Once complete:

```bash
python -u simulation/double_injection_convergence/compare.py
```

The comparison uses the project's existing leading-bunch analysis and saves
results under `results/02_comparisons/03_double_injection/convergence/`. It
reports the N1 and N2 spectra, longitudinal phase space, charge, mean
energy, RMS spread, transverse size and emittance at matched iterations.
The main plots use the 20 MeV cut. The final table also includes 50 and
100 MeV, and the output includes the leading-window positions and their
sensitivity. Add `--scan-step 50` to compare all regular field snapshots.
The baseline is stitched at iteration 10,000 from the original run and
its validated extension.

For the second check, add `--case nm2-nt16` to the simulation and comparison
commands. Compare the two refined settings at the same sampling to assess the
mode sensitivity. Look for a distinct second spectral peak and check how
much its charge, mean energy and spread move between cases. N1 and N2 identify
where the electrons were released. Use the spectra and longitudinal phase
space to assess whether the populations are separated. The original 20% 1 mm
extension was checkpointed. If a discrepancy first appears near its restart,
a fresh two-mode, eight-sample reference would help check restart sensitivity.
