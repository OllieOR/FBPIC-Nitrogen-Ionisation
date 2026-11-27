# Restricted nitrogen injection with a flat pre-K-shell density reference

This control uses the original 20 µm entrance ramp and the same 100–110 µm
nitrogen taper as the completed restricted run. The helium profile is set so
`2*n_He + 5*n_N = 9e24 m^-3` after the entrance ramp. This reference assumes
fully ionised helium and nitrogen at N5+. The simulation evolves the ion
charge states and free-electron density self-consistently.

The values below are in 10²⁴ m⁻³. Positions are measured from the plasma entrance.

| z (µm) | He nuclei | N nuclei | Initially free electrons | Pre-K-shell reference | Fully stripped reference |
|---:|---:|---:|---:|---:|---:|
| 100 | 2.00 | 1.00 | 7.00 | 9.00 | 11.00 |
| 105 | 3.25 | 0.50 | 5.75 | 9.00 | 10.00 |
| 110 | 4.50 | 0.00 | 4.50 | 9.00 | 9.00 |

The input uses the same laser, mesh, timestep, particles per cell, two azimuthal
modes, seed, and diagnostic cadence as the previous restricted run. It runs
for 10,800 steps and saves the last regular field snapshot at iteration 10,750.

## Run in WSL

Extract the ZIP under `~/fbpic-projects/nitrogen-ionization/simulation/` so
that the launcher is at `simulation/Nitrogen_Flat_PreK_100um/run_flat_pre_k.py`.
Keep the three input files from the ZIP together.

```bash
conda activate fbpic
cd ~/fbpic-projects/nitrogen-ionization
python -B simulation/Nitrogen_Flat_PreK_100um/run_flat_pre_k.py --dry-run
```

The dry run checks the density profile and the archived uniform-ionisation
configuration. Expect the pre-K-shell column to read 9.00 at each position.
Then start the simulation:

```bash
python -u simulation/Nitrogen_Flat_PreK_100um/run_flat_pre_k.py
```

The new run writes its fields, particle histories, archived input, configuration
and checkpoints under `runs/restricted_100um_flat_pre_k_run/`. The log is
`runs/restricted_100um_flat_pre_k_run.log`. Run the same command to resume from a
checkpoint belonging to this control. A completed run is recognised and skipped.
If the uniform baseline is stored elsewhere, pass `--baseline /path/to/baseline`.
