# Restricted nitrogen injection with a 9 to 10 pre-K density rise

This run tests the density profile halfway between flat pre-K and the original restricted run. It uses the existing cosine nitrogen cutoff at 100–110 µm. The helium profile increases from 2.00 to 5.00 across that taper.

Densities below are in 10²⁴ m⁻³. Positions are measured from the plasma entrance.

| z (µm) | He nuclei | N nuclei | Initially free electrons | Pre-K electron density | Fully stripped electron density |
|---:|---:|---:|---:|---:|---:|
| 100 | 2.00 | 1.00 | 7.00 | 9.00 | 11.00 |
| 105 | 3.50 | 0.50 | 6.00 | 9.50 | 10.50 |
| 110 | 5.00 | 0.00 | 5.00 | 10.00 | 10.00 |

The pre-K column assumes fully ionised helium and nitrogen at N⁵⁺. FBPIC evolves the actual ionisation and electron density. The laser, mesh, two azimuthal modes, particle sampling, random seed and diagnostic cadence match the two 540 µm restricted runs.

## Run in WSL

Save the ZIP to Windows Downloads and run:

```bash
conda activate fbpic &&
cd ~/fbpic-projects/nitrogen-ionization &&
unzip -n /mnt/c/Users/ollie/Downloads/Nitrogen_Mid_PreK_100um.zip -d simulation &&
python -B simulation/Nitrogen_Mid_PreK_100um/run_mid_pre_k.py --dry-run
```

Verify that the pre-K column reads 9.00, 9.50 and 10.00. The launcher checks the existing uniform ionisation baseline. If its configuration is outside the usual run directory, supply `--baseline /path/to/ionization_run` to both commands.

Launch from the project root:

```bash
python -u simulation/Nitrogen_Mid_PreK_100um/run_mid_pre_k.py
```

Results go to `runs/restricted_100um_mid_pre_k_run/`. Terminal output is also written to `runs/restricted_100um_mid_pre_k_run.log`. Run the same launch command to resume from a saved checkpoint. The launcher recognises a completed run.

The simulation runs for 10,800 steps. Fields and forward-particle diagnostics are saved every 50 steps, with the last regular snapshot at 10,750. Unfiltered electron histories are saved every 200 steps and at 10,750. Checkpoints are scheduled every 2,000 steps.
