# Flat pre-K ionisation run with 1 mm of window travel

This is a fresh 20,000-step run of the flat control. It saves to
`runs/restricted_100um_flat_pre_k_1mm_run/`. The plasma extends to 1,200 µm
so the moving window stays on the plateau. The nitrogen mixture is retained
through 100 µm and tapers to zero at 110 µm. The helium profile gives a
prescribed pre-K-shell reference of 9 × 10²⁴ m⁻³ after the entrance ramp.
Laser settings, resolution, particle sampling and seed match the 540 µm
control.

## Install and launch from WSL

```bash
conda activate fbpic
cd ~/fbpic-projects/nitrogen-ionization &&
mkdir -p simulation &&
unzip -o "/mnt/c/Users/ollie/Downloads/Nitrogen_Flat_PreK_1mm.zip" -d simulation &&
python simulation/Nitrogen_Flat_PreK_1mm/run_flat_pre_k.py --dry-run &&
df -h .
```

Then launch in the existing FBPIC environment.

```bash
python -u simulation/Nitrogen_Flat_PreK_1mm/run_flat_pre_k.py
```

The launcher writes a log to `runs/restricted_100um_flat_pre_k_1mm_run.log`.
Rerun the launch command to resume from the latest saved checkpoint if the
run is interrupted after its first checkpoint at iteration 2,000.
The last regular snapshot is at 19,950 and the final checkpoint is at 20,000.
The short control and earlier rising-density run have separate output paths.

## Disk budget

| Directory | Cadence | Estimated size |
|---|---|---:|
| `diags/hdf5` | 400 frames, every 50 steps. E, B, both electron charge-density fields, and both forward electron populations with IDs and gathered fields. | 20–36 GiB |
| `particle_history/hdf5` | 101 frames, every 200 steps plus 19,950. Unfiltered nitrogen K-shell electrons and IDs. | 3–6 GiB |
| `checkpoints` | 10 full restart states, every 2,000 steps. | 5–8 GiB |
| **Total** | | **About 30–50 GiB** |

Budget **60 GiB of free space** before starting. The field mesh takes around
22 MiB per regular frame. Each saved forward electron record adds 112 bytes,
and each unfiltered nitrogen history record adds 64 bytes. The actual sizes
vary with the evolving macroparticle counts. The estimate uses measured
FBPIC field output and particle counts from the earlier restricted analysis
as a guide. It excludes your existing runs and any extra copies or archives.
Check the WSL filesystem with `df -h .` and the Windows drive backing WSL
with `df -h /mnt/c` if it is on C:.

Regular diagnostics cover both electron species at the same cadence as
before. Saving unfiltered histories for nitrogen alone avoids repeatedly
dumping the full background-electron population.

## Analyse

From the project root, point the existing quicklook at the longer run.

```bash
python Restricted_Ionisation_Quicklook/quicklook.py \
  --flat runs/restricted_100um_flat_pre_k_1mm_run \
  --flat-only --stride 100 --output restricted_quicklook_1mm
```

Look at the late trends in core charge, mean and maximum energy, normalised
emittance, and the accelerating field to establish where this bunch stops
gaining energy.
