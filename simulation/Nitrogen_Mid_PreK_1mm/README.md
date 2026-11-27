# Midpoint pre-K-shell run to 1 mm

The extension continues the original midpoint run from iteration 10,000. The
plasma extends to 1.2 mm so the moving window stays inside the plateau up to
1 mm of travel. The midpoint 100–110 µm nitrogen taper still raises the
pre-K-shell electron density from 9 to 10 × 10²⁴ m⁻³. Grid, particle sampling,
laser and diagnostic cadence follow the archived midpoint input.

From the project root in the VS Code WSL terminal, run

    conda activate fbpic
    cd "$HOME/fbpic-projects/nitrogen-ionization" &&
      unzip -n "/mnt/c/Users/ollie/Downloads/Nitrogen_Mid_PreK_1mm_Extension.zip" -d . &&
      python -B -u simulation/Nitrogen_Mid_PreK_1mm/extend.py --dry-run &&
      python -B -u simulation/Nitrogen_Mid_PreK_1mm/extend.py --run

The original run needs its archived input under
    runs/restricted_100um_mid_pre_k_run/run_input.py
and the exact iteration-10,000 checkpoint under
    runs/restricted_100um_mid_pre_k_run/checkpoints/proc0/hdf5/
If the original run configuration is absent, the dry-run checks the archived
input against the audited midpoint copy and verifies the checkpoint layout and
time.

The new run writes to
    runs/restricted_100um_mid_pre_k_1mm_extension/
The last field and particle-history snapshot is iteration 19,950. The final
checkpoint is at iteration 20,000. Use original snapshots below iteration
10,000 and extension snapshots from iteration 10,000 onwards for a full trace.

If a run is interrupted, repeat the same run command. It resumes a valid
extension checkpoint when available and archives extension diagnostics at or after
the restart point before replacing those snapshots. The archive remains in the
extension folder.

For an optional short restart check, use

    python -B -u simulation/Nitrogen_Mid_PreK_1mm/extend.py --smoke-test

This writes to the separate extension folder ending in _smoke and stops at
iteration 10,051 so the iteration-10,050 diagnostic is saved. After the full run,
compare the common snapshots against the original with

    python -B -u simulation/Nitrogen_Mid_PreK_1mm/extend.py --overlap-report

The overlap report compares mode-resolved E_z and forward nitrogen electrons
with K ≥ 20 MeV over the saved window.
