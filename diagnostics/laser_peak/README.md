# Add peak laser field plots

From the nitrogen-ionization project root in the existing fbpic environment:

```bash
python -u diagnostics/laser_peak/add_peak_laser_field.py
```

The script adds the missing `03_Laser_peak_field.png` to the laser folder of
each existing ionisation analysis or comparison with the necessary data.
It preserves existing figures and writes each new plot's source series
to `data/peak_laser_field.csv` next to the figure.

The vertical axis is the optical diagnostic already used for the
individual ionisation and restricted figures,
`a_E = e E_opt,peak / (m_e c omega_0)`, with the input laser frequency
for `omega_0`. Flagged snapshots are left as gaps in the plot.
The original restricted comparison uses the saved laser tables supplied
with this add-on or the corresponding project tables if available.

The ionisation–R8 comparison reads the existing R8 field HDF5 files using
the project's native optical diagnostic. It uses the archived R8 comparison
iterations and entrance-relative positions. Supply the run explicitly if
automatic discovery reports no match or more than one match:

```bash
python -u diagnostics/laser_peak/add_peak_laser_field.py --r8-run /path/to/downramp_comparison/R8
```

Run that command after making the original diagnostics available if they
were moved or archived. A plot generated earlier by this script can be
redrawn from its output CSV if the PNG is removed first.
