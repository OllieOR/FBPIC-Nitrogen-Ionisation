#!/usr/bin/env python3
"""Replot the LWFA figure of merit from saved radial-cut diagnostics.

Usage:
  python replot_figure_of_merit.py PATH_TO_ZIP_OR_FOLDER_OR_CSV
  python replot_figure_of_merit.py PATH --out-dir OUTPUT --compare-old
No particle data or new PIC simulations are required.
"""
import argparse
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

CASES = {
    'Flat pre-K': '#24698a',
    'Mid pre-K': '#b26349',
    'Original restricted': '#117d73',
    'Unrestricted ionisation': '#794b91',
}
CSV_NAME = 'radial_cut_beam_metrics.csv'
NEW = 'F_improved_pC_per_mm_mrad'
OLD = 'F_energy_weighted_pC_MeV_per_mm_mrad'


def read_data(source):
    if source.is_dir():
        matches = list(source.rglob(CSV_NAME))
        if len(matches) != 1:
            raise ValueError(f'Expected exactly one {CSV_NAME} in {source}; found {len(matches)}. Pass the exact CSV instead.')
        return pd.read_csv(matches[0])
    if source.suffix.lower() == '.zip':
        with ZipFile(source) as z:
            matches = [n for n in z.namelist() if Path(n).name == CSV_NAME]
            if len(matches) != 1:
                raise ValueError(f'Expected exactly one {CSV_NAME} in ZIP; found {len(matches)}.')
            with z.open(matches[0]) as f:
                return pd.read_csv(f)
    return pd.read_csv(source)


def calculate(df):
    required = ['case', 'iteration', 'distance_from_entrance_um', 'selection',
                'charge_pC', 'mean_K_MeV', 'rms_spread_MeV',
                'normalised_emittance_x_mm_mrad', 'normalised_emittance_y_mm_mrad']
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f'Missing required columns: {sorted(missing)}')
    # Keep the radial-window series used in Sections 3.1.7–3.1.9.
    # The additional late high-momentum selection is a separate diagnostic.
    allowed = ['xi_window_K20', 'unresolved_xi']
    skipped = df.loc[~df.selection.isin(allowed), 'selection'].value_counts()
    if not skipped.empty:
        print('Excluded alternative selections:', skipped.to_dict())
    d = df.loc[df.selection.isin(allowed)].copy()
    if d.duplicated(['case', 'iteration']).any():
        raise ValueError('Duplicate case/iteration rows remain after selection filtering.')
    if set(d.case) != set(CASES):
        raise ValueError(f'Unexpected run labels: {sorted(set(d.case))}')
    if 'minimum_K_MeV' in d and not np.allclose(d.minimum_K_MeV, 20):
        raise ValueError('Expected K >= 20 MeV data.')
    if 'max_gap_charge_percent' in d and not np.allclose(d.max_gap_charge_percent, 0.1):
        raise ValueError('Expected 0.1% radial gap criterion.')
    q, k, s, ex, ey = (pd.to_numeric(d[c], errors='coerce') for c in required[4:])
    valid = (np.isfinite(q) & np.isfinite(k) & np.isfinite(s) & np.isfinite(ex) &
             np.isfinite(ey) & (q > 0) & (k > 0) & (s > 0) & (ex > 0) & (ey > 0))
    d['F_valid'] = valid
    d[NEW] = np.nan
    d[OLD] = np.nan
    d.loc[valid, NEW] = q[valid]*k[valid]/(s[valid]*np.sqrt(ex[valid]*ey[valid]))
    d.loc[valid, OLD] = d.loc[valid, NEW]*k[valid]
    return d.sort_values(['case', 'iteration'])


def plot(d, output, column=NEW):
    plt.rcParams.update({'font.size': 15, 'axes.labelsize': 15, 'xtick.labelsize': 15,
                         'ytick.labelsize': 15, 'axes.linewidth': 1.1, 'figure.facecolor': 'white'})
    fig, ax = plt.subplots(figsize=(14.4, 8))
    ax.axvspan(100, 110, color='#d5ad60', alpha=.25, linewidth=0, zorder=0)
    for case, color in CASES.items():
        run = d.loc[d.case.eq(case)].sort_values('iteration')
        # NaNs are retained: unresolved samples are not replaced by zeros or interpolated.
        ax.plot(run.distance_from_entrance_um, run[column], color=color,
                linestyle='--', linewidth=2.4, marker='o', markersize=3.3,
                markeredgewidth=0, label=case)
    ax.set_yscale('log')
    ax.set_xlim(-5, 532)
    ax.set_xlabel('Distance from plasma entrance (µm)')
    ax.set_ylabel('F (pC / mm·mrad)' if column == NEW else 'F (pC·MeV / mm·mrad)')
    ax.grid(axis='y', which='major', alpha=.22)
    title = 'Figure of merit' if column == NEW else 'Energy-weighted figure of merit'
    fig.suptitle(f'{title} · forward nitrogen, K ≥ 20 MeV · gap charge ≤ 0.1%',
                 fontsize=21, y=.98)
    handles = [Line2D([0], [0], color=c, lw=2.7, linestyle='--', label=n) for n,c in CASES.items()]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5,.935),
               ncol=3, frameon=False, fontsize=13, handlelength=2.3)
    fig.subplots_adjust(left=.075, right=.995, top=.845, bottom=.105)
    fig.savefig(output, dpi=160, facecolor='white')
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path, help='ZIP, folder or exact radial-cut CSV')
    p.add_argument('--out-dir', type=Path, help='Output directory; defaults to source folder or ZIP/CSV parent')
    p.add_argument('--compare-old', action='store_true', help='Also reproduce the previous energy-weighted metric as a separate plot')
    args = p.parse_args()
    source = args.source.expanduser().resolve()
    out = args.out_dir or (source if source.is_dir() else source.parent)
    out.mkdir(parents=True, exist_ok=True)
    d = calculate(read_data(source))
    d.to_csv(out / 'figure_of_merit_recalculated.csv', index=False)
    plot(d, out / '09_Figure_of_merit_improved.png')
    if args.compare_old:
        plot(d, out / '09_Figure_of_merit_energy_weighted.png', OLD)
    final = d.loc[d.iteration.eq(10750), ['case', 'iteration', 'distance_from_entrance_um', NEW, OLD]]
    print('\nFinal snapshot (iteration 10750):')
    print(final.sort_values(NEW, ascending=False).to_string(index=False, float_format=lambda x: f'{x:.3f}'))
    print(f'\nSaved plots and recalculated CSV in {out.resolve()}')

if __name__ == '__main__':
    main()
