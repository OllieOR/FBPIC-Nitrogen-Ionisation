"""Publication-style visualisations for fixed-width high-energy bunch charge."""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from .band import BAND_MIN_MEV, BAND_WIDTH_MEV, SECONDARY_MIN_MEV
from .plots import CASE_STYLES, finish, taper


def band_evolution(tables, config, output):
    specs = (
        ('F_band_pC', r'$F_{\rm band}$: best 20 MeV window (pC)'),
        ('F_band_center_MeV', 'Best-window centre (MeV)'),
        ('F_band_150_pC', r'Best 20 MeV window above 150 MeV (pC)'),
    )
    fig, axes = plt.subplots(3, 1, figsize=(9.3, 10.3), sharex=True, layout='constrained')
    for ax, (column, ylabel) in zip(axes, specs):
        for (label, table), (color, ls) in zip(tables.items(), CASE_STYLES, strict=True):
            data = table.sort_values('distance_from_entrance_um')
            ax.plot(data.distance_from_entrance_um, data[column], ls=ls, lw=1.7,
                    color=color, label=label, marker='.', ms=2.3)
        taper(ax, config, offset=config['p_zmin']*1e6)
        ax.set_ylabel(ylabel)
        ax.grid(axis='y', alpha=.19)
    axes[0].legend(frameon=False, fontsize=9, ncol=2)
    axes[0].set_title('Four-run leading-bunch spectral charge concentration', fontsize=14)
    axes[2].set_xlabel('Distance from plasma entrance (µm)')
    axes[0].set_ylim(bottom=-.3)
    axes[2].set_ylim(bottom=-.3)
    finish(fig, output)


def fixed_bands(tables, config, output):
    specs = (
        ('Q_K100_pC', 'Charge with K ≥ 100 MeV (pC)'),
        ('Q_K150_pC', 'Charge with K ≥ 150 MeV (pC)'),
        ('Q_fixed_150_200_pC', 'Charge within 150–200 MeV (pC)'),
    )
    fig, axes = plt.subplots(3, 1, figsize=(9.3, 10.2), sharex=True, layout='constrained')
    for ax, (key, label) in zip(axes, specs):
        for (case, data), (color, ls) in zip(tables.items(), CASE_STYLES, strict=True):
            ax.plot(data.distance_from_entrance_um, data[key], color=color, lw=1.7,
                    ls=ls, label=case, marker='.', ms=2.3)
        taper(ax, config, offset=config['p_zmin']*1e6)
        ax.set_ylabel(label)
        ax.set_ylim(bottom=-1.)
        ax.grid(axis='y', alpha=.18)
    axes[0].legend(frameon=False, fontsize=9, ncol=2)
    axes[0].set_title('Fixed energetic charge thresholds and band: comparison check', fontsize=14)
    axes[-1].set_xlabel('Distance from plasma entrance (µm)')
    finish(fig, output)


def final_spectra(populations, output):
    """populations: [(case, K_MeV, q_pC, measured_band_row), ...]."""
    stop = max(250., max((float(np.max(k)) for _,k,_,_ in populations if len(k)), default=250.))
    edges = np.arange(0., np.ceil(stop/5)*5 + 10, 5.)
    fig, axes = plt.subplots(len(populations), 1, figsize=(9.3, 3.0*len(populations)),
                             sharex=True, layout='constrained')
    if len(populations) == 1:
        axes = [axes]
    for ax, (label, K, q, row), (color, ls) in zip(axes, populations, CASE_STYLES, strict=True):
        hist, _ = np.histogram(K, bins=edges, weights=q)
        ax.stairs(hist, edges, color=color, lw=1.8)
        if np.isfinite(row['F_band_low_MeV']):
            low, high = row['F_band_low_MeV'], row['F_band_high_MeV']
            ax.axvspan(low, high, color=color, alpha=.16)
            annotation = f"Best 20 MeV band = {row['F_band_pC']:.1f} pC (centre {row['F_band_center_MeV']:.1f} MeV)"
        else:
            annotation = 'No statistically resolved high-energy band'
        ax.axvline(BAND_MIN_MEV, color='.45', ls='--', lw=1.)
        ax.text(.985, .89, f'{label}\n{annotation}', ha='right', va='top',
                fontsize=9.5, transform=ax.transAxes)
        ax.set_ylabel('Charge per 5 MeV (pC)')
        ax.grid(axis='y', alpha=.18)
        ax.set_ylim(bottom=0.)
        ax.set_xlim(80, max(255, edges[-1]))
    axes[0].set_title('Final matched snapshot: leading-bunch energy spectra (high-energy region)', fontsize=14)
    axes[-1].set_xlabel('Electron kinetic energy K (MeV)')
    finish(fig, output)


def write_all(tables, config, folder, populations):
    folder.mkdir(parents=True, exist_ok=True)
    band_evolution(tables, config, folder/'11_Band_limited_charge.png')
    fixed_bands(tables, config, folder/'12_Fixed_band_thresholds.png')
    final_spectra(populations, folder/'13_Final_high_energy_spectra.png')
