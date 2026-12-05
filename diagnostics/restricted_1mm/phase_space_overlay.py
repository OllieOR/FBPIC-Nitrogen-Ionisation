#!/usr/bin/env python3
"""Add Section 3.1-style phase-space overlays to the existing 1 mm comparison."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from core import fields, particles, plots
from compare import measure
from figures import histogram, log_norm, XI_COLOUR
from runs import read_runs, selected_series
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

PROJECT = Path(__file__).resolve().parents[2]
REL = Path('results/comparisons/restricted_1mm_comparison')
FIELD_COLOUR = '#247f99'
SHADE = '#c9e4f2'


def verify(row, reference):
    for key in ('selection', 'radial_status', 'source_segment', 'first_wake_status'):
        if row[key] != reference[key]:
            raise ValueError(f'{row["case"]} {row["iteration"]}: {key} differs from saved comparison')
    for key in ('charge_pC', 'compact_charge_pC', 'mean_K_MeV', 'xi_rear_um', 'xi_front_um',
                'radial_cut_um', 'laser_z_um', 'distance_from_entrance_um'):
        if not np.isclose(row[key], reference[key], rtol=1e-7, atol=1e-8, equal_nan=True):
            raise ValueError(f'{row["case"]} {row["iteration"]}: {key}: {row[key]} != {reference[key]}')
    if row['selection'] != 'xi_window_K20' or not np.isfinite(row['charge_pC']) or row['charge_pC'] <= 0:
        raise ValueError('No resolved charged bunch; refusing to draw a misleading overlay.')


def negative_interval(frame, xlim):
    """Contiguous negative Ez interval about the minimum in the resolved first period.

    If the first period is unresolved, use the strongest negative field behind
    the laser in the displayed range, explicitly flagging this fallback.
    Interpolate raw on-axis zero crossings; never extrapolate a crossing.
    """
    x, y = frame.xi, frame.ez_axis
    lo, hi = frame.bucket if frame.bucket is not None else (xlim[0], min(0., xlim[1]))
    idx = np.flatnonzero((x >= lo) & (x <= hi) & (y < 0))
    if not idx.size:
        return None
    k = int(idx[np.argmin(y[idx])])
    a = b = k
    while a > 0 and y[a-1] < 0:
        a -= 1
    while b+1 < len(y) and y[b+1] < 0:
        b += 1
    def root(i,j):
        return float(x[i] - y[i]*(x[j]-x[i])/(y[j]-y[i]))
    left = root(a-1,a) if a > 0 else float(x[a])
    right = root(b,b+1) if b+1 < len(y) else float(x[b])
    return max(left, xlim[0]), min(right, xlim[1]), float(x[k])


def collect_panel(run, frame, data, reference):
    row, _, retained, radius = measure(run, data, frame)
    verify(row, reference)
    xi, uz, q = data['z'] - frame.laser_um, data['uz'], data['q']
    # Identical bin definitions to figures.make_panel in the 1 mm comparison.
    rear, front = frame.bunch.low, frame.bunch.high
    xe = .2*np.arange(np.floor(min(-28., rear-1)/.2), np.ceil(max(4., front+1)/.2)+1)
    shown = (uz >= 1.) & (xi >= xe[0]) & (xi <= xe[-1])
    ue = 1. + 3*np.arange(2 + int(uz[shown].max(initial=1.)/3))
    background = shown & particles.forward_inside(data, frame)
    maps = {}
    for key, radial in [('all_radii', np.ones(len(q), dtype=bool)), ('r_le_2um', radius <= 2.)]:
        keep = retained & radial
        # The background is the full forward nitrogen population in the saved mesh,
        # restricted only by the displayed radius (not by the energy/window cuts).
        full = background & radial
        if np.any(keep & ~full):
            raise ValueError('Selected particles missing from full background population')
        _, _, base = histogram(xi[full], uz[full], q[full], xe, ue)
        _, _, selected = histogram(xi[keep], uz[keep], q[keep], xe, ue)
        expected = row['charge_pC' if key == 'all_radii' else 'compact_charge_pC']
        if not np.isclose(selected.sum(), expected, rtol=1e-7, atol=1e-8):
            raise ValueError(f'{run.label} {frame.iteration}: plotted charge does not match saved metric')
        if not np.isclose(base.sum(), q[full].sum(), rtol=1e-7, atol=1e-8):
            raise ValueError('Background histogram lost charge')
        maps[key] = (xe, ue, base, selected)
    return dict(frame=frame, row=row, maps=maps)


def render(path, panels, iteration, mode):
    # Keep the data area clear: selection notes and shared key below the panels.
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 6.2), sharex=True, sharey=True)
    fig.subplots_adjust(left=.07, right=.865, bottom=.29, top=.84, wspace=.055)
    radius_text = 'all radii' if mode == 'all_radii' else 'r ≤ 2 µm'
    fig.suptitle(f'Longitudinal phase space · iteration {iteration:,} · {radius_text} · K ≥ 20 MeV · gap charge ≤ 0.1%', fontsize=14, y=.97)
    fig.supxlabel(fields.XI_LABEL, y=.115, fontsize=12)
    fig.supylabel('Normalised longitudinal momentum, $u_z$', x=.014, fontsize=12)
    handles = [Line2D([0],[0],color=XI_COLOUR,lw=1.3,label='Leading ξ window'),
               Patch(facecolor=SHADE,alpha=.65,label='On-axis accelerating interval'),
               Line2D([0],[0],color=FIELD_COLOUR,ls='--',lw=1.2,label='Most negative on-axis field')]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.47,.025),ncol=3,frameon=False,fontsize=9)
    hist = [a['maps'][mode] for a in panels]
    xlim = (min(h[0][0] for h in hist),max(h[0][-1] for h in hist))
    ylim = (0.,max(h[1][-1] for h in hist))
    norm = log_norm(max(h[3].max(initial=0) for h in hist))
    for ax, panel, (xe,ue,base,selected) in zip(axes,panels,hist,strict=True):
        f, row = panel['frame'], panel['row']
        interval = negative_interval(f,xlim)
        if interval is not None:
            lo,hi,peak = interval
            if hi > lo:
                ax.axvspan(lo,hi,color=SHADE,alpha=.65,lw=0,zorder=0)
            ax.axvline(peak,color=FIELD_COLOUR,ls='--',lw=1.,zorder=4)
        ax.pcolormesh(xe,ue,np.ma.masked_less_equal(base,0),cmap='magma_r',norm=norm,alpha=.23,shading='flat',zorder=1)
        image = ax.pcolormesh(xe,ue,np.ma.masked_less_equal(selected,0),cmap='magma_r',norm=norm,shading='flat',zorder=2)
        for edge in (f.bunch.low,f.bunch.high):
            ax.axvline(edge,color=XI_COLOUR,lw=1.2,zorder=3)
        cut = row['radial_cut_um']
        text = f'Radial cut: r ≤ {cut:.2f} µm' if np.isfinite(cut) else 'No radial gap cut'
        if f.bucket is None:
            text += '\nWake period unresolved'
            text += ' · peak behind laser' if interval is not None else ' · no interval shown'
        elif interval is None:
            text += '\nNo accelerating interval shown'
        ax.text(.5,-.13,text,transform=ax.transAxes,ha='center',va='top',fontsize=8,
                clip_on=False)
        ax.set(title=f'{row["case"]} · {row["distance_from_entrance_um"]:.1f} µm',xlim=xlim,ylim=ylim)
    cax = fig.add_axes([.89,.29,.018,.55])
    fig.colorbar(image,cax=cax,label='Charge per bin (pC)')
    plots.finish(fig,path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project',type=Path,default=PROJECT)
    p.add_argument('--comparison',type=Path,default=REL)
    p.add_argument('--iterations',type=int,nargs='+',help='Default: every detailed iteration in source.json')
    p.add_argument('--all-radii-only',action='store_true')
    args=p.parse_args(); project=args.project.expanduser().resolve()
    comparison=(project/args.comparison).resolve()
    dest=comparison/'03_electrons/02_Longitudinal_phase_space'
    source=comparison/'03_electrons/radial_cut_beam_metrics.csv'
    if not dest.is_dir() or not source.is_file(): p.error(f'Existing comparison not found: {comparison}')
    meta=json.loads((comparison/'source.json').read_text())
    if meta['minimum_kinetic_energy_MeV'] != 20 or meta['gap_charge_percent'] != .1:
        p.error('Expected the original K ≥ 20 MeV, 0.1% gap comparison')
    steps=sorted(set(args.iterations if args.iterations is not None else meta['detailed_iterations']))
    reference=pd.read_csv(source).set_index(['case','iteration'],verify_integrity=True)
    runs=read_runs(project)
    records={i:[] for i in steps}
    for run in runs:
        for i in steps:
            if i not in run.fields or (run.label,i) not in reference.index:
                p.error(f'Missing matched snapshot: {run.label}, {i}')
        with selected_series({i:run.fields[i] for i in steps}) as series:
            for i in steps:
                frame=fields.read_frame(series,i,run.config,save_maps=False)
                data=particles.nitrogen_snapshot(run.fields[i],i)
                records[i].append(collect_panel(run,frame,data,reference.loc[(run.label,i)]))
                del data
                print(f'Validated {run.label} · {i:,}',flush=True)
    modes=['all_radii'] if args.all_radii_only else ['all_radii','r_le_2um']
    with TemporaryDirectory(prefix='.phase-overlay-',dir=dest) as tmp:
        stage=Path(tmp)
        for i in steps:
            for mode in modes:
                render(stage/f'phase_space_{i:05d}_{mode}.png',records[i],i,mode)
            print(f'Rendered {i:,}',flush=True)
        for file in stage.iterdir(): file.replace(dest/file.name)
    print(f'Saved {len(steps)*len(modes)} overlay figures in {dest}',flush=True)

if __name__=='__main__':
    main()
