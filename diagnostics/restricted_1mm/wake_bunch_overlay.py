#!/usr/bin/env python3
"""Add selected-bunch overlays to the restricted 1 mm wake diagnostics."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
from core import plots, fields, particles, measurements
from compare import measure
from runs import read_runs, selected_series
from figures import grid, XI_COLOUR
from matplotlib.lines import Line2D

PROJECT = Path(__file__).resolve().parents[2]
REL = Path('results/comparisons/restricted_1mm_comparison')
STEPS = (10750, 14000, 19950)
DX, DR = .2, .25  # um; charge bins, not field resolution
OVERLAY_FILES = [
    'bunch_wake_summary.csv',
    'bunch_wake_charge_profiles.csv',
]


def verify(row, reference):
    for key in ('selection', 'radial_status', 'source_segment'):
        if row[key] != reference[key]:
            raise ValueError(f'{row["case"]} {row["iteration"]}: {key} differs from saved comparison')
    for key in ('charge_pC','mean_K_MeV','xi_rear_um','xi_front_um','radial_cut_um','laser_z_um', 'distance_from_entrance_um'):
        if not np.isclose(row[key], reference[key], rtol=1e-7, atol=1e-8, equal_nan=True):
            raise ValueError(f'{row["case"]} {row["iteration"]}: {key}: computed {row[key]} vs saved {reference[key]}')
    if row['selection'] != 'xi_window_K20' or not np.isfinite(row['charge_pC']) or row['charge_pC'] <= 0:
        raise ValueError('No resolved charged bunch; refusing to draw a misleading overlay.')


def collect(runs, reference, steps):
    records = []
    for run in runs:
        with selected_series({i: run.fields[i] for i in steps}) as series:
            for i in steps:
                frame = fields.read_frame(series, i, run.config, save_maps=True)
                data = particles.nitrogen_snapshot(run.fields[i], i)
                row, _, retained, radius = measure(run, data, frame)
                verify(row, reference.loc[(run.label, i)])
                xi = data['z'][retained] - frame.laser_um
                r = radius[retained]
                q = data['q'][retained]
                if not np.all(np.isfinite(xi) & np.isfinite(r) & np.isfinite(q)):
                    raise ValueError('Non-finite selected particle data')
                records.append(dict(frame=frame, row=row, xi=xi, r=r, q=q))
                print(f'Validated {run.label}, {i}: {q.sum():.6f} pC', flush=True)
    return records


def prepare(records):
    frames = [a['frame'] for a in records]
    # Match the full axis coverage of the standard wake field maps.
    left = min(float(np.min(f.xi)) for f in frames)
    right = max(float(np.max(f.xi)) for f in frames)
    xlim_map = (left, right)
    # Keep the on-axis plots focused on the first bucket and selected bunch, matching the earlier version.
    lo = max(-28., left)
    hi = min(10., right)
    xe = DX*np.arange(np.floor(lo/DX), np.ceil(hi/DX)+1)
    xlim_line = (xe[0], xe[-1])
    rmax_overlay = max(12., max(a['r'].max() for a in records)+DR)
    re = DR*np.arange(0, np.ceil(rmax_overlay/DR)+1)
    rlim_map = (min(float(np.min(f.r)) for f in frames), max(float(np.max(f.r)) for f in frames))
    rlim_overlay = (-re[-1], re[-1])
    for a in records:
        H = np.histogram2d(a['xi'], a['r'], bins=(xe,re), weights=a['q'])[0].T
        if not np.isclose(H.sum(), a['q'].sum(), rtol=1e-10, atol=1e-9):
            raise ValueError('Histogram omitted selected charge')
        a['density'] = H/(DX*DR)
        a['line'] = H.sum(axis=0)/DX
    fieldmax = max(1., *(np.percentile(np.abs(f.ez),99.5) for f in frames))
    tracemax = 1.06*max(1., *(np.max(np.abs(f.ez_axis)) for f in frames))
    qmax = 1.12*max(1., *(a['line'].max() for a in records))
    return xe, re, xlim_map, rlim_map, xlim_line, rlim_overlay, fieldmax, tracemax, qmax


def title(a):
    return f'{a["row"]["case"]} · {a["row"]["distance_from_entrance_um"]:.1f} µm'


def shade(ax,a):
    f=a['frame']
    ax.axvspan(f.bunch.low, f.bunch.high, color=XI_COLOUR, alpha=.09, lw=0)
    ax.axvline(0, ls=':', color='.5', lw=.8)


def standard_map_limits(runs, records, comparison):
    # Reproduce figures.render's limits from the original detailed stage list.
    stages=json.loads((comparison/'source.json').read_text())['detailed_iterations']
    cached={(a['row']['case'],a['frame'].iteration):a['frame'] for a in records}
    left, right, fmax = -np.inf, np.inf, 1.
    for run in runs:
        missing={i:run.fields[i] for i in stages if (run.label,i) not in cached}
        def update(f):
            nonlocal left,right,fmax
            left=max(left,float(f.xi[0])); right=min(right,float(f.xi[-1]))
            fmax=max(fmax,float(np.percentile(np.abs(f.ez[np.abs(f.r)<=12]),99.5)))
        for i in stages:
            if (run.label,i) in cached: update(cached[run.label,i])
        if missing:
            with selected_series(missing) as series:
                for i in missing:
                    update(fields.read_frame(series,i,run.config,save_maps=True))
    xlim=(max(-28.,left),min(10.,right))
    if xlim[0]>=xlim[1]: raise ValueError('No shared standard map coverage')
    return xlim,fmax


def render(records, steps, dest, map_limits, maps_only=False):
    xe,re,xlim_map,rlim_map,xlim_line,rlim_overlay,fmax,tmax,qmax=prepare(records)
    map_xlim,map_fmax=map_limits
    xc=(xe[:-1]+xe[1:])/2; rc=(re[:-1]+re[1:])/2
    profile_rows=[]; summary=[]
    for i in steps:
        subset=[a for a in records if a['frame'].iteration==i]
        if len(subset)!=3: raise ValueError('Expected three cases per iteration')
        fig,axes=grid(f'Longitudinal electric field and selected bunch · {i:,}', fields.XI_LABEL, 'Transverse position (µm)')
        for ax,a in zip(axes,subset,strict=True):
            f=a['frame']
            im=ax.pcolormesh(measurements.edges(f.xi), measurements.edges(f.r), f.ez,
                             cmap='RdBu_r', vmin=-map_fmax, vmax=map_fmax, shading='flat')
            shade(ax,a)
            # Occupied charge bins, mirrored only for visualisation.
            jj,kk=np.nonzero(a['density']>0)
            ax.scatter(xc[kk],rc[jj],s=4,c='black',alpha=.15,linewidths=0)
            ax.scatter(xc[kk],-rc[jj],s=4,c='black',alpha=.15,linewidths=0)
            ax.set(title=title(a),xlim=map_xlim,ylim=(-12,12))
        fig.colorbar(im,ax=list(axes),label='Mode-0 E_z (GV/m)',extend='both')
        plots.finish(fig,dest/f'electric_field_bunch_{i:05d}.png')
        if maps_only: continue

        fig,axes=grid(f'On-axis longitudinal field and selected charge · {i:,}',fields.XI_LABEL,'On-axis E_z (GV/m)')
        for j,(ax,a) in enumerate(zip(axes,subset,strict=True)):
            f=a['frame']; shade(ax,a)
            ax.plot(f.xi,f.ez_axis,color=plots.BLUE,lw=1.35)
            ax.axhline(0,color='.65',lw=.7)
            twin=ax.twinx()
            twin.stairs(a['line'],xe,baseline=0,fill=True,color=XI_COLOUR,alpha=.18)
            twin.stairs(a['line'],xe,color=XI_COLOUR,lw=1.3)
            twin.set_ylim(0,qmax); twin.tick_params(axis='y',colors=XI_COLOUR,labelright=j==2,right=j==2)
            if j==2: twin.set_ylabel('Selected dQ/dξ (pC/µm)',color=XI_COLOUR)
            ax.set(title=title(a),xlim=xlim_line,ylim=(-tmax,tmax))
            if j==0:
                ax.legend(handles=[
                    Line2D([0],[0],color=plots.BLUE,label='On-axis field'),
                    Line2D([0],[0],color=XI_COLOUR,label='Selected charge')
                ],loc='lower left',fontsize=8,frameon=True)
            row=a['row']; q=a['q']; xi=a['xi']
            valid=(xi>=f.xi[0])&(xi<=f.xi[-1]); zfield=np.interp(xi[valid],f.xi,f.ez_axis)
            weights=q[valid]; mean,sigma=measurements.moment(zfield,weights)
            summary.append(dict(case=row['case'],iteration=i,distance_from_entrance_um=row['distance_from_entrance_um'],charge_pC=q.sum(),xi_mean_um=measurements.moment(xi,q)[0],xi_rms_um=measurements.moment(xi,q)[1],xi_rear_um=row['xi_rear_um'],xi_front_um=row['xi_front_um'],radial_cut_um=row['radial_cut_um'],axis_field_covered_charge_fraction=weights.sum()/q.sum(),charge_weighted_axis_Ez_GVm=mean,charge_weighted_axis_Ez_rms_GVm=sigma,axis_Ez_negative_charge_fraction=weights[zfield<0].sum()/weights.sum() if weights.sum()>0 else np.nan))
            for k in range(len(xc)):
                profile_rows.append(dict(case=row['case'],iteration=i,xi_low_um=xe[k],xi_high_um=xe[k+1],charge_pC=a['line'][k]*DX,dQ_dxi_pC_per_um=a['line'][k],axis_Ez_GVm=np.interp(xc[k],f.xi,f.ez_axis,left=np.nan,right=np.nan)))
        plots.finish(fig,dest/f'on_axis_field_bunch_{i:05d}.png')
    if not maps_only:
        pd.DataFrame(summary).to_csv(dest/'bunch_wake_summary.csv',index=False)
        pd.DataFrame(profile_rows).to_csv(dest/'bunch_wake_charge_profiles.csv',index=False)


def clean_outputs(dest):
    for i in range(10000, 20001, 50):
        for stem in ('electric_field_bunch', 'on_axis_field_bunch'):
            path = dest/f'{stem}_{i:05d}.png'
            if path.exists():
                path.unlink()
    for name in OVERLAY_FILES:
        path = dest/name
        if path.exists():
            path.unlink()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project',type=Path,default=PROJECT)
    p.add_argument('--comparison',type=Path,help='Existing comparison folder (absolute or project-relative)')
    p.add_argument('--iterations',type=int,nargs='+',default=STEPS)
    p.add_argument('--maps-only',action='store_true',help='Replace only electric-field bunch maps; preserve on-axis plots and CSVs')
    p.add_argument('--clean', action='store_true', help='Delete previously generated bunch-overlay outputs before plotting')
    args=p.parse_args(); project=args.project.expanduser().resolve()
    comparison=(project/(args.comparison or REL)).resolve()
    dest=comparison/'01_wake'; source=comparison/'03_electrons/radial_cut_beam_metrics.csv'
    if not dest.is_dir() or not source.is_file(): p.error(f'Existing comparison not found: {comparison}')
    if args.clean and args.maps_only: p.error('Use --maps-only without --clean to preserve existing on-axis outputs')
    steps=sorted(set(args.iterations))
    reference=pd.read_csv(source).set_index(['case','iteration'],verify_integrity=True)
    runs=read_runs(project)
    for run in runs:
        for i in steps:
            if i not in run.fields or (run.label,i) not in reference.index: p.error(f'Missing matched snapshot: {run.label}, {i}')
    records=collect(runs,reference,steps)
    map_limits=standard_map_limits(runs,records,comparison)
    with TemporaryDirectory(prefix='.wake-bunch-',dir=dest) as tmp:
        stage=Path(tmp); render(records,steps,stage,map_limits,args.maps_only)
        if args.clean: clean_outputs(dest)
        for file in stage.iterdir(): file.replace(dest/file.name)
    print(f'Saved bunch-overlay figures and CSVs in {dest}',flush=True)

if __name__=='__main__':
    main()
