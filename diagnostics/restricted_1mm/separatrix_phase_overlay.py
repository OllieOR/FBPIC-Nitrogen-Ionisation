#!/usr/bin/env python3
"""Overlay the existing frozen-wake separatrix model on weighted nitrogen phase space."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from core import fields, particles, plots, separatrix
from compare import measure
from figures import log_norm, histogram
from runs import read_runs, selected_series
from phase_space_overlay import verify, PROJECT, REL
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch



def geometry(model, xi, uz):
    """Membership in the closed *reference* island, not a particle trapping test."""
    if not model.get('closed'):
        return None
    x, lo, hi = model['phase'], model['low'], model['high']
    valid = (xi >= x[0]) & (xi <= x[-1])
    result = np.zeros(xi.shape, dtype=bool)
    result[valid] = ((uz[valid] >= np.interp(xi[valid], x, lo)) &
                     (uz[valid] <= np.interp(xi[valid], x, hi)))
    return result


def summary(panel, data):
    f, row, model = panel['frame'], panel['row'], panel['model']
    xi, uz, q = data['z']-f.laser_um, data['uz'], data['q']
    radius = np.hypot(data['x'], data['y'])
    eligible = particles.bunch_selection(data, f) & (data['K'] >= 20.)
    cut = row['radial_cut_um']
    retained = eligible & (radius <= cut) if np.isfinite(cut) else eligible
    if not np.isclose(q[retained].sum(),row['charge_pC'],rtol=1e-7,atol=1e-8):
        raise ValueError('Summary selection does not match validated beam charge')
    inside = geometry(model, xi, uz)
    result = dict(case=row['case'], iteration=f.iteration,
                  distance_from_entrance_um=row['distance_from_entrance_um'],
                  pre_K_density_m3=f.density, beta_ref=f.beta, status=panel['status'],
                  closed=bool(model.get('closed')), rear_saddle_um=model.get('rear',np.nan),
                  front_saddle_um=model.get('front',np.nan),
                  left_turn_um=model.get('left',np.nan),right_turn_um=model.get('right',np.nan),
                  island_width_um=np.nan,island_area_um_uz=np.nan,
                  radial_cut_um=cut)
    if inside is not None:
        result['island_width_um'] = model['right']-model['left']
        integrate = getattr(np,'trapezoid',None) or np.trapz
        result['island_area_um_uz'] = float(integrate(model['high']-model['low'],model['phase']))
    for name, mask in [('eligible',eligible),('selected',retained),('radially_rejected',eligible & ~retained),('selected_near_axis',retained & (radius <= 2.))]:
        total = float(q[mask].sum())
        result[name+'_charge_pC'] = total
        result[name+'_inside_reference_island_pC'] = float(q[mask & inside].sum()) if inside is not None else np.nan
        result[name+'_inside_reference_island_fraction'] = (result[name+'_inside_reference_island_pC']/total if total > 0 else np.nan)
    return result


def collect_panel(run, frame, data, reference):
    """Same selection and bin spacing, across the original separatrix domain."""
    row, _, retained, radius = measure(run, data, frame)
    verify(row, reference)
    xi, uz, q = data['z']-frame.laser_um, data['uz'], data['q']
    full = particles.forward_inside(data, frame)
    if np.any(retained & ~full):
        raise ValueError('Selected particles missing from background')
    # Extend to the complete field domain rather than cropping the original contours.
    left = min(float(frame.xi[0]), float(xi[full].min(initial=frame.xi[0])))
    right = max(float(frame.xi[-1]), float(xi[full].max(initial=frame.xi[-1])))
    xe = .2*np.arange(np.floor(left/.2), np.ceil(right/.2)+1)
    ue = 1.+3*np.arange(2+int(uz[full].max(initial=1.)/3))
    maps = {}
    for key, radial in [('all_radii', np.ones(len(q),dtype=bool)), ('r_le_2um', radius<=2.)]:
        background, keep = full & radial, retained & radial
        _,_,base = histogram(xi[background],uz[background],q[background],xe,ue)
        _,_,selected = histogram(xi[keep],uz[keep],q[keep],xe,ue)
        expected = row['charge_pC' if key=='all_radii' else 'compact_charge_pC']
        if not np.isclose(selected.sum(),expected,rtol=1e-7,atol=1e-8):
            raise ValueError('Selected histogram charge mismatch')
        if not np.isclose(base.sum(),q[background].sum(),rtol=1e-7,atol=1e-8):
            raise ValueError('Background histogram charge mismatch')
        maps[key] = (xe,ue,base,selected)
    return dict(frame=frame,row=row,maps=maps)


def render(path, panels, iteration, mode, linear=False):
    # Use the original separatrix drawing routine, not a new contour renderer.
    fig, axes = plt.subplots(1,3,figsize=(17.4,6.5),layout='constrained')
    fig.get_layout_engine().set(rect=(0,.08,1,.92))
    fig.suptitle(f'Frozen-wake separatrix and longitudinal phase space · {iteration:,}'
                 + (' · r ≤ 2 µm' if mode=='r_le_2um' else ''),fontsize=15)
    xlim = fields.shared_xi_limits(p['frame'] for p in panels)
    hist = [p['maps'][mode] for p in panels]
    norm = log_norm(max(h[3].max(initial=0) for h in hist))
    for ax,p,(xe,ue,base,selected) in zip(axes,panels,hist,strict=True):
        f,row,m = p['frame'],p['row'],p['model']
        separatrix.draw_panel(ax,f,m,p['status'],[],row['case'],xlim=xlim)
        # Remove the original per-panel key and floating note; retain actual
        # solver geometry, original solid blue/green curves and purple fill.
        if ax.get_legend() is not None: ax.get_legend().remove()
        for note in list(ax.texts): note.remove()
        ax.pcolormesh(xe,ue,np.ma.masked_less_equal(base,0),cmap='magma_r',norm=norm,
                      alpha=.23,shading='flat',zorder=1.1)
        image = ax.pcolormesh(xe,ue,np.ma.masked_less_equal(selected,0),cmap='magma_r',norm=norm,
                              shading='flat',zorder=1.2)
        # Restore original contour-based limits, extended to include all particle bins.
        lo,hi = ax.get_ylim()
        # pcolormesh can autoscale only if explicit limits are not set.
        ax.set_xlim(xlim); ax.set_ylim(min(lo,-1.),max(hi,ue[-1]*1.15))
        cut=row['radial_cut_um']
        subtitle=f'β_ref = {f.beta:.7f} · '+(f'r ≤ {cut:.2f} µm' if np.isfinite(cut) else 'no radial gap cut')
        if p['status']!='closed': subtitle+=' · closed region unresolved'
        ax.set_title(f.title(row['case'])+'\n'+subtitle,fontsize=10)
    bounds=[ax.get_ylim() for ax in axes]
    ylim=(min(v[0] for v in bounds),max(v[1] for v in bounds))
    for j,ax in enumerate(axes):
        if linear:
            ax.set_yscale('linear'); ax.set_ylim(0,max(h[1][-1] for h in hist)*1.05)
        else: ax.set_ylim(ylim)
        if j: ax.set_ylabel('')
    handles=[Line2D([],[],color=separatrix.BLUE,lw=1.9,label='Rear separatrix'),
             Line2D([],[],color=separatrix.GREEN,lw=1.9,label='Forward separatrix'),
             Patch(facecolor=separatrix.PURPLE,alpha=.18,label='Frozen-model trapped region')]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.025),ncol=3,frameon=False)
    fig.text(.5,.012,'On-axis frozen reference model (r = 0, u⊥ = 0) · Selected charge in full colour, background faint',ha='center',fontsize=9)
    fig.colorbar(image,ax=list(axes),label='Charge per bin (pC)',shrink=.95,pad=.015)
    fig.savefig(path,dpi=210)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project',type=Path,default=PROJECT)
    parser.add_argument('--comparison',type=Path,default=REL)
    parser.add_argument('--iterations',nargs='+',type=int,help='Default: all detailed iterations in source.json')
    parser.add_argument('--near-axis',action='store_true',help='Additionally generate r ≤ 2 µm variants')
    parser.add_argument('--linear-only',action='store_true',help='Optional linear particle-focused view instead of the original symlog view')
    args=parser.parse_args(); project=args.project.expanduser().resolve(); comp=(project/args.comparison).resolve()
    meta=json.loads((comp/'source.json').read_text())
    if meta['minimum_kinetic_energy_MeV']!=20 or meta['gap_charge_percent']!=.1: parser.error('Unexpected original selection settings')
    steps=sorted(set(args.iterations if args.iterations else meta['detailed_iterations']))
    ref=pd.read_csv(comp/'03_electrons/radial_cut_beam_metrics.csv').set_index(['case','iteration'],verify_integrity=True)
    runs=read_runs(project); records={i:[] for i in steps}; rows=[]
    for run in runs:
        for i in steps:
            if i not in run.fields or (run.label,i) not in ref.index: parser.error(f'Missing matched snapshot: {run.label}, {i}')
        with selected_series({i:run.fields[i] for i in steps}) as series:
            for i in steps:
                f=fields.read_frame(series,i,run.config,save_maps=False)
                data=particles.nitrogen_snapshot(run.fields[i],i)
                p=collect_panel(run,f,data,ref.loc[(run.label,i)])
                p['model'],p['status']=separatrix.contours(f)
                rows.append(summary(p,data)); records[i].append(p)
                del data
                print(f'{run.label} · {i:,}: {p["status"]}',flush=True)
    dest=comp/'05_separatrix'/'phase_space_overlay'; dest.mkdir(parents=True,exist_ok=True)
    modes=['all_radii','r_le_2um'] if args.near_axis else ['all_radii']
    with TemporaryDirectory(prefix='.sep-phase-',dir=dest) as temp:
        stage=Path(temp)
        for i in steps:
            for mode in modes:
                suffix_view = '_linear' if args.linear_only else '_symlog'
                render(stage/f'separatrix_phase_{i:05d}_{mode}{suffix_view}.png',records[i],i,mode,linear=args.linear_only)
            print(f'Rendered {i:,}',flush=True)
        # Distinct table names for subset runs, so the complete table isn't replaced by a partial scan.
        suffix='' if steps==sorted(set(meta['detailed_iterations'])) else '_'+str(steps[0])+'_'+str(steps[-1])+'_'+str(len(steps))+'steps'
        pd.DataFrame(rows).sort_values(['iteration','case']).to_csv(stage/f'separatrix_phase_summary{suffix}.csv',index=False)
        for file in stage.iterdir(): file.replace(dest/file.name)
    print(f'Saved overlays and reference-island metrics in {dest}',flush=True)

if __name__=='__main__': main()
