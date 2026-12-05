#!/usr/bin/env python3
"""Charge membership in the frozen reference island and rear separatrix."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from core import fields, particles, plots, separatrix
from compare import measure
from runs import read_runs, selected_series, CADENCE, FINAL

PROJECT = Path(__file__).resolve().parents[2]
REL = Path('results/comparisons/restricted_1mm_comparison')
GROUPS = ('eligible', 'selected', 'radially_rejected', 'selected_near_axis')
TOL = 2e-9


def membership(model, xi, uz):
    """Exact Hamiltonian sublevel tests, on the first-bucket side of rear saddle.

    Rear-only: H <= hr, xi >= rear, within sampled field domain. No front
    saddle/turning-point restriction. Closed island: H <= min(hr,hf) within
    the verified left/right turns. Neither test establishes dynamic trapping.
    """
    if 'hr' not in model or 'rear' not in model:
        return None, None
    x = model['x']
    valid = np.isfinite(xi) & np.isfinite(uz) & (xi >= x[0]) & (xi <= x[-1])
    h = np.full(xi.shape, np.inf, dtype=float)
    h[valid] = separatrix.kinetic(uz[valid], model['q2'](xi[valid]), model['beta']) - model['psi'](xi[valid])
    rear = valid & (xi >= model['rear']) & (h <= model['hr'] + TOL)
    island = None
    if model.get('closed'):
        island = valid & (xi >= model['left']) & (xi <= model['right']) & (h <= model['level'] + TOL)
        if np.any(island & ~rear):
            raise ValueError('Closed island must be a subset of rear-only region')
    return island, rear


def verify(row, ref):
    for k in ('selection','radial_status','source_segment','first_wake_status'):
        if row[k] != ref[k]:
            raise ValueError(f'{row["case"]} {row["iteration"]}: {k} differs from saved comparison')
    for k in ('charge_pC','before_charge_pC','compact_charge_pC','mean_K_MeV','xi_rear_um','xi_front_um','radial_cut_um','laser_z_um','distance_from_entrance_um'):
        if not np.isclose(row[k],ref[k],rtol=1e-7,atol=1e-8,equal_nan=True):
            raise ValueError(f'{row["case"]} {row["iteration"]}: {k} differs from saved comparison')


def account(q, mask, region):
    total = float(q[mask].sum())
    inside = float(q[mask & region].sum()) if region is not None else np.nan
    return total, inside, inside / total if total > 0 and region is not None else np.nan


def blank(row, status):
    out = dict(case=row['case'], iteration=int(row['iteration']), distance_from_entrance_um=row['distance_from_entrance_um'], status=status, closed=False, rear_resolved=False, rear_saddle_um=np.nan, front_saddle_um=np.nan, hr=np.nan, hf=np.nan)
    for name in GROUPS:
        out[name+'_charge_pC'] = np.nan
        for region in ('reference_island','rear_separatrix'):
            out[f'{name}_inside_{region}_pC'] = np.nan
            out[f'{name}_inside_{region}_fraction'] = np.nan
    return out


def scan(run, steps, ref):
    records=[]
    # Unresolved/no-charge saved selections are retained as NaNs, not zero.
    usable = [i for i in steps if ref.loc[(run.label,i),'selection']=='xi_window_K20' and ref.loc[(run.label,i),'charge_pC']>0]
    with _series_context(run, usable) as series:
        for count,i in enumerate(steps,1):
            saved=ref.loc[(run.label,i)]
            if i not in usable:
                records.append(blank(dict(case=run.label,iteration=i,distance_from_entrance_um=saved['distance_from_entrance_um']), 'no resolved charged selection'))
                continue
            f=fields.read_frame(series,i,run.config,save_maps=False)
            data=particles.nitrogen_snapshot(run.fields[i],i)
            row,eligible,selected,radius=measure(run,data,f)
            verify(row,saved)
            model,status=separatrix.contours(f)
            out=blank(row,status)
            out.update(closed=bool(model.get('closed')),rear_resolved='hr' in model,rear_saddle_um=model.get('rear',np.nan),front_saddle_um=model.get('front',np.nan),hr=model.get('hr',np.nan),hf=model.get('hf',np.nan))
            q=data['q']; xi=data['z']-f.laser_um
            island,rear=membership(model,xi,data['uz'])
            for name,mask in zip(GROUPS,(eligible,selected,eligible & ~selected,selected & (radius<=2.)),strict=True):
                for region,inside in (('reference_island',island),('rear_separatrix',rear)):
                    total,charge,fraction=account(q,mask,inside)
                    out[name+'_charge_pC']=total
                    out[f'{name}_inside_{region}_pC']=charge
                    out[f'{name}_inside_{region}_fraction']=fraction
            records.append(out)
            if count%25==0 or count==len(steps):
                print(f'{run.label}: {count}/{len(steps)} · {i:,} · {status}',flush=True)
    return records


from contextlib import nullcontext

def _series_context(run, usable):
    return selected_series({i:run.fields[i] for i in usable}) if usable else nullcontext(None)


def render(table, runs, folder, suffix):
    tables={run.label:table[table.case==run.label].sort_values('iteration') for run in runs}
    for region,title in (('reference_island','Charge within the closed reference trapping region'),('rear_separatrix','Charge within the rear separatrix')):
        panels=[('Before radial cut (%)',f'eligible_inside_{region}_fraction',100),('After radial cut (%)',f'selected_inside_{region}_fraction',100)]
        plots.series_figure(folder/f'{region}_charge_fraction{suffix}.png',title,tables,panels,runs[0].config,ylim=(-2,102))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project',type=Path,default=PROJECT)
    p.add_argument('--comparison',type=Path,default=REL)
    p.add_argument('--iterations',type=int,nargs='+',help='Explicit saved iterations; default every 50 steps')
    p.add_argument('--detailed-only',action='store_true',help='Use only original 11 detailed snapshots')
    args=p.parse_args(); project=args.project.expanduser().resolve(); comp=(project/args.comparison).resolve()
    meta=json.loads((comp/'source.json').read_text())
    if meta['minimum_kinetic_energy_MeV']!=20 or meta['gap_charge_percent']!=.1: p.error('Unexpected selection settings')
    if args.iterations and args.detailed_only: p.error('Choose either --iterations or --detailed-only')
    full=list(range(0,FINAL+1,CADENCE))
    steps=sorted(set(args.iterations or (meta['detailed_iterations'] if args.detailed_only else full)))
    if any(i not in full for i in steps): p.error('Iterations must be saved multiples of 50 through 19,950')
    ref=pd.read_csv(comp/'03_electrons/radial_cut_beam_metrics.csv').set_index(['case','iteration'],verify_integrity=True)
    runs=read_runs(project)
    for run in runs:
        for i in steps:
            if i not in run.fields or (run.label,i) not in ref.index: p.error(f'Missing matched snapshot: {run.label}, {i}')
    rows=[]
    for run in runs: rows.extend(scan(run,steps,ref))
    table=pd.DataFrame(rows).sort_values(['iteration','case'])
    dest=comp/'05_separatrix'/'phase_space_overlay'; dest.mkdir(parents=True,exist_ok=True)
    suffix='' if steps==full else f'_{steps[0]}_{steps[-1]}_{len(steps)}steps'
    with TemporaryDirectory(prefix='.sep-charge-',dir=dest) as tmp:
        folder=Path(tmp)
        table.to_csv(folder/f'separatrix_charge_evolution{suffix}.csv',index=False)
        render(table,runs,folder,suffix)
        for file in folder.iterdir(): file.replace(dest/file.name)
    print(f'Saved charge evolution plots and CSV to {dest}',flush=True)

if __name__=='__main__': main()
