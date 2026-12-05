#!/usr/bin/env python3
"""Compare independent short-run and extended-run diagnostics, without altering them."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

METRICS = {
    'spot': ('Laser spot radius (µm)', ['spot_radius_um','laser_spot_radius_um','laser_spot_um','spot_um','laser_waist_um','w_um']),
    'field': ('Peak normalised laser field', ['peak_normalised_laser_field','peak_normalized_laser_field','peak_a0','a0_peak','a0','a_E','a_e_peak']),
    'optical': ('Optical energy remaining (%)', ['optical_energy_remaining_pct','optical_energy_pct','laser_energy_remaining_pct','laser_energy_pct','optical_energy_percent']),
    'charge': ('Selected bunch charge (pC)', ['selected_charge_pc','selected_charge_pC','radial_cut_charge_pc','leading_selected_charge_pc','charge_selected_pc']),
    'energy': ('Selected mean kinetic energy (MeV)', ['selected_mean_energy_mev','selected_mean_K_MeV','radial_cut_mean_energy_mev','leading_selected_mean_energy_mev','mean_kinetic_energy_selected_mev']),
}
CASES = ('flat_pre_k','mid_pre_k','original_restricted')
ITER = ['iteration','iter','it','step','timestep']
RESTART = 10000
LAST_SHORT = 10750

def norm(x):
    return ''.join(c for c in x.casefold() if c.isalnum())

def resolve(headers, explicit, aliases, required=True):
    if explicit is not None:
        if explicit not in headers: raise ValueError(f'Column {explicit!r} not found: {headers}')
        return explicit
    matches = [h for h in headers if norm(h) in {norm(a) for a in aliases}]
    if len(matches) == 1: return matches[0]
    if len(matches)>1: raise ValueError(f'Ambiguous columns {matches}; specify column explicitly.')
    if required: raise ValueError(f'No matching column for {aliases}; available: {headers}')
    return None

def discover(root):
    for p in sorted(root.rglob('*.csv')):
        try:
            with p.open(encoding='utf-8-sig',newline='') as f:
                reader=csv.DictReader(f); hdr=reader.fieldnames or []; first=next(reader,{})
            if not any(norm(h) in {norm(a) for a in ITER} for h in hdr): continue
            print(f'\n{p.relative_to(root)}\n  columns: {", ".join(hdr)}')
            for h in hdr:
                if norm(h) in ('run','case','profile','label','source','segment','selection','species'):
                    print(f'  first {h}: {first.get(h)}')
        except (UnicodeError,OSError,csv.Error) as e: print(f'Skipped {p}: {e}')

def read_series(root, specs, name):
    data={k:{} for k in METRICS}; provenance={}
    for spec in specs:
        if not spec.get('path'): raise ValueError(f'{name}: set path in configuration.')
        p=(root/spec['path']).resolve(); filters=spec.get('filters',{})
        with p.open(encoding='utf-8-sig',newline='') as f:
            reader=csv.DictReader(f); headers=reader.fieldnames or []
            itcol=resolve(headers,spec.get('iteration_column'),ITER)
            for h in filters:
                if h not in headers: raise ValueError(f'{p}: filter column {h} not present')
            mapping=spec.get('columns',{})
            if not mapping: raise ValueError(f'{name}: specify columns explicitly to confirm selected bunch and units')
            cols={k:resolve(headers,v,METRICS[k][1]) for k,v in mapping.items()}
            scales=spec.get('scale',{}); offsets=spec.get('offset',{})
            for k in cols:
                if k in provenance: raise ValueError(f'{name}: metric {k} specified twice')
                provenance[k]=(str(p),json.dumps(filters,sort_keys=True),cols[k],itcol)
            seen=set()
            for row in reader:
                if any(str(row.get(h,'')).strip()!=str(v) for h,v in filters.items()): continue
                raw=float(row[itcol]); it=int(raw)
                if it!=raw: raise ValueError(f'{p}: noninteger iteration {raw}')
                if it in seen: raise ValueError(f'{p}: duplicate iteration {it}; use filters to isolate one case and segment')
                seen.add(it)
                for k,h in cols.items():
                    s=row[h].strip()
                    val=float(s) if s else np.nan
                    data[k][it]=val*float(scales.get(k,1))+float(offsets.get(k,0))
            if not seen: raise ValueError(f'{name}: no rows in {p} after filtering')
    missing=[k for k,v in data.items() if not v]
    if missing: raise ValueError(f'{name}: missing metrics {missing}')
    return data,provenance

def paired(a,b,lo,hi):
    its=np.array(sorted(i for i in a.keys() & b.keys() if lo<=i<=hi),dtype=int)
    x=np.array([a[i] for i in its]); y=np.array([b[i] for i in its]); good=np.isfinite(x)&np.isfinite(y)
    return its[good],x[good],y[good]

def stats(case,k,kind,it,x,y):
    d=y-x; nz=x!=0; rel=100*np.abs(d[nz]/x[nz]);
    return dict(case=case,metric=k,units=METRICS[k][0],comparison=kind,n=len(it),first_iteration=int(it[0]) if len(it) else '',last_iteration=int(it[-1]) if len(it) else '',mean_signed_difference=float(d.mean()) if len(it) else '',rms_difference=float(np.sqrt(np.mean(d*d))) if len(it) else '',max_absolute_difference=float(np.max(np.abs(d))) if len(it) else '',mean_absolute_percentage_difference=float(rel.mean()) if len(rel) else '',max_absolute_percentage_difference=float(rel.max()) if len(rel) else '',n_nonzero_reference=int(nz.sum()),last_short_value=float(x[-1]) if len(it) else '',last_extended_value=float(y[-1]) if len(it) else '')

def write_csv(path,rows):
    if not rows: return
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def series(ax,d,lo,hi,**kwargs):
    its=sorted(i for i in d if lo<=i<=hi); ax.plot(its,[d[i] for i in its],**kwargs)

def run(root,config,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    if config.get('selection_confirmed') is not True:
        raise ValueError('Confirm all beam columns use the Section 3.1.6 selection (forward N, K >= 20 MeV, leading window, 0.1% radial gap) by setting selection_confirmed=true.')
    if config.get('optical_reference_confirmed') is not True:
        raise ValueError('Confirm optical percentages share the same physical reference per case (not reset at restart).')
    pairs={}; summary=[]; matched=[]; jumps=[]; coverage=[]
    for case in CASES:
        s,sp=read_series(root,config['cases'][case]['short'],case+' short')
        e,ep=read_series(root,config['cases'][case]['extended'],case+' extended')
        for k in METRICS:
            if sp[k][:3]==ep[k][:3]: raise ValueError(f'{case}/{k}: identical source, filter and column; independent records required')
            if min(s[k])>RESTART or max(s[k])>LAST_SHORT: raise ValueError(f'{case}/{k}: short data not an independent original short run')
            if case!='flat_pre_k' and min(e[k])<RESTART: raise ValueError(f'{case}/{k}: extension contains pre-restart rows; use raw restart segment, not joined series')
            if case=='flat_pre_k' and min(e[k])>=RESTART: raise ValueError(f'{case}/{k}: extended flat data must include pre-restart history')
            if max(e[k])<=LAST_SHORT: raise ValueError(f'{case}/{k}: extended record stops before extension')
            lo=0 if case=='flat_pre_k' else RESTART
            it,x,y=paired(s[k],e[k],lo,LAST_SHORT)
            summary.append(stats(case,k,'fresh_run_overlap' if case=='flat_pre_k' else 'restart_overlap',it,x,y))
            for i,a,b in zip(it,x,y): matched.append(dict(case=case,metric=k,iteration=int(i),short_value=a,extended_value=b,signed_difference=b-a,absolute_percentage_difference=100*abs((b-a)/a) if a!=0 else ''))
            coverage.append(dict(case=case,metric=k,short_first=min(s[k]),short_last=max(s[k]),extended_first=min(e[k]),extended_last=max(e[k]),matched_finite=len(it),short_source=sp[k][0],short_filter=sp[k][1],short_column=sp[k][2],extended_source=ep[k][0],extended_filter=ep[k][1],extended_column=ep[k][2]))
            if case!='flat_pre_k':
                # Compare the actual splice interval to the original evolution over exactly that interval.
                pre=[i for i,v in s[k].items() if i<RESTART and np.isfinite(v)]
                post=[i for i,v in e[k].items() if i>=RESTART and np.isfinite(v)]
                if pre and post:
                    i0=max(pre); i1=min(post); a=s[k][i0]; b=e[k][i1]; ref=s[k].get(i1,np.nan)
                    jumps.append(dict(case=case,metric=k,pre_iteration=i0,post_iteration=i1,pre_value=a,extended_post_value=b,original_post_value=ref,splice_change=b-a,original_change=ref-a,excess_change=b-ref))
        pairs[case]=(s,e)
    out.mkdir(parents=True,exist_ok=False)
    colors=('#235789','#d97706')
    fig,axs=plt.subplots(5,2,figsize=(12,12),sharex='col',layout='constrained')
    s,e=pairs['flat_pre_k']
    for row,(k,(label,_)) in enumerate(METRICS.items()):
        ax,delta=axs[row]; series(ax,s[k],0,LAST_SHORT,color=colors[0],label='Original'); series(ax,e[k],0,LAST_SHORT,color=colors[1],ls='--',label='Fresh extended'); ax.set_ylabel(label); ax.grid(alpha=.2)
        it,x,y=paired(s[k],e[k],0,LAST_SHORT); delta.plot(it,y-x,color=colors[0]); delta.axhline(0,color='.5',lw=.8); delta.grid(alpha=.2); delta.set_ylabel('Extended − original');
        if not len(it): delta.text(.5,.5,'No finite matched snapshots',ha='center',transform=delta.transAxes)
    axs[0,0].legend(); axs[0,0].set_title('Original and fresh extended run'); axs[0,1].set_title('Matched-snapshot residual');
    for ax in axs[-1]: ax.set_xlabel('Iteration')
    fig.suptitle('Flat pre-K: reproducibility over original propagation distance'); fig.savefig(out/'01_Flat_Pre_K_Reproducibility.png',dpi=200); plt.close(fig)
    fig,axs=plt.subplots(5,2,figsize=(12,12),sharex=True,layout='constrained')
    for col,case in enumerate(CASES[1:]):
        s,e=pairs[case]
        for row,(k,(label,_)) in enumerate(METRICS.items()):
            ax=axs[row,col]; series(ax,s[k],9000,11000,color=colors[0],marker='.',ms=3,label='Original short run'); series(ax,e[k],RESTART,11000,color=colors[1],ls='--',marker='.',ms=3,label='Restart segment'); ax.axvline(RESTART,color='.35',ls=':',label='Checkpoint'); ax.set_ylabel(label); ax.grid(alpha=.2)
        axs[0,col].set_title(case.replace('_',' ').capitalize()); axs[-1,col].set_xlabel('Iteration')
    axs[0,0].legend(fontsize=8); fig.suptitle('Checkpoint continuity: independent overlapping records'); fig.savefig(out/'02_Checkpoint_Continuity.png',dpi=200); plt.close(fig)
    write_csv(out/'03_Consistency_Summary.csv',summary); write_csv(out/'04_Matched_Snapshots.csv',matched); write_csv(out/'05_Checkpoint_Splice.csv',jumps); write_csv(out/'06_Source_Coverage.csv',coverage)
    (out/'07_Configuration.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    for row in summary: print(f"{row['case']:20s} {row['metric']:8s} n={row['n']:4d} max |difference|={row['max_absolute_difference']} max %={row['max_absolute_percentage_difference']}")
    if any(row['n']==0 for row in summary): print('WARNING: one or more comparisons have no finite matched snapshots. See source coverage.')
    print(f'Outputs: {out}')

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--root',type=Path,default=Path.cwd()); p.add_argument('--discover',action='store_true'); p.add_argument('--config',type=Path); p.add_argument('--output',type=Path,default=Path('results/00_Consistency_Check')); args=p.parse_args(); root=args.root.resolve()
    if args.discover: discover(root); return
    if not args.config: p.error('--config is required (copy config.example.json and fill in paths/columns)')
    try: run(root,json.loads(args.config.read_text(encoding='utf-8')),root/args.output)
    except (OSError,ValueError,KeyError,TypeError) as e: p.exit(1,f'Consistency check: {e}\n')
if __name__=='__main__': main()
