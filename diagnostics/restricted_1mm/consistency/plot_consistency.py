#!/usr/bin/env python3
"""Compare independent saved diagnostics, not reused original segments."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

CASES=['Flat pre-K','Mid pre-K','Original restricted']
COLORS=['#28688c','#af6650','#197c73']
METRICS=[('spot_radius_um','Spot radius (µm)',1),('a_E_input_frequency','Peak field $a_E$',1),('energy_fraction_of_first_saved','Optical energy (%)',100),('charge_pC','Selected charge (pC)',1),('mean_K_MeV','Mean energy (MeV)',1)]

def read(short,long):
    a=pd.read_csv(short/'02_laser/data/laser_evolution.csv'); b=pd.read_csv(long/'02_laser/laser_evolution.csv')
    c=pd.read_csv(short/'03_electrons/data/radial_cut_beam_metrics.csv'); d=pd.read_csv(long/'03_electrons/radial_cut_beam_metrics.csv')
    c=c[c.selection.isin(['xi_window_K20','unresolved_xi'])].copy()
    d=d[d.selection.isin(['xi_window_K20','unresolved_xi'])].copy()
    for q in [c,d]:
        if not (q.minimum_K_MeV.eq(20).all() and q.max_gap_charge_percent.eq(.1).all()): raise ValueError('Unexpected beam selection settings')
        q.loc[q.selection.ne('xi_window_K20'),['charge_pC','mean_K_MeV']]=np.nan
    keys=['case','iteration']; fields=[m[0] for m in METRICS[:3]]; beam=[m[0] for m in METRICS[3:]]
    a=a[keys+fields+['distance_from_entrance_um']].merge(c[keys+beam+['selection']],on=keys,validate='one_to_one')
    b=b[keys+fields+['distance_from_entrance_um']].merge(d[keys+beam+['selection','source_segment']],on=keys,validate='one_to_one')
    z=a.merge(b,on=keys,suffixes=('_original','_extended'),validate='one_to_one').sort_values(keys)
    z=z[z.case.isin(CASES)&z.iteration.le(10750)].copy()
    for case in CASES:
        q=z[z.case.eq(case)]; expected=np.arange(0,10751,50)
        if not np.array_equal(q.iteration.to_numpy(),expected): raise ValueError(f'Incomplete overlap: {case}')
        expected_segment=np.where(q.iteration.lt(10000),'original','extension') if case!=CASES[0] else ['fresh']*len(q)
        if not np.array_equal(q.source_segment.to_numpy(),expected_segment): raise ValueError(f'Unexpected source segment: {case}')
    return z,b

def main():
    base = Path(__file__).resolve().parents[3] / 'results/comparisons'
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--short', type=Path, default=base/'restricted_profiles_four_way_forward')
    p.add_argument('--long', type=Path, default=base/'restricted_1mm_comparison')
    p.add_argument('--output', type=Path, default=None,
                   help='Default: 00_consistency_check inside the extended comparison')
    args = p.parse_args()
    out = args.output if args.output is not None else args.long/'00_consistency_check'
    z,long=read(args.short,args.long)
    out.mkdir(parents=True,exist_ok=True)
    z['independent_comparison']=z.source_segment.isin(['fresh','extension'])
    summaries=[]
    for key,label,scale in METRICS:
        z[key+'_difference']=(z[key+'_extended']-z[key+'_original'])*scale
        for case in CASES:
            v=z[z.case.eq(case)&z.independent_comparison].copy(); v=v[np.isfinite(v[key+'_difference'])]
            delta=v[key+'_difference']; ref=v[key+'_original']*scale
            relative=(delta.abs()/ref.abs().where(ref.ne(0)))*100
            summaries.append(dict(case=case,metric=key,display_unit=label,n_pairs=len(v),first_iteration=v.iteration.min(),last_iteration=v.iteration.max(),max_abs_difference=delta.abs().max(),rms_difference=np.sqrt(np.mean(delta**2)),max_abs_relative_percent=relative.max(),difference_at_10000=v.loc[v.iteration.eq(10000),key+'_difference'].iloc[0] if v.iteration.eq(10000).any() else np.nan))
    z.to_csv(out/'04_Matched_Snapshots.csv',index=False);pd.DataFrame(summaries).to_csv(out/'03_Consistency_Summary.csv',index=False)
    z.groupby(['case','source_segment','independent_comparison']).iteration.agg(['count','min','max']).to_csv(out/'06_Source_Coverage.csv')
    # Show comparison and residuals; use original distance for both values at each matched iteration.
    fig,axs=plt.subplots(5,2,figsize=(11,12),sharex='col',layout='constrained',gridspec_kw={'width_ratios':[1.2,1]})
    v=z[z.case.eq(CASES[0])]; x=v.distance_from_entrance_um_original
    for i,(key,label,scale) in enumerate(METRICS):
        a,b=axs[i];a.plot(x,v[key+'_original']*scale,color=COLORS[0],lw=2.3,label='Original short run');a.plot(x,v[key+'_extended']*scale,color='#af6650',ls='--',lw=1.5,label='Fresh 1 mm run');b.plot(x,v[key+'_difference'],color=COLORS[0],lw=1.3);b.axhline(0,color='.5',lw=.7)
        a.set_ylabel(label);b.set_ylabel('Difference (pp)' if scale==100 else 'Difference');b.ticklabel_format(axis='y',style='sci',scilimits=(-2,2),useOffset=False)
        for ax in (a,b):ax.axvspan(100,110,color='#d29a32',alpha=.18,lw=0);ax.grid(axis='y',alpha=.16)
    axs[0,0].legend(frameon=False);axs[0,0].set_title('Matched evolution');axs[0,1].set_title('Fresh minus original');
    for ax in axs[-1]:ax.set_xlabel('Distance from plasma entrance (µm)')
    fig.suptitle('Flat pre-K: reproducibility over the original propagation distance',fontsize=14);fig.savefig(out/'01_Flat_Pre_K_Reproducibility.png',dpi=190);plt.close(fig)
    # Plot independent overlapping original/restart samples and the continuation past the splice.
    fig,axs=plt.subplots(5,2,figsize=(11,12),sharex=True,layout='constrained')
    for j,case in enumerate(CASES[1:]):
        v=z[z.case.eq(case)&z.iteration.ge(9500)]; ext=long[long.case.eq(case)&long.iteration.between(10000,11250)]
        for i,(key,label,scale) in enumerate(METRICS):
            ax=axs[i,j];ax.plot(v.iteration,v[key+'_original']*scale,color=COLORS[j+1],lw=2.1,label='Original short run');ax.plot(ext.iteration,ext[key]*scale,color='#333333',ls='--',lw=1.6,label='Checkpoint continuation');ax.axvline(10000,color='.45',ls=':',lw=1.2);ax.axvspan(10000,10750,color='#d29a32',alpha=.12,lw=0);ax.grid(axis='y',alpha=.16);ax.set_ylabel(label)
        axs[0,j].set_title(case);axs[-1,j].set_xlabel('Iteration');axs[0,j].legend(frameon=False,fontsize=8)
    fig.suptitle('Checkpoint continuity and independent overlap (shaded)',fontsize=14);fig.savefig(out/'02_Checkpoint_Continuity.png',dpi=190);plt.close(fig)
    # Residuals restricted to independently computed post-restart overlap.
    fig,axs=plt.subplots(5,1,figsize=(8.8,12),sharex=True,layout='constrained')
    for ax,(key,label,scale) in zip(axs,METRICS):
        for j,case in enumerate(CASES[1:]):
            v=z[z.case.eq(case)&z.independent_comparison];ax.plot(v.iteration,v[key+'_difference'],color=COLORS[j+1],ls=['--','-.'][j],lw=1.6,marker=['o','s'][j],ms=3,label=case)
        ax.axhline(0,color='.5',lw=.7);ax.set_ylabel(label.replace('(%)','(pp)'));ax.ticklabel_format(axis='y',style='sci',scilimits=(-2,2),useOffset=False);ax.grid(axis='y',alpha=.16)
    axs[0].legend(frameon=False);axs[-1].set_xlabel('Iteration');fig.suptitle('Checkpoint overlap: continuation minus original',fontsize=14);fig.savefig(out/'02b_Checkpoint_Overlap_Residuals.png',dpi=190);plt.close(fig)
    # Raw adjoining independent and original records for inspecting the splice.
    z[z.case.ne(CASES[0])&z.iteration.between(9750,10750)].to_csv(out/'05_Checkpoint_Splice.csv',index=False)
    print(pd.DataFrame(summaries).to_string(index=False))
    print(f'\nConsistency figures and CSVs saved to: {out.resolve()}')
if __name__=='__main__':main()
