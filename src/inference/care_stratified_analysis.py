#!/usr/bin/env python3
"""CARE exploratory subgroup analysis.
Run without arguments to use artifacts/results and generate structure plots plus a site-map template.
Use --site-map with verified Case,Site CSV. Optional --mask-map and --label-map for physical volume analysis.
No training, inference, or changes to existing result files. All subgroup results descriptive.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, TwoSlopeNorm
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[2]
BUDGETS = [1, 6, 21, 42]
STRUCTURES = ['MYO', 'LA', 'LV', 'RA', 'RV', 'AO', 'PA']
METHODS = ['scratch', 'amaes', 'voco', 'nnunet']
SSL = ['amaes', 'voco']
METRICS = ['Dice', 'HD95']
NAMES = dict(scratch='UNet-B scratch', amaes='AMAES', voco='VoCo', nnunet='nnU-Net')
COLORS = dict(scratch='#0072B2', amaes='#0072B2', voco='#0072B2', nnunet='#555555')
MARKERS = dict(scratch='D', amaes='s', voco='o', nnunet='X')
plt.rcParams.update({'font.size': 9, 'axes.titlesize': 10, 'axes.labelsize': 9,
                     'legend.fontsize': 8, 'pdf.fonttype': 42, 'ps.fonttype': 42,
                     'axes.spines.top': False, 'axes.spines.right': False})


def require(ok, message):
    if not ok:
        raise ValueError(message)


def normalise(s):
    return s.astype('string').str.strip().str.replace(r'\.nii(?:\.gz)?$', '', regex=True)


def heart_path(m, n):
    # Identical to significance_tests.py supplied with the study.
    if m == 'scratch':
        return 'unet_b/from_scratch_care' + ('' if n == 42 else f'_label_eff_{n}cases')
    if m == 'nnunet':
        return f"nnunet/care/{'full' if n == 42 else 'n'+str(n)}_bestckpt"
    if n == 42:
        return f'unet_b/{m}/encoder_only_unfrozen_care'
    suffix = f'encoder_only_unfrozen_care_label_eff_{n}cases' if m == 'amaes' else f'voco_unetb_care_label_eff_{n}cases'
    return f'unet_b/{m}/{suffix}'


def load_cases(root):
    rows = []
    ref = None
    for n in BUDGETS:
        for m in METHODS:
            p = root / heart_path(m, n) / 'care_metrics.csv'
            d = pd.read_csv(p, dtype={'Case': str, 'Label': str})[['Case','Label',*METRICS]].copy()
            d['Case'] = normalise(d.Case)
            d['Label'] = d.Label.str.strip()
            require(not d.isna().any().any() and not d.duplicated(['Case','Label']).any(), f'{p}: missing/duplicate rows')
            require(d.Case.nunique() == 12 and len(d) == 84 and set(d.Label) == set(STRUCTURES)
                    and d.groupby('Case').Label.nunique().eq(7).all(), f'{p}: expected 12 cases x 7 structures')
            for metric in METRICS:
                d[metric] = pd.to_numeric(d[metric], errors='raise')
            require(np.isfinite(d[METRICS].to_numpy()).all() and d.Dice.between(0,1).all() and d.HD95.ge(0).all(), f'{p}: invalid metrics')
            ids = set(d.Case)
            require(ref is None or ids == ref, f'{p}: mismatched test cases')
            ref = ids
            d = d.rename(columns={'Label':'structure'}).assign(budget=n, method=m)
            rows.append(d)
    d = pd.concat(rows, ignore_index=True)
    b = d.query("method == 'scratch'") [['Case','structure','budget',*METRICS]]
    d = d.merge(b, on=['Case','structure','budget'], suffixes=('','_scratch'), validate='many_to_one')
    d['Dice_gain'] = d.Dice - d.Dice_scratch
    d['HD95_gain'] = d.HD95_scratch - d.HD95
    return d


def structure_summary(d):
    rows = []
    for (n,s,m), g in d.groupby(['budget','structure','method']):
        for metric in METRICS:
            rows.append(dict(budget=n, structure=s, method=m, metric=metric, n=len(g),
                             mean=g[metric].mean(), sd=g[metric].std(),
                             gain=g[metric+'_gain'].mean() if m in SSL else np.nan))
    return pd.DataFrame(rows)


def validate_summary(s):
    cols = ['budget','structure','method','metric','n','mean','gain']
    require(set(cols) <= set(s), 'Structure summary missing columns: '+str(set(cols)-set(s)))
    keys = ['budget','structure','method','metric']
    expected = {(n,r,m,k) for n in BUDGETS for r in STRUCTURES for m in METHODS for k in METRICS}
    require(not s.duplicated(keys).any() and set(s[keys].itertuples(index=False,name=None)) == expected,
            'Structure summary must have all 224 unique budget/structure/model/metric rows')
    require(s.n.eq(12).all() and np.isfinite(s['mean']).all() and np.isfinite(s.loc[s.method.isin(SSL),'gain']).all(), 'Invalid summary values')
    require(s.loc[s.metric.eq('Dice'),'mean'].between(0,1).all() and s.loc[s.metric.eq('HD95'),'mean'].ge(0).all(), 'Invalid metric range')


def save(fig, out, name, fmt):
    for ext in (['pdf','png'] if fmt == 'both' else [fmt]):
        p = out / f'{name}.{ext}'
        fig.savefig(p, dpi=300, bbox_inches='tight', pad_inches=.08)
        print('Saved', p, flush=True)
    plt.close(fig)


def matrix(d, value):
    return d.pivot(index='structure', columns='budget', values=value).reindex(index=STRUCTURES, columns=BUDGETS).to_numpy()


def heat(ax, a, cmap, norm, title, spec, xlabel=True, ylabel=True):
    im = ax.imshow(a, cmap=cmap, norm=norm, aspect='auto')
    ax.set_title(title, loc='left', fontweight='bold')
    ax.set_xticks(range(4), BUDGETS)
    ax.set_yticks(range(7), STRUCTURES if ylabel else ['']*7)
    if xlabel:
        ax.set_xlabel('Labelled training cases')
    for i in range(7):
        for j in range(4):
            rgba = im.cmap(im.norm(a[i,j]))
            luminance = .2126*rgba[0]+.7152*rgba[1]+.0722*rgba[2]
            ax.text(j,i,format(a[i,j],spec),ha='center',va='center', color='white' if luminance < .49 else 'black', fontsize=8)
    ax.set_xticks(np.arange(-.5,4,1),minor=True)
    ax.set_yticks(np.arange(-.5,7,1),minor=True)
    ax.grid(which='minor',color='white',linewidth=.8)
    ax.tick_params(which='both',length=0)
    return im


def structure_plots(s,out,fmt):
    validate_summary(s)
    d = s.groupby(['budget','structure','metric'],as_index=False)['mean'].agg(mean_across_models='mean', min_model_mean='min',max_model_mean='max')
    d.to_csv(out/'care_stratified_structure_difficulty.csv',index=False)
    s.to_csv(out/'care_stratified_structure_summary.csv',index=False)
    fig, axs = plt.subplots(1,2,figsize=(8.4,3.7), constrained_layout=True)
    for i,k in enumerate(METRICS):
        a = matrix(d.query('metric == @k'),'mean_across_models')
        if k=='Dice':
            norm=matplotlib.colors.Normalize(0,1); cmap='viridis'; spec='.3f'; title='(a) Dice (higher is better)'
        else:
            # Log(1+x) colour scale preserves zeros and makes small full-data errors visible.
            from matplotlib.colors import FuncNorm
            norm=FuncNorm((np.log1p,np.expm1),vmin=0,vmax=max(1,float(a.max())))
            cmap='viridis_r'; spec='.1f'; title='(b) HD95 (mm; lower is better)'
        im=heat(axs[i],a,cmap,norm,title,spec)
        cb=fig.colorbar(im,ax=axs[i],fraction=.05,pad=.025)
        if k=='HD95':
            ticks=[x for x in [0,1,3,10,30,100] if x <= a.max()]
            cb.set_ticks(ticks)
            cb.set_label('mm (log1p colour scale)')
    save(fig,out,'appendix_care_structure_all_budgets_difficulty',fmt)
    fig, axs = plt.subplots(2,2,figsize=(8.4,6.6), constrained_layout=True)
    for j,k in enumerate(METRICS):
        limit=max(float(s.loc[s.metric.eq(k)&s.method.isin(SSL),'gain'].abs().max()),1e-8)
        norm=TwoSlopeNorm(vmin=-limit,vcenter=0,vmax=limit)
        for i,m in enumerate(SSL):
            a=matrix(s.query('metric == @k and method == @m'),'gain')
            im=heat(axs[i,j],a,'RdBu',norm,f'{NAMES[m]}: '+('Dice gain' if k=='Dice' else 'HD95 reduction (mm)'), '+.3f' if k=='Dice' else '+.1f',xlabel=i==1)
        fig.colorbar(im,ax=axs[:,j],fraction=.045,pad=.025,label='Positive favours SSL')
    save(fig,out,'appendix_care_structure_all_budgets_gains',fmt)


def map_sites(d, path, out):
    ids = sorted(d.Case.unique())
    if path is None:
        dest=out/'care_site_map_template.csv'
        if not dest.exists():
            pd.DataFrame({'Case':ids,'Site':''}).to_csv(dest,index=False)
        print('Fill verified site assignments in',dest, 'then rerun with --site-map. No sites inferred.',flush=True)
        return None
    s=pd.read_csv(path,dtype=str)
    require({'Case','Site'} <= set(s),'Site map needs Case,Site columns')
    s['Case']=normalise(s.Case); s['Site']=s.Site.str.strip().str.upper()
    require(not s[['Case','Site']].isna().any().any() and not s.Case.duplicated().any() and set(s.Case)==set(ids),'Site map must contain exactly the 12 test cases with one site per case')
    require(s.Site.nunique()==3 and s.Site.value_counts().eq(4).all() and s.Site.ne('').all(),'Expected three sites, four cases per site')
    # Site names taken from verified metadata, not inferred from file prefixes.
    return s[['Case','Site']]


def site_analysis(d, mapping, out, fmt):
    macro=d.groupby(['Case','budget','method'],as_index=False)[METRICS+['Dice_gain','HD95_gain']].mean().merge(mapping,on='Case',validate='many_to_one')
    macro.to_csv(out/'care_stratified_site_case_scores.csv',index=False)
    rows=[]
    for (site,n,m),g in macro.groupby(['Site','budget','method']):
        for metric in METRICS:
            for typ,col in [('absolute',metric),('gain',metric+'_gain')]:
                if typ=='gain' and m not in SSL: continue
                v=g[col].to_numpy(); loo=(v.sum()-v)/(len(v)-1)
                rows.append(dict(Site=site,budget=n,method=m,metric=metric,kind=typ,n=len(v),mean=v.mean(),sd=v.std(ddof=1),minimum=v.min(),maximum=v.max(),leave_one_out_min=loo.min(),leave_one_out_max=loo.max()))
    s=pd.DataFrame(rows)
    s.to_csv(out/'care_stratified_site_summary.csv',index=False)
    # One compact, manuscript-ready full-data table, no case IDs.
    full=s.query("budget == 42 and kind == 'absolute'")
    full.to_csv(out/'care_stratified_site_full_supervision.csv',index=False)
    sites=sorted(mapping.Site.unique())
    for typ in ['absolute','gain']:
        methods=METHODS if typ=='absolute' else SSL
        fig,axs=plt.subplots(2,3,figsize=(10.1,5.1),sharex=True,sharey='row')
        for i,k in enumerate(METRICS):
            for j,site in enumerate(sites):
                ax=axs[i,j]
                if typ=='gain': ax.axhline(0,color='.45',ls='--',lw=.8)
                for h,m in enumerate(methods):
                    g=macro.query('Site == @site and method == @m'); col=k if typ=='absolute' else k+'_gain'
                    x=np.arange(4)+(h-(len(methods)-1)/2)*.15
                    means=g.groupby('budget')[col].mean().reindex(BUDGETS)
                    color=COLORS[m]; marker=MARKERS[m]
                    for xp,n in zip(x,BUDGETS):
                        v=g.loc[g.budget.eq(n),col].to_numpy()
                        ax.scatter(xp+np.linspace(-.025,.025,len(v)),v,marker=marker,s=13,color=color,alpha=.32,linewidths=.5)
                    ax.plot(x,means,marker=marker,ls={'scratch':'--','amaes':'-.','voco':'-','nnunet':':'}[m],color=color,ms=4.5,lw=1.1,mfc='white' if m=='scratch' else color)
                ax.set_xticks(range(4),BUDGETS)
                if i==0: ax.set_title(f'Site {site} (n=4)',fontweight='bold')
                if i==1: ax.set_xlabel('Labelled training cases')
                if j==0: ax.set_ylabel((k if k=='Dice' else 'HD95 (mm)') if typ=='absolute' else ('Dice gain' if k=='Dice' else 'HD95 reduction (mm)'))
                ax.grid(axis='y',alpha=.18)
        handles=[Line2D([0],[0],color=COLORS[m],marker=MARKERS[m],ls={'scratch':'--','amaes':'-.','voco':'-','nnunet':':'}[m],mfc='white' if m=='scratch' else COLORS[m],label=NAMES[m]) for m in methods]
        fig.legend(handles=handles,loc='lower center',ncol=len(methods),frameon=False)
        fig.tight_layout(rect=(0,.07,1,1))
        save(fig,out,'appendix_care_site_all_budgets_'+typ,fmt)
    # Site gap across means; leave-one-case-out summaries aid outlier checks, not significance tests.
    spread=s.groupby(['budget','method','metric','kind'])['mean'].agg(site_min='min',site_max='max').reset_index()
    spread['site_range']=spread.site_max-spread.site_min
    spread.to_csv(out/'care_stratified_site_spread.csv',index=False)
    tex=[r'\begin{table}[htbp]',r'\centering',r'\caption{Site-stratified cardiac CT segmentation under full supervision (42 labelled training cases). Values are mean $\pm$ sample standard deviation across four held-out cases per site, macro-averaged across seven structures. Results are descriptive.}',r'\label{tab:care_site_full}',r'\small',r'\begin{tabular}{llrr}',r'\toprule',r'Site & Configuration & Dice & HD95 (mm) \\',r'\midrule']
    for site in sites:
        safe_site=''.join(c if c.isalnum() or c in ' -' else '?' for c in site)
        for m in METHODS:
            g=full.query('Site == @site and method == @m').set_index('metric')
            tex.append(f'{safe_site} & {NAMES[m]} & ${g.loc["Dice","mean"]:.3f} \\pm {g.loc["Dice","sd"]:.3f}$ & ${g.loc["HD95","mean"]:.2f} \\pm {g.loc["HD95","sd"]:.2f}$ '+r'\\')
        if site!=sites[-1]: tex.append(r'\midrule')
    tex += [r'\bottomrule',r'\end{tabular}',r'\end{table}']
    (out/'care_site_full_supervision.tex').write_text('\n'.join(tex)+'\n')


def volumes(d,mask_map,label_map,out,fmt):
    # Explicit mappings prevent accidental use of challenge IDs vs remapped labels.
    import nibabel as nib
    mapping=pd.read_csv(mask_map,dtype=str)
    require({'Case','Mask'} <= set(mapping),'Mask map needs Case,Mask columns')
    mapping['Case']=normalise(mapping.Case)
    require(not mapping[['Case','Mask']].isna().any().any() and not mapping.Case.duplicated().any() and set(mapping.Case)==set(d.Case),'Mask map must contain exactly one ground-truth mask per test case')
    labels=json.loads(label_map.read_text())
    require(set(labels)==set(STRUCTURES) and all(isinstance(v,int) and v>0 for v in labels.values()) and len(set(labels.values()))==7,'Label JSON must map each structure to a distinct positive integer')
    rows=[]
    for row in mapping.itertuples(index=False):
        p=Path(row.Mask); p=p if p.is_absolute() else mask_map.parent/p
        im=nib.load(str(p)); arr=np.asanyarray(im.dataobj)
        require(arr.ndim==3 and np.isfinite(arr).all() and np.equal(arr,np.rint(arr)).all(),f'{p}: expected 3D integer label mask')
        unit=im.header.get_xyzt_units()[0]; scale={'mm':1.,'meter':1000.,'micron':.001}.get(unit)
        require(scale is not None,f'{p}: unknown spatial units; verify/fix header before measuring volumes')
        voxel=abs(np.linalg.det(im.affine[:3,:3]))*scale**3
        require(np.isfinite(voxel) and voxel>0,f'{p}: invalid voxel volume')
        for s,k in labels.items():
            count=np.count_nonzero(arr==k)
            require(count>0,f'{p}: structure {s} (label {k}) absent; check label map or mask')
            rows.append(dict(Case=row.Case,structure=s,volume_ml=count*voxel/1000))
    v=pd.DataFrame(rows); v.to_csv(out/'care_stratified_ground_truth_volumes.csv',index=False)
    merged=d.merge(v,on=['Case','structure'],validate='many_to_one')
    merged.to_csv(out/'care_stratified_volume_scores.csv',index=False)
    # Average model scores per case/structure for display, not as independent model replicates.
    q=merged.groupby(['Case','structure','budget'],as_index=False)[METRICS+['volume_ml']].mean()
    palette=plt.get_cmap('tab10')
    fig,axs=plt.subplots(2,2,figsize=(8.5,6.3),sharex=True)
    for i,n in enumerate([1,42]):
        for j,k in enumerate(METRICS):
            ax=axs[i,j]
            for h,s in enumerate(STRUCTURES):
                g=q.query('budget == @n and structure == @s')
                ax.scatter(g.volume_ml,g[k],s=20,alpha=.65,color=palette(h),label=s)
            ax.set_xscale('log'); ax.set_title(f'{n} labelled case'+('s' if n>1 else '')+' — '+k)
            ax.set_ylabel(k if k=='Dice' else 'HD95 (mm)'); ax.grid(alpha=.16)
            if i==1: ax.set_xlabel('Ground-truth volume (mL, log scale)')
    handles,labels=axs[0,0].get_legend_handles_labels(); fig.legend(handles,labels,loc='lower center',ncol=7,frameon=False)
    fig.tight_layout(rect=(0,.065,1,1)); save(fig,out,'appendix_care_structure_volume_exploratory',fmt)
    # Structure-level medians; no pooled correlation or p-values that ignore repeated patients/anatomy.
    q.groupby(['budget','structure'],as_index=False).agg(median_volume_ml=('volume_ml','median'),mean_Dice=('Dice','mean'),mean_HD95=('HD95','mean')).to_csv(out/'care_stratified_volume_summary.csv',index=False)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=ROOT/'artifacts/results')
    p.add_argument('--output',type=Path,default=ROOT/'artifacts/figures/plots')
    p.add_argument('--format',choices=['pdf','png','both'],default='both')
    p.add_argument('--structure-summary',type=Path,help='Use existing care_structure_summary.csv for heatmaps only; no raw metrics required')
    p.add_argument('--site-map',type=Path,help='Verified CSV Case,Site for 12 held-out cases')
    p.add_argument('--mask-map',type=Path,help='CSV Case,Mask with ground-truth NIfTI paths')
    p.add_argument('--label-map',type=Path,help='JSON mapping MYO,LA,LV,RA,RV,AO,PA to actual mask label integers')
    a=p.parse_args(); a.output.mkdir(parents=True,exist_ok=True)
    if bool(a.mask_map)!=bool(a.label_map): p.error('--mask-map and --label-map must be supplied together')
    if a.structure_summary:
        if a.site_map or a.mask_map: p.error('Site and volume analysis need raw case metrics; omit --structure-summary')
        structure_plots(pd.read_csv(a.structure_summary),a.output,a.format); return
    d=load_cases(a.root); structure_plots(structure_summary(d),a.output,a.format)
    mapping=map_sites(d,a.site_map,a.output)
    if mapping is not None: site_analysis(d,mapping,a.output,a.format)
    if a.mask_map: volumes(d,a.mask_map,a.label_map,a.output,a.format)
    print('Finished. No subgroup significance tests or demographic claims are made.',flush=True)

if __name__=='__main__': main()
