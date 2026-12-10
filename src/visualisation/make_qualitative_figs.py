#!/usr/bin/env python3
"""Qualitative visualisation of representative MRI and CT cases.
Default: 83 MRI patients / 6 CT cases, three UNet-B models plus nnU-Net
Combined MRI case: nearest median cross-model Dice with a slice containing sufficiently large GT classes. CT case: median gains within the central half of cross-model Dice.
Run from repo root. Uses stored predictions only; no inference/training.
See --help. NIfTI orientation/label reconciliation uses exported GT only.
"""
import argparse
import csv
import itertools
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

GT_COLOR = '#F2D94E'
PRED_COLOR = '#E41A1C'
REGIONS = {'WT': lambda a: a > 0, 'TC': lambda a: np.isin(a, (1, 3)), 'ET': lambda a: a == 3}
STRUCTURES = {k: (lambda a, v=v: a == v) for v, k in enumerate(('MYO','LA','LV','RA','RV','AO','PA'),1)}
TITLES = {'us':'UNet-B\nScratch','uv':'UNet-B\nVoCo','ua':'UNet-B\nAMAES',
          'vs':'ViT-Tiny\nScratch','vv':'ViT-Tiny\nVoCo','vj':'ViT-Tiny\nNeuro-JEPA',
          'ms':'MMUNet\nScratch','mf':'MMUNet\nFOMO2JOMO','nn':'nnU-Net'}
MAIN = ('us','uv','vs','vv')
GROUPS = {'unet':('us','ua','uv','nn'),'vit':('vs','vv','vj'),'mmunet':('ms','mf')}


def args_parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path.cwd())
    p.add_argument('--output',type=Path,default=Path('artifacts/figures/qualitative_paper'))
    p.add_argument('--mode',choices=('combined','rq123','main','appendix','brain-appendix','unet-appendix','vit-appendix','mmunet-appendix','unet-660','unet-8','vit-660','vit-8','mmunet-660','mmunet-8','all','care','care-42','care-1'),default='combined')
    p.add_argument('--format',choices=('pdf','png','both'),default='both')
    p.add_argument('--brain-case',help='Optional explicitly selected case; reported as manual selection')
    p.add_argument('--mmunet-case',help='Optional manual case for MMUNet appendix only; GT visibility enforced')
    p.add_argument('--rq123-case',help='Optional manual MRI case for the new RQ1–RQ3 figure only')
    p.add_argument('--care-case',help='Optional explicitly selected CARE case')
    p.add_argument('--brain-min-class-pixels',type=int,default=30,help='Minimum GT pixels per MRI class on the same axial slice for automatic combined case selection (default 30)')
    p.add_argument('--brain-min-class-fraction',type=float,default=0.15,help='Minimum fraction of GT tumour area per class on the same axial slice (default 0.15)')
    p.add_argument('--care-data',type=Path,default=Path('/vol/biomedic2/bglocker_studproj/am525/data/care-preprocessed/CARE'))
    p.add_argument('--brain-nnunet-low',type=Path,default=Path('data/nnunet/nnunet_predictions_150ep_bestckpt_8'),help='Directory of 8-patient nnU-Net best-checkpoint NIfTI predictions')
    p.add_argument('--care-nnunet-low',type=Path,default=Path('artifacts/predictions/nnunet/care/n1_bestckpt_npy'),help='Directory of 1-case nnU-Net best-checkpoint predictions on the CARE NPY grid')
    p.add_argument('--paths-json',type=Path,help='Optional path overrides: keys brain660.us, brain8.ua, care42.nn, etc.; values directory paths')
    p.add_argument('--allow-incomplete',action='store_true',help='Explicitly permit fewer than 209 brain or 12 CARE test cases')
    p.add_argument('--alignment-min',type=float,default=0.995,help='Minimum per-class GT Dice for validating NIfTI label/axis reconciliation')
    p.add_argument('--brain-budget',type=int,choices=(8,83,330,660),default=83,help='Brain budget for combined main figure (default 83)')
    p.add_argument('--care-budget',type=int,choices=(1,6,21,42),default=6,help='Cardiac budget for combined main figure (default 6)')
    p.add_argument('--brain-nnunet-main',type=Path,help='Verified nnU-Net NIfTI prediction directory at --brain-budget')
    p.add_argument('--care-nnunet-main',type=Path,help='Verified nnU-Net NPY predictions on CARE grid at --care-budget')
    p.add_argument('--no-nnunet-main',action='store_true',help='Explicitly omit nnU-Net from both combined rows')
    p.add_argument('--results-root',type=Path,default=Path('artifacts/results'),help='Root of official evaluation CSVs used for figure annotations')
    p.add_argument('--metrics-json',type=Path,help='Optional CSV path overrides keyed e.g. brain83.us or care6.nn, relative to repo root')
    p.add_argument('--dice-tolerance',type=float,default=0.002,help='Max permitted region Dice discrepancy between displayed prediction and official CSV')
    p.add_argument('--no-scores',action='store_true',help='Hide metric annotations (official full-volume evaluation scores)')
    return p


def resolve(root,p):
    p=Path(p)
    return p if p.is_absolute() else root/p


def paths(root, domain, budget, opts):
    base='artifacts/predictions/'
    if domain=='brain':
        if budget==660:
            d={'us':base+'unet_b/from_scratch_brats_men','uv':base+'unet_b/voco_unetb','ua':base+'unet_b/amaes/encoder_only',
               'vs':base+'vit_tiny/from_scratch_brats_men','vv':base+'vit_tiny/voco_vit','vj':base+'vit_tiny/jepa_vit',
               'ms':base+'mmunetvae/from_scratch_brats_men','mf':base+'mmunetvae/fomo2jomo/encoder_only_unfrozen_v1',
               'nn':'data/nnunet/nnunet_predictions_150ep_bestckpt_full'}
        else:
            suf=f'label_eff_{budget}patients'
            d={'us':base+f'unet_b/scratch_{suf}','uv':base+f'unet_b/voco_unetb_{suf}',
               'ua':base+f'unet_b/amaes/encoder_only_unfrozen_{suf}','vs':base+f'vit_tiny/scratch_{suf}',
               'vv':base+f'vit_tiny/voco_vit_{suf}','vj':base+f'vit_tiny/jepa_vit_{suf}',
               'ms':base+f'mmunetvae/scratch_{suf}','mf':base+f'mmunetvae/fomo2jomo/label_eff_v1_{budget}patients'}
            if budget==83:
                d['nn']='data/nnunet/nnunet_predictions_150ep_bestckpt_83'
            if budget==8 and opts.brain_nnunet_low: d['nn']=opts.brain_nnunet_low
    elif budget==42:
        d={'us':base+'unet_b/from_scratch_care','ua':base+'unet_b/amaes/encoder_only_unfrozen_care',
           'uv':base+'unet_b/voco/encoder_only_unfrozen_care','nn':base+'nnunet/care/full_bestckpt_npy'}
    else:
        d={'us':base+f'unet_b/from_scratch_care_label_eff_{budget}cases',
           'ua':base+f'unet_b/amaes/encoder_only_unfrozen_care_label_eff_{budget}cases',
           'uv':base+f'unet_b/voco/voco_unetb_care_label_eff_{budget}cases'}
        if budget==6:
            d['nn']=base+'nnunet/care/n6_bestckpt_npy'
        if budget==1 and opts.care_nnunet_low: d['nn']=opts.care_nnunet_low
    prefix=f'{domain}{budget}.'
    for key,val in opts.overrides.items():
        if key.startswith(prefix):
            d[key[len(prefix):]]=val
    return {key:resolve(root,val) for key,val in d.items()}


def labels(a, allowed, desc):
    a=np.asarray(a)
    if not np.issubdtype(a.dtype,np.integer) and (not np.isfinite(a).all() or not np.all(a==np.rint(a))):
        raise ValueError(f'{desc}: expected finite integer labels, not probabilities')
    # Both label sets are contiguous; min/max avoids a large sort.
    if a.size==0 or a.min()<min(allowed) or a.max()>max(allowed):
        raise ValueError(f'{desc}: unexpected labels outside {allowed}')
    return a.astype(np.uint8)


def dice(a,b):
    n=np.count_nonzero(a)+np.count_nonzero(b)
    return 2*np.count_nonzero(a & b)/n if n else 1.0


def macro(pred,gt,regions):
    return float(np.mean([dice(fn(pred),fn(gt)) for fn in regions.values()]))


def transform(a,params):
    swap,fx,fy,fz=params
    if swap: a=np.swapaxes(a,0,1)
    for axis,flip in enumerate((fx,fy,fz)):
        if flip: a=np.flip(a,axis)
    return a


def remap(a,mapping):
    lut=np.array([0,*mapping],dtype=np.uint8)
    return lut[a]


def alignment(source,target):
    # Same set of candidate axis operations as the original MSc script.
    candidates=[]
    for params in itertools.product((False,True),repeat=4):
        a=transform(source,params)
        if a.shape==target.shape:
            candidates.append((dice(a>0,target>0),params))
    if not candidates: raise ValueError('No supported axis transformation matches GT grid')
    candidates.sort(reverse=True)
    best=None
    # Test label mappings only for the best foreground alignment(s).
    for score,params in candidates:
        if score<candidates[0][0]-1e-9: break
        a=transform(source,params)
        for mapping in itertools.permutations((1,2,3)):
            b=remap(a,mapping)
            vals=[dice(b==i,target==i) for i in (1,2,3)]
            val=(min(vals),float(np.mean(vals)))
            if best is None or val>best[0]: best=(val,params,mapping)
    return best[1],best[2]


def load_nii(path, is_label=True):
    import nibabel as nib
    obj=nib.load(str(path))
    a=np.asarray(obj.dataobj)
    if a.ndim!=3: raise ValueError(f'{path}: expected 3D NIfTI, got {a.shape}')
    return (labels(a,{0,1,2,3},path) if is_label else a.astype(np.float32)),obj.affine


def filenames(path,ext):
    if not path.is_dir(): raise FileNotFoundError(f'Missing directory: {path}')
    return {p.name[:-len(ext)] for p in path.glob('*'+ext) if p.is_file()}


def common(sets,expected,allow):
    shared=sorted(set.intersection(*sets))
    print(f'Shared test cases: {len(shared)} (expected {expected})',flush=True)
    if not shared or (len(shared)!=expected and not allow):
        raise RuntimeError('Unexpected case intersection; check prediction paths and test split. --allow-incomplete is explicit opt-in.')
    return shared


class Brain:
    def __init__(self,root,model_paths,opts):
        raw=root/'data/nnunet/nnUNet_raw/Dataset001_BraTSMEN'
        self.images=raw/'imagesTs'; self.gt=raw/'labelsTs'; self.paths=model_paths; self.opts=opts
        self.alignment={}; self.log={}
        sets=[filenames(self.gt,'.nii.gz'),{p.name[:-len('_0001.nii.gz')] for p in self.images.glob('*_0001.nii.gz')}]
        for k,p in model_paths.items():
            sets.append(filenames(p,'.nii.gz'))
            if k!='nn': sets.append(filenames(Path(str(p)+'_gt'),'.nii.gz'))
        self.cases=common(sets,209,opts.allow_incomplete)
        cal=None
        for c in self.cases:
            a,_=self.ground(c)
            if {1,2,3}.issubset(np.unique(a)):
                cal=c; break
        if cal is None: raise ValueError('No calibration case with all three tumour labels')
        gt,_=self.ground(cal)
        for k,p in model_paths.items():
            if k=='nn': continue
            source,_=load_nii(Path(str(p)+'_gt')/f'{cal}.nii.gz')
            self.alignment[k]=alignment(source,gt)
            self.check_gt(k,cal,gt)
            self.log[k]={'path':str(p),'calibration_case':cal,'axis_transform':self.alignment[k][0],'label_mapping':self.alignment[k][1]}
            print(k,self.log[k],flush=True)
    def ground(self,c): return load_nii(self.gt/f'{c}.nii.gz')
    def image(self,c,gt,affine):
        a,b=load_nii(self.images/f'{c}_0001.nii.gz',False)
        if a.shape!=gt.shape or not np.allclose(b,affine,atol=1e-3): raise ValueError(f'{c}: image/GT grid mismatch')
        return a
    def corrected(self,a,k):
        params,mapping=self.alignment[k]
        return remap(transform(a,params),mapping)
    def check_gt(self,k,c,gt):
        src,src_aff=load_nii(Path(str(self.paths[k])+'_gt')/f'{c}.nii.gz')
        out=self.corrected(src,k)
        if out.shape!=gt.shape: raise ValueError(f'{k} {c}: GT shape mismatch')
        val=min(dice(out==i,gt==i) for i in (1,2,3))
        if val<self.opts.alignment_min:
            raise ValueError(f'{k} {c}: corrected exported GT minimum class Dice {val:.4f}; investigate label/orientation mismatch')
        return src.shape,src_aff
    def pred(self,k,c,gt,affine):
        a,b=load_nii(self.paths[k]/f'{c}.nii.gz')
        if k=='nn':
            if not np.allclose(b,affine,atol=1e-3): raise ValueError(f'{k} {c}: NIfTI grid mismatch')
        else:
            source_shape,source_aff=self.check_gt(k,c,gt)
            if a.shape!=source_shape or not np.allclose(b,source_aff,atol=1e-3):
                raise ValueError(f'{k} {c}: prediction and exported GT grids differ')
            a=self.corrected(a,k)
        if a.shape!=gt.shape: raise ValueError(f'{k} {c}: prediction shape mismatch')
        return a


class Care:
    def __init__(self,root,model_paths,opts):
        self.paths=model_paths; self.data=opts.care_data
        self.index={}
        if not self.data.is_dir(): raise FileNotFoundError(self.data)
        for p in self.data.rglob('Case*.npy'):
            self.index.setdefault(p.stem,[]).append(p)
        self.cases=common([set(self.index),*[filenames(p,'.npy') for p in model_paths.values()]],12,opts.allow_incomplete)
        for c in self.cases:
            if len(self.index[c])!=1: raise ValueError(f'{c}: multiple input arrays: {self.index[c]}')
    def load(self,c):
        a=np.load(self.index[c][0],mmap_mode='r')
        if a.ndim!=4 or a.shape[0]<2: raise ValueError(f'{c}: expected (2,D,H,W), got {a.shape}')
        return a
    def ground(self,c): return labels(self.load(c)[1],set(range(8)),c),None
    def image(self,c,gt,affine): return np.asarray(self.load(c)[0],dtype=np.float32)
    def pred(self,k,c,gt,affine):
        a=np.load(self.paths[k]/f'{c}.npy',mmap_mode='r')
        if a.ndim==4 and a.shape[0]==1: a=a[0]
        if a.shape!=gt.shape: raise ValueError(f'{k} {c}: prediction grid shape mismatch')
        return labels(a,set(range(8)),f'{k} {c}')


def select(loader,keys,regions,manual,out,domain):
    if manual:
        if manual not in loader.cases: raise ValueError(f'Manual case {manual} is not in shared test cases')
        return manual,'manual selection'
    scores=[]
    for i,c in enumerate(loader.cases):
        gt,aff=loader.ground(c)
        row={k:macro(loader.pred(k,c,gt,aff),gt,regions) for k in keys}
        scores.append({'case':c,**row,'mean':float(np.mean(list(row.values())))})
        if (i+1)%25==0: print(f'{domain}: scored {i+1}/{len(loader.cases)}',flush=True)
    median=float(np.median([r['mean'] for r in scores]))
    selected=min(scores,key=lambda r:(abs(r['mean']-median),r['case']))
    with (out/f'{domain}_case_selection.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(scores[0])); w.writeheader(); w.writerows(scores)
    print(f'{domain}: median={median:.4f}; selected {selected}',flush=True)
    return selected['case'],f'closest to median mean full-volume Dice across {", ".join(keys)}'


def view(a,z,domain): return np.rot90(a[:,:,z] if domain=='brain' else a[z])


def bounds(mask,pad=12,minsize=75):
    h,w=mask.shape
    pos=np.argwhere(mask)
    if len(pos):
        lo=pos.min(0); hi=pos.max(0)+1; center=(lo+hi)//2
        size=max(minsize,int(max(hi-lo))+2*pad)
    else:
        center=(h//2,w//2); size=minsize
    size=min(h,w,size)
    y=max(0,min(int(center[0])-size//2,h-size)); x=max(0,min(int(center[1])-size//2,w-size))
    # If a square cannot include the entire union on a rectangular grid, keep full slice.
    if len(pos) and (lo[0]<y or lo[1]<x or hi[0]>y+size or hi[1]>x+size): return (slice(None),slice(None))
    return (slice(y,y+size),slice(x,x+size))


def slices_for(gt,domain,regions,brain_min_class_pixels=30,brain_min_class_fraction=.15):
    if domain=='brain':
        z=multiclass_slice(gt,'brain',brain_min_class_pixels,brain_min_class_fraction)
        return {r:z for r in regions}
    return {r:int(np.argmax(fn(gt).sum(axis=(1,2)))) if fn(gt).any() else gt.shape[0]//2 for r,fn in regions.items()}


def brain_annotation(d,h,ld,lh):
    """Two lines: full-volume voxel/lesion Dice and HD95 (mm)."""
    return f'V-Dice {d:.3f} | L-Dice {ld:.3f}\nV-HD95 {h:.1f} | L-HD95 {lh:.1f}'


def render(loader,case,keys,regions,domain,budget,stem,out,opts,records,selection,shared_brain_roi=None):
    gt,aff=loader.ground(case); img=loader.image(case,gt,aff)
    preds={k:loader.pred(k,case,gt,aff) for k in keys}
    metric_paths={k:metric_path(opts.root.resolve(),domain,budget,k,opts) for k in keys}
    metrics={k:read_metrics(p,domain,loader.cases,opts.allow_incomplete,include_lesion=True) for k,p in metric_paths.items()}
    for k in keys:
        validate_dice(preds[k],gt,regions,metrics[k],case,opts.dice_tolerance,f'{domain}{budget}/{k}/{case}')
    cuts=slices_for(gt,domain,regions,opts.brain_min_class_pixels,opts.brain_min_class_fraction)
    brain_roi=None
    if domain=='brain':
        z=next(iter(cuts.values()))
        g_all=view(gt,z,'brain')
        union=g_all>0
        for pred in preds.values(): union |= view(pred,z,'brain')>0
        # Common crop for all nested regions and models within this figure.
        brain_roi=shared_brain_roi if shared_brain_roi is not None else bounds(union,pad=12,minsize=90)
    vals=img[np.isfinite(img)&(img!=0)]
    lo,hi=np.percentile(vals,[1,99]) if vals.size else (0,1)
    if hi<=lo: hi=lo+1
    ncol=len(keys)+1; nrow=len(regions)
    # Output width chosen to fit a full text column with readable captions.
    panel=1.08; width=6.7; height=0.98+nrow*(panel+((.30 if domain=='brain' else .17) if not opts.no_scores else 0))
    # All seven CARE structures on one page; retain readable labels/legend.
    if domain=='care' and nrow==7:
        height=8.25
    fig,ax=plt.subplots(nrow,ncol,figsize=(width,height),squeeze=False)
    for j,k in enumerate(('input',*keys)):
        ax[0,j].set_title(('Input MRI' if domain=='brain' else 'Input CT') if k=='input' else TITLES[k],fontsize=8.5,fontweight='medium',pad=4)
    for i,(r,fn) in enumerate(regions.items()):
        z=cuts[r]; g=view(fn(gt),z,domain); pm={k:view(fn(a),z,domain) for k,a in preds.items()}
        union=g.copy()
        for m in pm.values(): union|=m
        roi=brain_roi if domain=='brain' else bounds(union,pad=12,minsize=75)
        im=view(img,z,domain)[roi]
        for j,k in enumerate(('input',*keys)):
            a=ax[i,j]; a.imshow(im,cmap='gray',vmin=lo,vmax=hi,interpolation='nearest'); a.set_xticks([]); a.set_yticks([])
            for spine in a.spines.values(): spine.set_visible(False)
            if k=='input': a.set_ylabel(r,fontsize=9,fontweight='bold',labelpad=4); continue
            gg=g[roi]; pp=pm[k][roi]
            a.imshow(np.ma.masked_where(~gg,gg.astype(float)),cmap=ListedColormap([GT_COLOR]),alpha=.5,vmin=0,vmax=1,interpolation='nearest')
            if pp.any():
                # pad to display contours touching the image edge as well
                p=np.pad(pp.astype(float),1); a.contour(np.arange(-1,pp.shape[1]+1),np.arange(-1,pp.shape[0]+1),p,levels=[.5],colors=[PRED_COLOR],linewidths=1.0)
                a.set_xlim(-.5,pp.shape[1]-.5); a.set_ylim(pp.shape[0]-.5,-.5)
            score=dice(fn(preds[k]),fn(gt))
            official=metrics[k][case][r]
            d,h=official[:2]
            ld,lh=official[2:] if domain=='brain' else ('','')
            if not opts.no_scores:
                annotation=(brain_annotation(d,h,ld,lh) if domain=='brain' else f'Dice {d:.3f} | HD95 {h:.1f}')
                a.set_xlabel(annotation,fontsize=(5.5 if ncol>=5 else 6.5) if domain=='brain' else (6.5 if ncol>=5 else 7.0),labelpad=2,linespacing=1.1)
            records.append({'figure':stem,'domain':domain,'budget':budget,'case':case,'region':r,'model':k,'slice_index':z,'dice_3d':d,'voxel_hd95_mm':h,'lesion_dice_3d':ld,'lesion_hd95_mm':lh,'mask_dice_3d':score,'prediction_path':str(loader.paths[k]),'metrics_csv':str(metric_paths[k]),'selection':selection})
    overlay_legend=fig.legend(handles=[Patch(facecolor=GT_COLOR,alpha=.5,label='Ground truth'),Line2D([0],[0],color=PRED_COLOR,lw=1.5,label='Prediction')],loc='lower center',bbox_to_anchor=(.5,.01),ncol=2,frameon=False,fontsize=8)
    # Reserve space for the last metric row and legend; keep a right margin
    # even for the five-column CARE figures with three-digit HD95 values.
    fig.subplots_adjust(left=.062,right=.96,top=1-.45/height,bottom=.60/height,wspace=.035,hspace=(.36 if domain=='brain' else .19) if not opts.no_scores else .07)
    # Explicit bbox_extra_artists REPLACES the default extra-artist list.
    # Preserve that list (including the figure legend), and add all axis
    # labels explicitly, in BOTH domains. Otherwise tight export can crop
    # the legend or the ends of wide metric labels.
    fig.canvas.draw()
    extra=list(dict.fromkeys([*fig.get_default_bbox_extra_artists(), overlay_legend,
                              *(a.xaxis.label for a in ax.flat if a.xaxis.label.get_text()),
                              *(a.yaxis.label for a in ax.flat if a.yaxis.label.get_text()),
                              *(a.title for a in ax.flat if a.title.get_text())]))
    for ext in (('pdf','png') if opts.format=='both' else (opts.format,)):
        path=out/f'{stem}.{ext}'
        fig.savefig(path,dpi=300,bbox_inches='tight',pad_inches=.06,bbox_extra_artists=extra)
        print('Saved',path,flush=True)
    plt.close(fig)


# Main paper: shared UNet-B configurations at proportionally similar budgets.
COMBINED_KEYS = ('us', 'ua', 'uv')
# Exclusive mask classes; MRI Dice/HD95 use overlapping ET/TC/WT regions.
CLASS_NAMES = {'brain': ('Non-enhancing tumour', 'FLAIR hyperintensity', 'Enhancing tumour'),
               'care': ('MYO','LA','LV','RA','RV','AO','PA')}
CLASS_COLORS = ('#E69F00','#56B4E9','#CC79A7','#009E73','#0072B2','#D55E00','#F0E442')


def metric_path(root, domain, budget, key, opts):
    """Use the same result paths/CSV schema as significance_tests.py."""
    override=opts.metric_overrides.get(f'{domain}{budget}.{key}')
    if override: return resolve(root,override)
    n=budget
    if domain=='brain':
        folders={'us':'unet_b/from_scratch_brats_men'+('' if n==660 else f'_label_eff_{n}patients'),
                 'ua':'unet_b/amaes/'+('encoder_only' if n==660 else f'encoder_only_unfrozen_label_eff_{n}patients'),
                 'uv':'unet_b/voco/'+('encoder_only' if n==660 else f'encoder_only_label_eff_{n}patients'),
                 'vs':'vit_tiny/from_scratch_brats_men'+('' if n==660 else f'_label_eff_{n}patients'),
                 'vv':'vit_tiny/voco/'+('encoder_only' if n==660 else f'encoder_only_label_eff_{n}patients'),
                 'vj':'vit_tiny/jepa/'+('encoder_only' if n==660 else f'encoder_only_label_eff_{n}patients'),
                 'ms':'mmunetvae/'+('from_scratch_brats_men' if n==660 else f'scratch_label_eff_{n}patients'),
                 'mf':'mmunetvae/fomo2jomo/'+('encoder_only_unfrozen_v1' if n==660 else f'label_eff_v1_{n}patients'),
                 'nn':f"nnunet/brats/brats_bestckpt_{'full' if n==660 else n}"}
        filename='brats_men_metrics.csv'
    else:
        folders={'us':'unet_b/from_scratch_care'+('' if n==42 else f'_label_eff_{n}cases'),
                 'ua':'unet_b/amaes/encoder_only_unfrozen_care'+('' if n==42 else f'_label_eff_{n}cases'),
                 'uv':'unet_b/voco/'+('encoder_only_unfrozen_care' if n==42 else f'voco_unetb_care_label_eff_{n}cases'),
                 'nn':f"nnunet/care/{'full' if n==42 else 'n'+str(n)}_bestckpt"}
        filename='care_metrics.csv'
    return resolve(root,opts.results_root)/folders[key]/filename


def read_metrics(path,domain,cases,allow,include_lesion=False):
    """Read official metrics, optionally including BraTS lesion-wise scores."""
    label_col='Labels' if domain=='brain' else 'Label'
    dice_col,hd_col=('Legacy_Dice','Legacy_HD95') if domain=='brain' else ('Dice','HD95')
    expected=set(REGIONS if domain=='brain' else STRUCTURES)
    columns=[dice_col,hd_col]
    if domain=='brain' and include_lesion:
        columns += ['LesionWise_Score_Dice','LesionWise_Score_HD95']
    data={}
    with path.open(newline='') as f:
        reader=csv.DictReader(f)
        required={'Case',label_col,*columns}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f'{path}: missing columns {required-set(reader.fieldnames or [])}')
        for row in reader:
            c=row['Case'].strip()
            for ext in ('.nii.gz','.nii','.npy'):
                if c.endswith(ext): c=c[:-len(ext)]; break
            r=row[label_col].strip()
            values=tuple(float(row[col]) for col in columns)
            if not all(math.isfinite(v) and (0<=v<=1 if i%2==0 else v>=0) for i,v in enumerate(values)):
                raise ValueError(f'{path}: invalid metric {c}/{r}')
            if r in data.setdefault(c,{}): raise ValueError(f'{path}: duplicate {c}/{r}')
            data[c][r]=values
    if any(set(v)!=expected for v in data.values()): raise ValueError(f'{path}: unexpected/missing regions')
    if not set(cases).issubset(data) or (not allow and set(cases)!=set(data)):
        raise ValueError(f'{path}: evaluation/prediction case mismatch; missing {sorted(set(cases)-set(data))}, extra {sorted(set(data)-set(cases))}')
    return data


def score_from_csv(data,case):
    return tuple(float(v) for v in np.mean(list(data[case].values()),axis=0))


def eligible_brain_slices(areas,min_pixels,min_fraction):
    total=areas.sum(axis=0)
    fractions=areas/np.maximum(total,1)
    return np.flatnonzero(np.all(areas>=min_pixels,axis=0) &
                          np.all(fractions>=min_fraction-1e-12,axis=0))


def select_gain_case(loader, metrics, manual, out, domain, budget, brain_min_class_pixels=30, brain_min_class_fraction=.15):
    """Select typical absolute performance AND typical paired pretraining gains.

    Restrict to the central half of cross-model macro Dice across the three
    matched UNet-B configurations, excluding cases with zero Dice for all
    three. Then minimise distance to the full-cohort median paired gains.
    For MRI, instead choose the nearest median absolute Dice among eligible
    cases with all three GT classes sufficiently represented on one slice.
    nnU-Net and direction of model gains play no part in MRI selection.
    """
    rows=[]
    for c in loader.cases:
        scores={k:score_from_csv(metrics[k],c)[0] for k in COMBINED_KEYS}
        rows.append({'case':c,**scores,'gain_amaes':scores['ua']-scores['us'],
                     'gain_voco':scores['uv']-scores['us'],'mean_dice':float(np.mean(list(scores.values())))})
    med=np.median([[r['gain_amaes'],r['gain_voco']] for r in rows],axis=0)
    q1,med_score,q3=map(float,np.percentile([r['mean_dice'] for r in rows],[25,50,75]))
    for r in rows:
        r['distance_to_median_gains']=float(np.linalg.norm(np.array([r['gain_amaes'],r['gain_voco']])-med))
        r['distance_to_median_dice']=abs(r['mean_dice']-med_score)
        r['mean_dice_q1']=q1; r['mean_dice_median']=med_score; r['mean_dice_q3']=q3
        r['all_zero_dice']=all(r[k]==0 for k in COMBINED_KEYS)
        r['eligible_typical_case']=bool(q1<=r['mean_dice']<=q3 and not r['all_zero_dice'])
        if domain=='brain':
            r['max_min_gt_class_pixels']=''
            r['eligible_gt_visibility']=''
            r['eligible_gt_balance']=''
            r['balanced_slice_count']=''
    eligible=[r for r in rows if r['eligible_typical_case']]
    if manual:
        if manual not in loader.cases: raise ValueError(f'Manual case {manual} not shared')
        choice=next(r for r in rows if r['case']==manual); rule='manual selection'
    elif not eligible:
        raise ValueError(f'{domain}{budget}: no nonzero-Dice case in central half of cross-model Dice (Q1={q1:.4f}, Q3={q3:.4f}). Inspect metrics; do not silently relax the selection rule.')
    elif domain=='brain':
        choice=None
        for r in sorted(eligible,key=lambda r:(r['distance_to_median_dice'],r['case'])):
            gt,_=loader.ground(r['case'])
            areas=np.stack([(gt==i).sum(axis=(0,1)) for i in (1,2,3)])
            max_min=int(areas.min(axis=0).max())
            r['max_min_gt_class_pixels']=max_min
            r['eligible_gt_visibility']=max_min>=brain_min_class_pixels
            balanced=eligible_brain_slices(areas,brain_min_class_pixels,brain_min_class_fraction)
            r['balanced_slice_count']=int(balanced.size)
            r['eligible_gt_balance']=bool(balanced.size)
            if r['eligible_gt_balance']:
                choice=r
                break
        if choice is None:
            raise ValueError(f'{domain}{budget}: no central-half case has a slice with at least {brain_min_class_pixels} pixels and {brain_min_class_fraction:.1%} of GT tumour area for every class. Inspect the anatomy or explicitly relax --brain-min-class-fraction or --brain-min-class-pixels.')
        rule=(f'nearest cohort median scan-level mean macro voxel-wise Dice across the three UNet-B configurations, '
              f'within the interquartile range and excluding all-zero-Dice cases; requires an axial GT slice with '
              f'at least {brain_min_class_pixels} pixels and {brain_min_class_fraction:.1%} of tumour area for each of the three classes; ties by case ID. '
              'GT visibility and balance checked in order of increasing distance to median Dice, stopping at first eligible case')
    else:
        choice=min(eligible,key=lambda r:(r['distance_to_median_gains'],r['distance_to_median_dice'],r['case']))
        rule=('nearest full-cohort joint marginal medians of AMAES-minus-scratch and VoCo-minus-scratch '
              'scan-level macro voxel-wise Dice gains among cases in the interquartile range of mean Dice '
              'across the three UNet-B configurations, excluding all-zero-Dice cases; ties broken by '
              'distance to median cross-model Dice then case ID')
    for r in rows: r['selected']=r['case']==choice['case']
    with (out/f'combined_{domain}{budget}_case_selection.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f'{domain}{budget}: mean Dice Q1/median/Q3 = {q1:.4f}/{med_score:.4f}/{q3:.4f}; '
          f'{len(eligible)}/{len(rows)} eligible; median gains {med.tolist()}; selected {choice}',flush=True)
    return choice['case'],rule,med.tolist()


def multiclass_slice(gt,domain,brain_min_class_pixels=30,brain_min_class_fraction=.15):
    """GT-only selection: maximise class coverage, then balance visible class areas."""
    n=len(CLASS_NAMES[domain]); axes=(0,1) if domain=='brain' else (1,2)
    areas=np.stack([(gt==i).sum(axis=axes) for i in range(1,n+1)])
    present=areas>0
    coverage=present.sum(axis=0)
    if coverage.max()==0:
        raise ValueError(f'{domain}: no foreground classes in ground truth')
    # Relative to each class's maximum axial cross-sectional area in this case.
    normalised=areas/np.maximum(areas.max(axis=1,keepdims=True),1)
    candidates=np.flatnonzero(coverage==coverage.max())
    if domain=='brain':
        visible=eligible_brain_slices(areas,brain_min_class_pixels,brain_min_class_fraction)
        if not visible.size:
            raise ValueError(f'MRI case has no axial slice with at least {brain_min_class_pixels} GT pixels and {brain_min_class_fraction:.1%} of tumour area per class')
        # Balance absolute class proportions within the displayed foreground,
        # rather than areas relative to each class's own maximum in the volume.
        total=areas.sum(axis=0)
        fractions=areas/np.maximum(total,1)
        smallest=fractions.min(axis=0)
        largest=fractions.max(axis=0)
        return int(max(visible,key=lambda z:(smallest[z],-largest[z],total[z],-int(z))))
    # Absent classes do not contribute to the minimum (coverage is prioritised).
    min_visible=np.where(present,normalised,np.inf).min(axis=0)
    area_score=normalised.sum(axis=0)
    # Break ties by total normalised area, then total foreground pixels, then index.
    return int(max(candidates,key=lambda z:(min_visible[z],area_score[z],areas[:,z].sum(),-int(z))))


def validate_dice(pred,gt,regions,metrics,case,tolerance,desc):
    """Detect wrong exports, remapping or postprocessing before publication."""
    actual={r:dice(fn(pred),fn(gt)) for r,fn in regions.items()}
    bad={r:(v,metrics[case][r][0]) for r,v in actual.items() if abs(v-metrics[case][r][0])>tolerance}
    if bad:
        raise ValueError(f'{desc}: Dice mismatch (mask, official CSV): {bad}. Check the prediction export, label mapping and evaluation postprocessing; no figure saved.')
    return float(np.mean(list(actual.values())))


def add_overlay_legend(fig, class_legend):
    """Anchor the overlay key exactly 2 pt below the class-colour key."""
    fig.canvas.draw()
    bbox = class_legend.get_window_extent(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted())
    x = (bbox.x0 + bbox.x1) / 2
    y = bbox.y0 - 2 / (72 * fig.get_figheight())
    return fig.legend(
        handles=[Patch(facecolor='#555555',alpha=.42,edgecolor='none',label='Ground truth (shading)'),
                 Line2D([0],[0],color='#555555',lw=1.0,linestyle='-',label='Prediction (solid contour)')],
        loc='upper center',bbox_to_anchor=(x,y),bbox_transform=fig.transFigure,
        ncol=2,fontsize=8,frameon=False,handlelength=2.3,
        handletextpad=.55,columnspacing=1.8,borderaxespad=0)


def render_combined(loaders,selections,metrics,metric_paths,out,opts,keys):
    ncol=len(keys)
    # Two image rows, with a compact class key directly below each row.
    fig=plt.figure(figsize=(6.7,4.1 if not opts.no_scores else 3.85))
    gs=fig.add_gridspec(5,ncol,height_ratios=(1,.17,1,.17,.15),hspace=.43 if not opts.no_scores else .31,wspace=.045,
                       left=.125,right=.99,top=.90,bottom=.035)
    axs=[[fig.add_subplot(gs[2*r,j]) for j in range(ncol)] for r in range(2)]
    for j,k in enumerate(keys):
        axs[0][j].set_title(TITLES[k],fontsize=9,fontweight='medium',pad=4)
    records=[]; details={}
    specs=(('brain',opts.brain_budget,REGIONS,660,'Brain MRI','patients'),
           ('care',opts.care_budget,STRUCTURES,42,'Cardiac CT','cases'))
    for r,(domain,budget,regions,total,title,unit) in enumerate(specs):
        loader=loaders[domain]; case,rule,med=selections[domain]
        gt,aff=loader.ground(case); img=loader.image(case,gt,aff)
        preds={k:loader.pred(k,case,gt,aff) for k in keys}
        z=multiclass_slice(gt,domain,opts.brain_min_class_pixels,opts.brain_min_class_fraction); g=view(gt,z,domain); pp={k:view(a,z,domain) for k,a in preds.items()}
        gt_pixel_counts={name:int(np.count_nonzero(g==lab)) for lab,name in enumerate(CLASS_NAMES[domain],1)}
        print(f'{domain}{budget}: selected axial slice {z}; GT class pixels: {gt_pixel_counts}',flush=True)
        if domain=='brain':
            print('MRI GT class percentages:',{name:round(100*count/sum(gt_pixel_counts.values()),2) for name,count in gt_pixel_counts.items()},flush=True)
        union=g>0
        for p in pp.values(): union |= p>0
        roi=bounds(union,pad=12,minsize=90 if domain=='brain' else 110)
        im=view(img,z,domain)[roi]; gg=g[roi]
        vals=img[np.isfinite(img)&(img!=0)]
        lo,hi=np.percentile(vals,[1,99]) if vals.size else (0,1)
        if hi<=lo: hi=lo+1
        names=CLASS_NAMES[domain]; cmap=ListedColormap(CLASS_COLORS[:len(names)])
        for j,k in enumerate(keys):
            a=axs[r][j]; a.imshow(im,cmap='gray',vmin=lo,vmax=hi,interpolation='nearest')
            a.set_xticks([]); a.set_yticks([])
            for spine in a.spines.values(): spine.set_visible(False)
            a.imshow(np.ma.masked_equal(gg,0),cmap=cmap,alpha=.42,vmin=.5,vmax=len(names)+.5,interpolation='nearest')
            pred=pp[k][roi]
            for lab,color in enumerate(CLASS_COLORS[:len(names)],1):
                mask=pred==lab
                if mask.any():
                    # Padding ensures boundaries touching crop edge are visible.
                    a.contour(np.arange(-1,mask.shape[1]+1),np.arange(-1,mask.shape[0]+1),np.pad(mask.astype(float),1),levels=[.5],colors=[color],linewidths=1.0,linestyles="solid")
            a.set_xlim(-.5,gg.shape[1]-.5); a.set_ylim(gg.shape[0]-.5,-.5)
            computed=validate_dice(preds[k],gt,regions,metrics[domain][k],case,opts.dice_tolerance,f'{domain}{budget}/{k}/{case}')
            values=score_from_csv(metrics[domain][k],case)
            d,h=values[:2]
            ld,lh=values[2:] if domain=='brain' else (None,None)
            annotation=(brain_annotation(d,h,ld,lh) if domain=='brain'
                        else f'Dice {d:.3f} | HD95 {h:.1f}')
            if not opts.no_scores: a.set_xlabel(annotation,fontsize=7.0 if ncol==3 else 6.5,labelpad=2,linespacing=1.1)
            records.append({'domain':domain,'budget':budget,'case':case,'slice_index':z,'model':k,
                            'macro_dice_3d':d,'macro_hd95_mm':h,'macro_lesion_dice_3d':ld,'macro_lesion_hd95_mm':lh,'mask_macro_dice_3d':computed,
                            'prediction_path':str(loader.paths[k]),'metrics_csv':str(metric_paths[domain][k]),'selection':rule})
        first=axs[r][0]
        y=(first.get_position().y0+first.get_position().y1)/2
        fig.text(.012,y,f'{title}\n{budget} {unit if budget!=1 else unit.rstrip("s")}',ha='left',va='center',fontsize=8.1,fontweight='medium')
        legend_ax=fig.add_subplot(gs[2*r+1,:]); legend_ax.axis('off')
        handles=[Patch(facecolor=CLASS_COLORS[i],edgecolor='none',label=name) for i,name in enumerate(names)]
        class_legend=legend_ax.legend(handles=handles,loc='center',ncol=len(names),fontsize=7.4,frameon=False,handlelength=.9,handletextpad=.35,columnspacing=.8,borderaxespad=0)
        details[domain]={'case':case,'budget':budget,'selection':rule,'median_gains':med,'slice_index':z,
                         'visible_gt_labels':[int(i) for i in np.unique(g) if i],
                         'gt_slice_pixel_counts':gt_pixel_counts,
                         'gt_slice_class_fractions':{name:count/sum(gt_pixel_counts.values()) for name,count in gt_pixel_counts.items()},
                         'slice_selection':(f'GT only: restrict MRI to axial slices with at least {opts.brain_min_class_pixels} pixels and {opts.brain_min_class_fraction:.1%} of tumour area per class; maximise the smallest class fraction of total foreground; ties by smallest largest-class fraction, largest total foreground area, then lowest index' if domain=='brain' else 'GT only: maximum class coverage. Maximise minimum normalised area among visible classes; ties by sum of normalised areas, total foreground pixels, then lowest index'),
                         'crop':[[s.start,s.stop] for s in roi],'alignment':getattr(loader,'log',None),
                         'mask_labels':{str(i+1):name for i,name in enumerate(names)},
                         'metrics':{k:str(v) for k,v in metric_paths[domain].items()},
                         'metrics_definition':('Official case-level macro voxel-wise and lesion-wise Dice and HD95 (mm) displayed; per-region voxel-wise mask Dice checked' if domain=='brain' else 'Official case-level macro voxel-wise Dice and HD95 (mm) displayed; lesion-wise metrics not applicable; per-region voxel-wise mask Dice checked'),
                         'overlay':'translucent ground-truth fill (alpha 0.42), opaque solid prediction contours (1.0 pt) in matching class colours'}
    # Put the shared overlay key directly under the cardiac class-colour key.
    add_overlay_legend(fig, class_legend)
    stem=f'qualitative_main_mri_ct_{opts.brain_budget}_{opts.care_budget}'
    for ext in (('pdf','png') if opts.format=='both' else (opts.format,)):
        path=out/f'{stem}.{ext}'; fig.savefig(path,dpi=300,bbox_inches='tight',pad_inches=.035); print('Saved',path,flush=True)
    plt.close(fig)
    with (out/f'{stem}_scores.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0])); w.writeheader(); w.writerows(records)
    (out/f'{stem}_manifest.json').write_text(json.dumps(details,indent=2))


def run_combined(root,out,opts):
    loaders={}; selections={}; metrics={}; metric_paths={}
    specs=(('brain',opts.brain_budget,Brain,opts.brain_case,opts.brain_nnunet_main),
           ('care',opts.care_budget,Care,opts.care_case,opts.care_nnunet_main))
    configs={}
    for domain,budget,cls,manual,nn in specs:
        p=paths(root,domain,budget,opts)
        if nn: p['nn']=resolve(root,nn)
        configs[domain]=p
    have_both=all('nn' in p for p in configs.values())
    if not opts.no_nnunet_main and not have_both and (opts.brain_nnunet_main or opts.care_nnunet_main):
        raise ValueError('An nnU-Net path is missing for one row. Supply the missing path or use --no-nnunet-main.')
    keys=COMBINED_KEYS+('nn',) if have_both and not opts.no_nnunet_main else COMBINED_KEYS
    if 'nn' not in keys:
        print('nnU-Net omitted from BOTH rows (explicit opt-out or no paths configured for both budgets).',flush=True)
    else:
        for domain,p in configs.items():
            print(f'{domain} nnU-Net: {p["nn"]}',flush=True)
    for domain,budget,cls,manual,nn in specs:
        loader=cls(root,{k:configs[domain][k] for k in keys},opts)
        loaders[domain]=loader
        metric_paths[domain]={k:metric_path(root,domain,budget,k,opts) for k in keys}
        metrics[domain]={k:read_metrics(p,domain,loader.cases,opts.allow_incomplete,include_lesion=(domain=='brain')) for k,p in metric_paths[domain].items()}
        selections[domain]=select_gain_case(loader,metrics[domain],manual,out,domain,budget,opts.brain_min_class_pixels,opts.brain_min_class_fraction)
    render_combined(loaders,selections,metrics,metric_paths,out,opts,keys)

RQ123_BUDGETS = (660, 8)
RQ123_STEM = 'qualitative_main_rq123_voco_660_8'


def select_rq123_case(loader, cases, metrics, opts, out):
    """Rank by typical absolute Dice across all eight configurations, not gains."""
    rows=[]
    for case in cases:
        scores={f'{b}_{k}':score_from_csv(metrics[b][k],case)[0]
                for b in RQ123_BUDGETS for k in MAIN}
        rows.append({'case':case, **scores, 'mean_dice':float(np.mean(list(scores.values())))})
    q1,median,q3=map(float,np.percentile([r['mean_dice'] for r in rows],[25,50,75]))
    for r in rows:
        r['distance_to_median']=abs(r['mean_dice']-median)
        r['eligible_typical_case']=q1<=r['mean_dice']<=q3 and r['mean_dice']>0
        r['balanced_slice_count']=''
        r['selected']=False
    candidates=sorted((r for r in rows if r['eligible_typical_case']),key=lambda r:(r['distance_to_median'],r['case']))
    if opts.rq123_case:
        candidates=[r for r in rows if r['case']==opts.rq123_case]
        if not candidates: raise ValueError('Requested --rq123-case is not shared across all eight configurations')
    choice=None
    for r in candidates:
        gt,_=loader.ground(r['case'])
        areas=np.stack([(gt==i).sum(axis=(0,1)) for i in (1,2,3)])
        r['balanced_slice_count']=int(eligible_brain_slices(areas,opts.brain_min_class_pixels,opts.brain_min_class_fraction).size)
        if r['balanced_slice_count']:
            choice=r; break
    if choice is None:
        raise ValueError('No eligible RQ1–RQ3 MRI case with the requested ground-truth class balance. Explicitly adjust --brain-min-class-fraction or --brain-min-class-pixels if necessary.')
    choice['selected']=True
    rule=('manual case selection; GT visibility constraints enforced' if opts.rq123_case else
          'Nearest median scan-level macro voxel-wise Dice averaged over the eight configurations (four models at two budgets), within the interquartile range and excluding all-zero cases; first case with eligible balanced GT slice; ties by case ID')
    with (out/f'{RQ123_STEM}_case_selection.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f'RQ1–RQ3 Q1/median/Q3={q1:.4f}/{median:.4f}/{q3:.4f}; selected {choice}',flush=True)
    return choice['case'],rule,{'q1':q1,'median':median,'q3':q3,'selected_mean':choice['mean_dice']}


def run_rq123(root,out,opts):
    loaders={}; metrics={}; metric_paths={}
    for b in RQ123_BUDGETS:
        p=paths(root,'brain',b,opts)
        loaders[b]=Brain(root,{k:p[k] for k in MAIN},opts)
        metric_paths[b]={k:metric_path(root,'brain',b,k,opts) for k in MAIN}
        metrics[b]={k:read_metrics(p,'brain',loaders[b].cases,opts.allow_incomplete,include_lesion=True) for k,p in metric_paths[b].items()}
    cases=common([set(l.cases) for l in loaders.values()],209,opts.allow_incomplete)
    full=loaders[660]
    case,rule,summary=select_rq123_case(full,cases,metrics,opts,out)
    gt,aff=full.ground(case); img=full.image(case,gt,aff)
    z=multiclass_slice(gt,'brain',opts.brain_min_class_pixels,opts.brain_min_class_fraction)
    g=view(gt,z,'brain'); union=g>0
    panels={}; records=[]
    # Validate all eight volumes before saving a figure. Retain just 2D slices.
    for b in RQ123_BUDGETS:
        for k in MAIN:
            pred=loaders[b].pred(k,case,gt,aff)
            computed=validate_dice(pred,gt,REGIONS,metrics[b][k],case,opts.dice_tolerance,f'brain{b}/{k}/{case}')
            d,h,ld,lh=score_from_csv(metrics[b][k],case)
            p=view(pred,z,'brain').copy(); panels[b,k]=(p,d,h,ld,lh); union|=p>0
            records.append({'domain':'brain','budget':b,'case':case,'slice_index':z,'model':k,
                            'macro_dice_3d':d,'macro_hd95_mm':h,'macro_lesion_dice_3d':ld,'macro_lesion_hd95_mm':lh,'mask_macro_dice_3d':computed,
                            'prediction_path':str(loaders[b].paths[k]),'metrics_csv':str(metric_paths[b][k]),'selection':rule})
            del pred
    roi=bounds(union,pad=12,minsize=90)
    im=view(img,z,'brain')[roi]; gg=g[roi]
    vals=img[np.isfinite(img)&(img!=0)]
    lo,hi=np.percentile(vals,[1,99]) if vals.size else (0,1)
    if hi<=lo: hi=lo+1
    names=CLASS_NAMES['brain']; cmap=ListedColormap(CLASS_COLORS[:3])
    fig=plt.figure(figsize=(6.7,3.95 if not opts.no_scores else 3.55))
    gs=fig.add_gridspec(4,4,height_ratios=(1,1,.15,.15),hspace=.53 if not opts.no_scores else .37,wspace=.045,
                       left=.125,right=.99,top=.88,bottom=.025)
    for i,b in enumerate(RQ123_BUDGETS):
        for j,k in enumerate(MAIN):
            a=fig.add_subplot(gs[i,j]); p,d,h,ld,lh=panels[b,k]
            a.imshow(im,cmap='gray',vmin=lo,vmax=hi,interpolation='nearest')
            a.imshow(np.ma.masked_equal(gg,0),cmap=cmap,alpha=.42,vmin=.5,vmax=3.5,interpolation='nearest')
            for lab,color in enumerate(CLASS_COLORS[:3],1):
                mask=p[roi]==lab
                if mask.any():
                    a.contour(np.arange(-1,mask.shape[1]+1),np.arange(-1,mask.shape[0]+1),np.pad(mask.astype(float),1),levels=[.5],colors=[color],linewidths=1.0,linestyles='solid')
            a.set_xlim(-.5,gg.shape[1]-.5); a.set_ylim(gg.shape[0]-.5,-.5)
            a.set_xticks([]); a.set_yticks([])
            for spine in a.spines.values(): spine.set_visible(False)
            if i==0: a.set_title(TITLES[k],fontsize=9,fontweight='medium',pad=4)
            if not opts.no_scores: a.set_xlabel(brain_annotation(d,h,ld,lh),fontsize=6.5,labelpad=2,linespacing=1.1)
            if j==0:
                y=(a.get_position().y0+a.get_position().y1)/2
                fig.text(.012,y,f'{b} labelled\npatients',ha='left',va='center',fontsize=8.1,fontweight='medium')
    legend=fig.add_subplot(gs[2,:]); legend.axis('off')
    class_legend=legend.legend(handles=[Patch(facecolor=CLASS_COLORS[i],edgecolor='none',label=n) for i,n in enumerate(names)],loc='center',ncol=3,fontsize=7.4,frameon=False,handlelength=.9,handletextpad=.35,columnspacing=.8)
    add_overlay_legend(fig, class_legend)
    counts={n:int(np.count_nonzero(g==i)) for i,n in enumerate(names,1)}
    fractions={n:v/sum(counts.values()) for n,v in counts.items()}
    print(f'RQ1–RQ3 case {case}, slice {z}: GT pixels {counts}; fractions {fractions}',flush=True)
    for ext in (('pdf','png') if opts.format=='both' else (opts.format,)):
        path=out/f'{RQ123_STEM}.{ext}'; fig.savefig(path,dpi=300,bbox_inches='tight',pad_inches=.035); print('Saved',path,flush=True)
    plt.close(fig)
    with (out/f'{RQ123_STEM}_scores.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0])); w.writeheader(); w.writerows(records)
    manifest={'case':case,'selection':rule,'cohort_summary':summary,'shared_case_count':len(cases),'budgets':RQ123_BUDGETS,'models':MAIN,'slice_index':z,
              'gt_slice_pixel_counts':counts,'gt_slice_class_fractions':fractions,
              'slice_selection':f'GT only: require {opts.brain_min_class_pixels} pixels and {opts.brain_min_class_fraction:.1%} of tumour area per class; maximise smallest class fraction; ties by smallest largest-class fraction, largest foreground area, lowest index',
              'crop':[[s.start,s.stop] for s in roi],'intensity_window':[float(lo),float(hi)],
              'alignment':{str(b):loaders[b].log for b in RQ123_BUDGETS},'metrics_definition':'Official scan-level macro voxel-wise and lesion-wise Dice and HD95 (mm) over ET, TC and WT displayed; per-region voxel-wise mask Dice verified','metrics':{str(b):{k:str(p) for k,p in metric_paths[b].items()} for b in RQ123_BUDGETS}}
    (out/f'{RQ123_STEM}_manifest.json').write_text(json.dumps(manifest,indent=2))


def select_brain_appendix(loader,root,out,opts,mm_loaders=None):
    """Nearest median full-supervision mean Dice, conditional on GT class visibility.

    Selection uses official case-level scores only to locate typical performance;
    the slice constraint/ranking uses exclusively ground-truth labels.
    """
    if mm_loaders is None:
        configs=tuple((660,k) for k in MAIN)
        loaders={660:loader}
        cases=loader.cases
        manual=opts.brain_case
        csv_name='brain_case_selection.csv'
        description='the four full-supervision UNet-B/ViT-Tiny scratch/VoCo configurations'
    else:
        configs=tuple((b,k) for b in (660,8) for k in GROUPS['mmunet'])
        loaders=mm_loaders
        cases=common([set(l.cases) for l in loaders.values()],209,opts.allow_incomplete)
        manual=opts.mmunet_case
        csv_name='brain_mmunet_case_selection.csv'
        description='the four MMUNet scratch/FOMO2JOMO configurations at 660 and 8 patients'
    metrics={f'{b}_{k}' if mm_loaders is not None else k:read_metrics(metric_path(root,'brain',b,k,opts),'brain',loaders[b].cases,opts.allow_incomplete) for b,k in configs}
    rows=[]
    for c in cases:
        scores={k:score_from_csv(m,c)[0] for k,m in metrics.items()}
        rows.append({'case':c,**scores,'mean':float(np.mean(list(scores.values())))})
    q1,median,q3=map(float,np.percentile([r['mean'] for r in rows],[25,50,75]))
    for r in rows:
        r.update(distance_to_median=abs(r['mean']-median),in_iqr=q1<=r['mean']<=q3,
                 all_zero=all(r[k]==0 for k in metrics),checked_gt=False,eligible_slice_count='',selected=False,
                 slice_index='',NET_pixels='',FLAIR_pixels='',ET_pixels='',NET_fraction='',FLAIR_fraction='',ET_fraction='')
    ordered=sorted(rows,key=lambda r:(r['distance_to_median'],r['case']))
    if manual:
        ordered=[r for r in ordered if r['case']==manual]
        if not ordered: raise ValueError(f'Manual MRI case {manual} is not in the shared test set')
    else:
        ordered=[r for r in ordered if r['in_iqr'] and not r['all_zero']]
    chosen=None
    for r in ordered:
        gt,_=loader.ground(r['case'])
        areas=np.stack([(gt==i).sum(axis=(0,1)) for i in (1,2,3)])
        valid=eligible_brain_slices(areas,opts.brain_min_class_pixels,opts.brain_min_class_fraction)
        r['checked_gt']=True; r['eligible_slice_count']=int(valid.size)
        if not valid.size: continue
        z=multiclass_slice(gt,'brain',opts.brain_min_class_pixels,opts.brain_min_class_fraction)
        counts=areas[:,z]; fractions=counts/counts.sum()
        r.update(selected=True,slice_index=z)
        for name,n,f in zip(('NET','FLAIR','ET'),counts,fractions):
            r[f'{name}_pixels']=int(n); r[f'{name}_fraction']=float(f)
        chosen=r; break
    with (out/csv_name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    if chosen is None:
        raise ValueError('No eligible appendix MRI case with all three exclusive classes visible on one axial slice. Inspect the case-selection CSV; thresholds were not relaxed.')
    rule=('Manual case; GT visibility enforced' if manual else
          f'Nearest median mean official full-volume macro voxel-wise Dice across {description}, within IQR, excluding all-zero cases, conditional on an eligible balanced GT slice')
    summary={'q1':q1,'median':median,'q3':q3,'selected_mean':chosen['mean'],'slice_index':chosen['slice_index'],
             'gt_slice_pixel_counts':{n:chosen[f'{n}_pixels'] for n in ('NET','FLAIR','ET')},
             'gt_slice_class_fractions':{n:chosen[f'{n}_fraction'] for n in ('NET','FLAIR','ET')},
             'slice_selection':f'GT only: >= {opts.brain_min_class_pixels} pixels and >= {opts.brain_min_class_fraction:.1%} of total tumour area per exclusive class; maximise smallest class fraction; ties by smallest largest-class fraction, largest foreground area, lowest index'}
    print(f'Brain appendix selected {chosen["case"]}: {summary}',flush=True)
    return chosen['case'],rule,summary


def run(opts):
    root=opts.root.resolve(); out=resolve(root,opts.output); out.mkdir(parents=True,exist_ok=True)
    opts.overrides=json.loads(opts.paths_json.read_text()) if opts.paths_json else {}
    opts.metric_overrides=json.loads(opts.metrics_json.read_text()) if opts.metrics_json else {}
    if opts.dice_tolerance<0: raise ValueError('--dice-tolerance must be nonnegative')
    if opts.brain_min_class_pixels<1: raise ValueError('--brain-min-class-pixels must be positive')
    if not 0<=opts.brain_min_class_fraction<=1/3: raise ValueError('--brain-min-class-fraction must be between 0 and 1/3')
    opts.care_data=resolve(root,opts.care_data)
    if opts.mode in ('rq123','all'):
        run_rq123(root,out,opts)
        if opts.mode=='rq123': return
    if opts.mode in ('combined','all'):
        run_combined(root,out,opts)
        if opts.mode=='combined': return
    records=[]; manifest={}
    brain_modes=('appendix','brain-appendix','all')
    targets={name:tuple(b for b in (660,8) if opts.mode in brain_modes or opts.mode==f'{name}-appendix' or opts.mode==f'{name}-{b}') for name in GROUPS}
    if opts.mode in ('main','all') or targets['unet'] or targets['vit']:
        p=paths(root,'brain',660,opts)
        main=Brain(root,{k:p[k] for k in MAIN},opts)
        case,rule,summary=select_brain_appendix(main,root,out,opts)
        manifest['brain']={'case':case,'selection':rule,'alignment_full_main':main.log,**summary}
        if opts.mode in ('main','all'):
            render(main,case,MAIN,{r:REGIONS[r] for r in ('WT','ET')},'brain',660,'qualitative_brain_compact',out,opts,records,rule)
        for name in ('unet','vit'):
            for budget in targets[name]:
                p=paths(root,'brain',budget,opts); keys=GROUPS[name]
                loader=Brain(root,{k:p[k] for k in keys},opts)
                if case not in loader.cases: raise ValueError(f'{case} not shared in {name} at {budget}')
                manifest[f'brain{budget}_{name}']=loader.log
                render(loader,case,keys,REGIONS,'brain',budget,f'appendix_qualitative_brain_{name}_{budget}',out,opts,records,rule)
    if targets['mmunet']:
        keys=GROUPS['mmunet']; loaders={}
        for b in (660,8):
            p=paths(root,'brain',b,opts)
            loaders[b]=Brain(root,{k:p[k] for k in keys},opts)
        case,rule,summary=select_brain_appendix(loaders[660],root,out,opts,mm_loaders=loaders)
        gt,aff=loaders[660].ground(case); z=summary['slice_index']
        union=view(gt,z,'brain')>0
        for loader in loaders.values():
            for k in keys:
                union |= view(loader.pred(k,case,gt,aff),z,'brain')>0
        roi=bounds(union,pad=12,minsize=90)
        manifest['brain_mmunet']={'case':case,'selection':rule,**summary,'crop':[[r.start,r.stop] for r in roi],'alignment':{str(b):l.log for b,l in loaders.items()}}
        for b in targets['mmunet']:
            render(loaders[b],case,keys,REGIONS,'brain',b,f'appendix_qualitative_brain_mmunet_{b}',out,opts,records,rule,shared_brain_roi=roi)
    if opts.mode in ('care','care-42','care-1','appendix','all'):
        p=paths(root,'care',42,opts); keys=('us','ua','uv','nn')
        full=Care(root,{k:p[k] for k in keys},opts)
        case,rule=select(full,keys,STRUCTURES,opts.care_case,out,'care')
        manifest['care']={'case':case,'selection':rule,'note':'NPY grid shapes and integer labels checked; orientation follows existing CARE export convention.'}
        for budget in (42,1):
            if opts.mode in ('care-42','care-1') and opts.mode!=f'care-{budget}': continue
            p=paths(root,'care',budget,opts)
            loader=full if budget==42 else Care(root,{k:p[k] for k in keys},opts)
            if case not in loader.cases: raise ValueError(f'{case} not shared at CARE budget {budget}')
            render(loader,case,keys,STRUCTURES,'care',budget,f'appendix_qualitative_care_{budget}',out,opts,records,rule)
    if records:
        with (out/f'qualitative_{opts.mode}_panel_scores.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(records[0])); w.writeheader(); w.writerows(records)
    if records:
        manifest['metrics_definition']='Official full-volume region-specific voxel-wise and lesion-wise Dice and HD95 (mm) displayed for brain MRI, voxel-wise Dice and HD95 (mm) for cardiac CT; all available official metrics retained in panel scores CSV; voxel-wise mask Dice checked per region.'
    (out/f'qualitative_{opts.mode}_manifest.json').write_text(json.dumps(manifest,indent=2))
    print('Done.',flush=True)

if __name__=='__main__': run(args_parser().parse_args())
