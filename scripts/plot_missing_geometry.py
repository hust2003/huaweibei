"""Publication-quality input-mask illustration from one real validation sample."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'research'))
import numpy as np
import torch
from msa.data import AlignedDataset,collate_batch
from msa.missing import apply_fixed_missing


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(); args.output.mkdir(parents=True,exist_ok=True)
    ds=AlignedDataset(ROOT/'data/public/mosi/aligned_50.pkl','valid')
    index=next(i for i in range(len(ds)) if int(ds[i]['content_mask'].sum())>=25)
    batch=collate_batch([ds[index]]); content=batch['content_mask'][0].numpy(); n=int(content.sum())
    specs=[('Synchronous single block',dict(fixed_position='random',synchronous_prob=1.)),
           ('Asynchronous single blocks',dict(fixed_position='random',synchronous_prob=0.)),
           ('Synchronous multiple blocks',dict(multiblock_prob=1.,min_blocks=3,max_blocks=3,synchronous_prob=1.)),
           ('Synchronous random positions',dict(fixed_position='random_positions',synchronous_prob=1.))]
    arrays=[]; requested=[]
    for label,options in specs:
        out=apply_fixed_missing(batch,mask_seed=20261115,fixed_rate=.4,fixed_pattern='TAV',
                                extra_independent_prob=0.,**options)
        values=[]; masks=[]
        for m in ('text','audio','vision'):
            original=batch[f'original_obs_{m}'][0].numpy()[content]
            missing=out[f'synthetic_missing_{m}'][0].numpy()[content]
            row=np.where(original,0,1); row[missing]=2; values.append(row)
            masks.append(out[f'requested_missing_{m}'][0].numpy()[content])
        arrays.append(np.asarray(values)); requested.append(np.asarray(masks))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap,BoundaryNorm
    from matplotlib.patches import Patch
    plt.rcParams.update({'svg.fonttype':'none','pdf.fonttype':42,'font.size':10})
    colors=['#3288bd','#a6a6a6','#d95f02']; cmap=ListedColormap(colors)
    fig,axes=plt.subplots(4,1,figsize=(8.1,5.6),sharex=True)
    for axis,(label,_),values in zip(axes,specs,arrays):
        axis.imshow(values,aspect='auto',cmap=cmap,norm=BoundaryNorm([-.5,.5,1.5,2.5],3),interpolation='nearest')
        axis.set_yticks(range(3),['T','A','V']); axis.set_title(label,loc='left',fontsize=10)
        axis.set_xticks(np.arange(-.5,n,1),minor=True); axis.set_yticks(np.arange(-.5,3,1),minor=True)
        axis.grid(which='minor',color='white',linewidth=.35); axis.tick_params(which='minor',length=0)
    axes[-1].set_xlabel('Aligned content position (special tokens and padding excluded)')
    ticks=np.arange(0,n,5); axes[-1].set_xticks(ticks,[str(i+1) for i in ticks])
    fig.suptitle(f'Same requested missing fraction (40%); floor count = {int(n*.4)}/{n}',fontsize=12)
    fig.legend(handles=[Patch(facecolor=c,label=l) for c,l in zip(colors,['Observed','Originally unobserved','Artificially removed'])],
               loc='lower center',ncol=3,frameon=False,fontsize=9)
    fig.tight_layout(rect=[0,.05,1,.96])
    for suffix in ('png','svg','pdf'): fig.savefig(args.output/f'missing_geometry.{suffix}',dpi=300)
    plt.close(fig)
    np.savez_compressed(args.output/'input_masks.npz',values=np.asarray(arrays),requested_missing=np.asarray(requested))
    metadata={'figure_type':'input-mask illustration, not performance result','dataset':'mosi','split':'valid',
        'sample_selection':'First validation sample in original order with at least 25 content positions; no model output used',
        'id':batch['id'][0],'content_positions':n,'requested_fraction':.4,'requested_count_per_modality':int(.4*n),
        'mask_seed':20261115,'panels':[s[0] for s in specs],'optimizer_updates':0,'test_evaluated':False}
    (args.output/'figure_metadata.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2))
    (args.output/'caption.md').write_text('Structured local missingness illustrated on one MOSI validation input. All panels request the same fraction of content positions, using floor rounding. Blue denotes observed positions, gray originally unobserved positions, and orange synthetic removals. The first eligible sample is selected without inspecting labels or model predictions. This figure illustrates input masks and reports no performance result.\n')
    print(json.dumps(metadata,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__': main()
