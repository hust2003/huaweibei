"""Save a common per-sample validation missingness protocol before model comparison."""
import argparse
import csv
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'research'))
import numpy as np
import torch
from msa.data import AlignedDataset,collate_batch
from msa.missing import apply_fixed_missing


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True); parser.add_argument('--mask-seed',type=int,default=20261115)
    parser.add_argument('--dataset',choices=['mosi','mosei'],default='mosi')
    args=parser.parse_args(); args.output.mkdir(parents=True,exist_ok=True); torch.set_num_threads(4)
    ds=AlignedDataset(args.data,'valid')
    if len(ds)!=dict(mosi=229,mosei=1871)[args.dataset]: raise RuntimeError('Unexpected official validation split for selected dataset')
    batch=collate_batch([ds[i] for i in range(len(ds))])
    patterns=['T','A','V','TA','TV','AV','TAV']; modalities=['text','audio','vision']
    specs=[{'condition_id':'clean','pattern':'NONE','rate':0.,'mechanism':'none','distribution':'clean'}]
    for mechanism in ['single_block','multi_block','random_positions']:
        for pattern in patterns:
            for rate in [.1,.2,.3,.4,.5,.6]:
                specs.append({'condition_id':f'{mechanism}_{pattern}_{int(rate*100)}',
                              'pattern':pattern,'rate':rate,'mechanism':mechanism,
                              'distribution':'stress_above_training_maximum' if rate>.5 else 'within_training_maximum'})
    requested=[]; supervised=[]; summaries=[]
    for index,spec in enumerate(specs):
        settings={'fixed_pattern':spec['pattern'],'fixed_rate':spec['rate'],
                  'synchronous_prob':1.,'extra_independent_prob':0.,'prob':1.}
        if spec['mechanism']=='multi_block':
            settings.update(fixed_position=None,multiblock_prob=1.,min_blocks=2,max_blocks=5)
        else:
            settings.update(fixed_position='random_positions' if spec['mechanism']=='random_positions' else 'random',
                            multiblock_prob=0.,min_blocks=1,max_blocks=1)
        corrupt=apply_fixed_missing(batch,mask_seed=args.mask_seed,**settings)
        content=batch['content_mask']; denominator=int(content.sum())
        r=np.stack([corrupt[f'requested_missing_{m}'].numpy() for m in modalities],1)
        s=np.stack([corrupt[f'synthetic_missing_{m}'].numpy() for m in modalities],1)
        requested.append(r); supervised.append(s)
        for m in modalities:
            original=batch[f'original_obs_{m}']; chosen=corrupt[f'requested_missing_{m}']; synthetic=corrupt[f'synthetic_missing_{m}']
            assert torch.equal(synthetic,chosen & original & content)
            assert not (chosen & ~content).any()
            summaries.append({**spec,'modality':m,'mask_seed':args.mask_seed,'n':len(ds),
                              'content_positions':denominator,'requested_positions':int(chosen.sum()),
                              'new_missing_positions':int(synthetic.sum()),
                              'requested_rate_realized':float(chosen.sum()/denominator),
                              'new_missing_rate_realized':float(synthetic.sum()/denominator),
                              'final_missing_rate':float((content&~corrupt[f'obs_{m}']).sum()/denominator)})
        if index%20==0 or index==len(specs)-1: print(f'Prepared {index+1}/{len(specs)} conditions',flush=True)
    np.savez_compressed(args.output/'fixed_masks.npz',
                        ids=np.asarray(batch['id']),content_mask=batch['content_mask'].numpy(),
                        original_obs=np.stack([batch[f'original_obs_{m}'].numpy() for m in modalities],1),
                        requested_missing=np.stack(requested),supervision_mask=np.stack(supervised))
    (args.output/'protocol.json').write_text(json.dumps({'dataset':args.dataset,'split':'valid','n':len(ds),
        'mask_seed':args.mask_seed,'modalities':modalities,'conditions':specs,
        'rounding':'floor(content_length * requested_rate)','synchronous_modalities':True,
        'purpose':'Shared validation perturbations, not model performance results'},indent=2),encoding='utf-8')
    with (args.output/'mask_summary.csv').open('w',newline='',encoding='utf-8') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(summaries[0])); writer.writeheader(); writer.writerows(summaries)
    print(f'Saved {len(specs)} conditions for {len(ds)} validation samples',flush=True)


if __name__=='__main__': main()
