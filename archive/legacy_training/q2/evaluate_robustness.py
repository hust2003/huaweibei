from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import AlignedDataset, collate_batch
from src.checkpoint import load_model
from src.missing import apply_block_missing
from src.utils import get_device, move_to_device
from src.metrics import compute_metrics
from src.visualization import plot_missingness


def _reset_rng(seed=20260923):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


@torch.no_grad()
def eval_scenario(model, loader, device, pattern, rate, position=None, *, multiblock=False, seed=20260923):
    _reset_rng(seed)
    yc=[]; pc=[]; yr=[]; pr=[]
    for b in loader:
        b=move_to_device(b,device)
        c=apply_block_missing(
            b, prob=1., fixed_pattern=pattern, fixed_rate=rate,
            fixed_position=None if multiblock else position,
            synchronous_prob=1.0,
            multiblock_prob=1.0 if multiblock else 0.0,
            min_blocks=2 if multiblock else 1,
            max_blocks=5 if multiblock else 1,
            extra_independent_prob=0.0,
        )
        o=model(c)
        yc.extend(b['classification'].cpu().tolist()); pc.extend(o['probs'].argmax(-1).cpu().tolist())
        yr.extend(b['regression'].cpu().tolist()); pr.extend(o['regression'].cpu().tolist())
    return compute_metrics(yc,pc,yr,pr)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data',required=True)
    ap.add_argument('--checkpoint',required=True)
    ap.add_argument('--result-dir',default=str(ROOT/'result/result2'))
    ap.add_argument('--device',default=None)
    ap.add_argument('--full-grid',action='store_true')
    args=ap.parse_args()

    device=get_device(args.device)
    model,_=load_model(args.checkpoint,device)
    ds=AlignedDataset(args.data,'valid')
    loader=DataLoader(ds,batch_size=16,shuffle=False,num_workers=2,collate_fn=collate_batch)
    patterns=['T','A','V','TA','TV','AV','TAV']
    rates=[.1,.2,.3,.4,.5] if args.full_grid else [.1,.3,.5]
    positions=['begin','middle','end','random'] if args.full_grid else ['middle','random']
    rows=[]

    # Clean validation baseline.
    yc=[];pc=[];yr=[];pr=[]
    with torch.no_grad():
        for b in loader:
            b=move_to_device(b,device); o=model(b)
            yc.extend(b['classification'].cpu().tolist()); pc.extend(o['probs'].argmax(-1).cpu().tolist())
            yr.extend(b['regression'].cpu().tolist()); pr.extend(o['regression'].cpu().tolist())
    clean=compute_metrics(yc,pc,yr,pr)
    rows.append({'scenario':'clean','pattern':'NONE','rate':0.0,'position':'clean',**clean})
    print(rows[-1])

    # Controlled single-block grid: directly answers missing type × rate × position.
    for pat in patterns:
        for rate in rates:
            for pos in positions:
                m=eval_scenario(model,loader,device,pat,rate,pos,multiblock=False)
                rows.append({'scenario':'single_block','pattern':pat,'rate':rate,'position':pos,**m})
                print(rows[-1])

    # Multi-block local corruption: complementary validation experiment. No test labels/features are used.
    for pat in patterns:
        for rate in rates:
            m=eval_scenario(model,loader,device,pat,rate,None,multiblock=True,seed=20260923+int(rate*100)+sum(map(ord,pat)))
            rows.append({'scenario':'multi_block','pattern':pat,'rate':rate,'position':'random_multi',**m})
            print(rows[-1])

    out=Path(args.result_dir); out.mkdir(parents=True,exist_ok=True)
    df=pd.DataFrame(rows); df.to_csv(out/'missingness_analysis.csv',index=False)
    plot_missingness(out/'missingness_analysis.csv',out/'figures/robustness')


if __name__=='__main__':
    main()
