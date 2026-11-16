from __future__ import annotations
import itertools
import numpy as np
import torch
from .utils import move_to_device

MODS=['text','audio','vision']

def _clone(b): return {k:(v.clone() if torch.is_tensor(v) else list(v) if isinstance(v,list) else v) for k,v in b.items()}

def mask_modalities(batch,keep):
    b=_clone(batch); keep=set(keep)
    for m in MODS:
        if m in keep: continue
        b[f'obs_{m}'][:]=False
        if m=='audio': b['audio'][:]=0
        elif m=='vision': b['vision'][:]=0
        elif b.get('text_bert') is not None:
            valid=b['valid_mask']; b['text_bert'][:,0,:]=torch.where(valid,torch.full_like(b['text_bert'][:,0,:],100),b['text_bert'][:,0,:])
            if 'text' in b: b['text'][:]=0
    return b

def scalar_score(out,target_class):
    # classification dominates, intensity change also represented separately by caller
    return out['probs'][:,target_class]

@torch.no_grad()
def exact_modality_shapley(model,batch,device,target_class):
    vals={}
    for r in range(4):
        for s in itertools.combinations(MODS,r):
            bb=move_to_device(mask_modalities(batch,s),device); o=model(bb); vals[frozenset(s)]=float(scalar_score(o,target_class).item())
    fact={0:1,1:1,2:2,3:6}; phi={}
    N=set(MODS)
    for m in MODS:
        x=0.
        for r in range(3):
            for s in itertools.combinations([z for z in MODS if z!=m],r):
                S=frozenset(s); w=fact[len(S)]*fact[3-len(S)-1]/fact[3]
                x += w*(vals[S|{m}]-vals[S])
        phi[m]=x
    return phi,vals

@torch.no_grad()
def temporal_occlusion(model,batch,device,target_class,window=1,score_reg_weight=.15):
    base_b=move_to_device(_clone(batch),device); base=model(base_b); bp=float(base['probs'][0,target_class]); br=float(base['regression'][0])
    valid=batch['valid_mask'][0].cpu().numpy().astype(bool); L=len(valid); out={m:np.zeros(L,float) for m in MODS}
    for m in MODS:
        positions=np.where(valid)[0]
        for t in positions:
            bb=_clone(batch); lo=max(0,t-window); hi=min(L,t+window+1); inds=torch.arange(lo,hi)
            bb[f'obs_{m}'][:,inds]=False
            if m=='audio': bb['audio'][:,inds]=0
            elif m=='vision': bb['vision'][:,inds]=0
            else:
                bb['text_bert'][:,0,inds]=100
                if 'text' in bb: bb['text'][:,inds]=0
            oo=model(move_to_device(bb,device)); pp=float(oo['probs'][0,target_class]); rr=float(oo['regression'][0])
            out[m][t]=abs(bp-pp)+score_reg_weight*abs(br-rr)/6.
    return out,{'base_probability':bp,'base_regression':br}
