from __future__ import annotations
import pickle
from pathlib import Path
from typing import Any
import numpy as np
import torch
from torch.utils.data import Dataset


def load_pickle(path):
    with open(path,'rb') as f: return pickle.load(f)


def _arr(x,dtype=None): return np.asarray(x,dtype=dtype)


def infer_valid_mask(text_bert, audio, vision):
    if text_bert is not None:
        tb=_arr(text_bert)
        return (tb[1] if tb.ndim==2 else tb[:,1,:])>0
    a=_arr(audio); v=_arr(vision)
    return (np.abs(a).sum(-1)+np.abs(v).sum(-1))>1e-12



def infer_content_mask(text_bert, valid):
    """Aligned content positions excluding BERT padding/[CLS]/[SEP]."""
    valid=np.asarray(valid,bool).copy()
    if text_bert is None: return valid
    tb=_arr(text_bert); ids=tb[0] if tb.ndim==2 else tb[:,0,:]
    return valid & (ids!=0) & (ids!=101) & (ids!=102)

def _unk_block_mask(ids, valid, min_run=1):
    ids=np.asarray(ids); valid=np.asarray(valid,bool)
    out=np.zeros_like(valid,bool)
    if ids.ndim==1:
        rows=[(ids,valid,out)]
    else:
        rows=[(ids[i],valid[i],out[i]) for i in range(ids.shape[0])]
    for rid,rval,rout in rows:
        u=(rid==100)&rval; i=0
        while i<len(u):
            if not u[i]: i+=1; continue
            j=i+1
            while j<len(u) and u[j]: j+=1
            if j-i>=min_run: rout[i:j]=True
            i=j
    return out


def infer_observed_masks(text_bert,audio,vision,valid):
    a=_arr(audio); v=_arr(vision); valid=np.asarray(valid,bool)
    oa=(np.abs(a).sum(-1)>1e-12)&valid
    ov=(np.abs(v).sum(-1)>1e-12)&valid
    ot=valid.copy()
    if text_bert is not None:
        tb=_arr(text_bert); ids=tb[0] if tb.ndim==2 else tb[:,0,:]
        # In Attachment 3, local text loss is encoded by BERT [UNK] token id=100.
        # A one-position [UNK] is still a valid local missing interval; do not require run length >=2.
        ot &= ~_unk_block_mask(ids,valid,min_run=1)
    return ot,oa,ov


def _scalar(x, default=0):
    if x is None: return default
    a=np.asarray(x).reshape(-1)
    return a[0].item() if len(a) else default


def with_research_masks(out):
    """Keep BERT attention separate from content and natural modality availability."""
    attention=out['valid_mask'].clone()
    tb=out.get('text_bert')
    ids=None if tb is None else (tb[0] if tb.ndim==2 else tb[:,0])
    content=attention.clone() if ids is None else attention & (ids!=0) & (ids!=101) & (ids!=102)
    out['attention_mask']=attention
    out['content_mask']=content
    out['valid_mask']=content.clone()  # Compatibility alias within the research package only.
    for name in ('text','audio','vision'):
        out[f'obs_{name}'] &= content
        out[f'original_obs_{name}']=out[f'obs_{name}'].clone()
    return out


class AlignedDataset(Dataset):
    def __init__(self,pkl_path,split):
        data=load_pickle(pkl_path)
        if split not in data: raise KeyError(f'{split} not in {list(data)}')
        self.d=data[split]; self.n=len(self.d['audio'])
        # Competition label rule: r<0 -> Negative(0), r==0 -> Neutral(1), r>0 -> Positive(2).
        # Validate once at dataset construction so label=0 can never be silently folded into Positive.
        if 'classification_labels' in self.d and 'regression_labels' in self.d:
            yc=np.asarray(self.d['classification_labels']).reshape(self.n,-1)[:,0].astype(int)
            yr=np.asarray(self.d['regression_labels']).reshape(self.n,-1)[:,0].astype(float)
            expected=np.ones(self.n,dtype=int); expected[yr<0]=0; expected[yr>0]=2
            bad=np.where(yc!=expected)[0]
            if len(bad):
                raise ValueError(f'{split}: {len(bad)} label inconsistencies; label=0 must be Neutral only. First indices: {bad[:10].tolist()}')
    def __len__(self): return self.n
    def __getitem__(self,i):
        tb=_arr(self.d['text_bert'][i],np.int64) if 'text_bert' in self.d else None
        a=_arr(self.d['audio'][i],np.float32); v=_arr(self.d['vision'][i],np.float32)
        valid=infer_valid_mask(tb,a,v); ot,oa,ov=infer_observed_masks(tb,a,v,valid)
        ycls=int(_scalar(self.d.get('classification_labels',[0]*self.n)[i]))
        yreg=float(_scalar(self.d.get('regression_labels',[0.0]*self.n)[i]))
        out={'id':str(self.d.get('id',np.arange(self.n))[i]),
             'raw_text':str(self.d.get('raw_text',['']*self.n)[i]),
             'text_bert':torch.from_numpy(tb) if tb is not None else None,
             'audio':torch.from_numpy(a),'vision':torch.from_numpy(v),
             'valid_mask':torch.from_numpy(valid.astype(bool)),
             'obs_text':torch.from_numpy(ot.astype(bool)),
             'obs_audio':torch.from_numpy(oa.astype(bool)),
             'obs_vision':torch.from_numpy(ov.astype(bool)),
             'classification':torch.tensor(ycls,dtype=torch.long),
             'regression':torch.tensor(yreg,dtype=torch.float32)}
        if 'text' in self.d: out['text']=torch.from_numpy(_arr(self.d['text'][i],np.float32))
        return with_research_masks(out)


def collate_batch(batch):
    out={}
    for k in batch[0]:
        vals=[b[k] for b in batch]
        if vals[0] is None: out[k]=None
        elif torch.is_tensor(vals[0]): out[k]=torch.stack(vals)
        else: out[k]=vals
    return out


def load_single_sample(path):
    obj=load_pickle(path)
    if isinstance(obj,dict) and 'test' in obj and isinstance(obj['test'],dict):
        d=obj['test']; idx=0
        get=lambda k,default=None: d.get(k,default)
        tb=_arr(get('text_bert')[idx],np.int64) if get('text_bert') is not None else None
        a=_arr(get('audio')[idx],np.float32); v=_arr(get('vision')[idx],np.float32)
        text=_arr(get('text')[idx],np.float32) if get('text') is not None else None
        raw=str(get('raw_text',[''])[idx]) if get('raw_text') is not None else ''
        sid=str(get('id',[Path(path).stem])[idx]) if get('id') is not None else Path(path).stem
    else:
        d=obj; tb=_arr(d['text_bert'],np.int64) if 'text_bert' in d else None
        a=_arr(d['audio'],np.float32); v=_arr(d['vision'],np.float32)
        text=_arr(d['text'],np.float32) if 'text' in d else None
        raw=str(d.get('raw_text','')); sid=str(d.get('id',Path(path).stem))
    valid=infer_valid_mask(tb,a,v); ot,oa,ov=infer_observed_masks(tb,a,v,valid)
    out={'id':[sid],'raw_text':[raw],
         'text_bert':torch.from_numpy(tb).unsqueeze(0) if tb is not None else None,
         'audio':torch.from_numpy(a).unsqueeze(0),'vision':torch.from_numpy(v).unsqueeze(0),
         'valid_mask':torch.from_numpy(valid.astype(bool)).unsqueeze(0),
         'obs_text':torch.from_numpy(ot.astype(bool)).unsqueeze(0),
         'obs_audio':torch.from_numpy(oa.astype(bool)).unsqueeze(0),
         'obs_vision':torch.from_numpy(ov.astype(bool)).unsqueeze(0)}
    if text is not None: out['text']=torch.from_numpy(text).unsqueeze(0)
    return with_research_masks(out)


def list_pkls(folder):
    return sorted(Path(folder).glob('*.pkl'))
