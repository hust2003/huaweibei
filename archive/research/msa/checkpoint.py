"""Lossless checkpoints referencing immutable, frozen original BERT parameters."""
import hashlib
from pathlib import Path

import torch
from .factory import build_model

_HASHES={}


def fingerprint(path):
    path=Path(path).resolve(); stat=path.stat(); key=(str(path),stat.st_size,stat.st_mtime_ns)
    if key not in _HASHES:
        h=hashlib.sha256()
        with path.open('rb') as handle:
            for chunk in iter(lambda:handle.read(8*1024*1024),b''): h.update(chunk)
        _HASHES[key]=h.hexdigest()
    return {'path':str(path),'bytes':stat.st_size,'sha256':_HASHES[key]}


def prepare_reference(model):
    omitted=[name for name,p in model.named_parameters() if name.startswith('bert.') and not p.requires_grad]
    if not omitted: return None,[]
    directory=Path(model.cfg['text_model'])
    source=next((directory/name for name in ('model.safetensors','pytorch_model.bin') if (directory/name).is_file()),None)
    if source is None: raise FileNotFoundError('Original local BERT weights required for frozen-reference checkpoint')
    reference=fingerprint(source)
    previous=getattr(model,'_checkpoint_base_reference',None)
    if previous is not None and previous!=reference: raise RuntimeError('Original pretrained weights changed during training')
    model._checkpoint_base_reference=reference
    return reference,omitted


def save_research_checkpoint(model,path,metadata,*,compact=True):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    reference,omitted=prepare_reference(model) if compact else (None,[])
    skipped=set(omitted)
    state={name:value.detach().cpu() for name,value in model.state_dict().items() if name not in skipped}
    payload={**metadata,'config':dict(model.cfg),'state_dict':state,
             'checkpoint_format':'frozen_bert_reference_v1' if omitted else 'full_v1',
             'frozen_reference':reference,'omitted_frozen_keys':omitted,
             'saved_state_numel':sum(value.numel() for value in state.values())}
    temporary=path.with_suffix(path.suffix+'.tmp')
    torch.save(payload,temporary); temporary.replace(path)
    return {'format':payload['checkpoint_format'],'bytes':path.stat().st_size,
            'saved_tensors':len(state),'saved_numel':payload['saved_state_numel'],
            'omitted_frozen_tensors':len(omitted),'frozen_reference':reference}


def load_research_checkpoint(path,device='cpu',*,evaluation=True):
    payload=torch.load(path,map_location='cpu',weights_only=True)
    cfg=dict(payload['config'])
    if evaluation: cfg['gradient_checkpointing']=False
    if payload.get('checkpoint_format')=='frozen_bert_reference_v1':
        expected=payload['frozen_reference']; actual=fingerprint(expected['path'])
        if actual!=expected: raise RuntimeError('Frozen pretrained reference hash/size/path mismatch')
        cfg['local_files_only']=True
        reference_model=build_model(cfg)
        omitted=set(payload['omitted_frozen_keys'])
        frozen={name for name,p in reference_model.named_parameters() if name.startswith('bert.') and not p.requires_grad}
        reference_state=reference_model.state_dict()
        if omitted!=frozen or set(payload['state_dict'])!=set(reference_state)-omitted:
            raise RuntimeError('Compact checkpoint missing/unexpected keys do not match the frozen BERT reference')
        merged={name:reference_state[name] for name in omitted}
        merged.update(payload['state_dict'])
        del reference_model,reference_state
        # Use the same fresh allocation + strict copy path as full checkpoint recovery.
        # from_pretrained can keep different tensor layouts even when values are identical.
        model=build_model(cfg,checkpoint_state=merged)
    else:
        model=build_model(cfg,checkpoint_state=payload['state_dict'])
    model.to(device)
    if evaluation: model.eval()
    return model,payload
