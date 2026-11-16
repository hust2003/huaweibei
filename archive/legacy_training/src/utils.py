from __future__ import annotations
import json, os, random
from pathlib import Path
import numpy as np
import torch


def seed_everything(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def load_json(path):
    with open(path, 'r', encoding='utf-8') as f: return json.load(f)


def save_json(obj, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f: json.dump(obj, f, ensure_ascii=False, indent=2)


def get_device(device=None):
    if device: return torch.device(device)
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def ensure_dir(path):
    p=Path(path); p.mkdir(parents=True, exist_ok=True); return p


def move_to_device(batch, device):
    out={}
    for k,v in batch.items():
        out[k]=v.to(device, non_blocking=True) if torch.is_tensor(v) else v
    return out


def human_params(model):
    n=sum(p.numel() for p in model.parameters()); t=sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {'parameters': int(n), 'trainable_parameters': int(t)}
