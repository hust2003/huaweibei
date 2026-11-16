from __future__ import annotations
import torch
from .model import HighAccuracyMSA

def load_model(ckpt_path,device='cpu'):
    ck=torch.load(ckpt_path,map_location=device)
    model=HighAccuracyMSA(ck['config']).to(device); model.load_state_dict(ck['state_dict']); model.eval()
    return model,ck
