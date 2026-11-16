from __future__ import annotations
from pathlib import Path
import torch
from .model import HighAccuracyMSA

_HF = Path(__file__).resolve().parents[1] / "hf" / "bert-large-uncased"

def load_model(ckpt_path, device="cpu"):
    ck = torch.load(ckpt_path, map_location=device)
    cfg = dict(ck["config"])
    if _HF.exists() and cfg.get("text_backend", "bert") == "bert":
        cfg["text_model"] = str(_HF)
        cfg["local_files_only"] = True
        cfg["hf_cache_dir"] = None
    model = HighAccuracyMSA(cfg).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, ck
