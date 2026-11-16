"""Measure gradient flow in the unchanged legacy checkpointing configuration."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'legacy_inference'))

import torch
from torch.utils.data import DataLoader,Subset
from src.data import AlignedDataset,collate_batch
from src.model import HighAccuracyMSA


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(); args.output.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(1111); torch.cuda.manual_seed_all(1111); torch.set_num_threads(8)
    checkpoint=ROOT/'legacy_inference/weights/seed_1111/best_joint.pt'
    ckpt=torch.load(checkpoint,map_location='cpu',weights_only=True)
    cfg=dict(ckpt['config']); cfg.update(text_model=str(ROOT/'legacy_inference/hf/bert-large-uncased'),
                                       local_files_only=True,hf_cache_dir=None,gradient_checkpointing=True)
    model=HighAccuracyMSA(cfg); model.load_state_dict(ckpt['state_dict'],strict=True); del ckpt
    model.cuda().train()
    ds=AlignedDataset(ROOT/'data/competition_aligned_50.pkl','train')
    batch=next(iter(DataLoader(Subset(ds,range(8)),batch_size=8,collate_fn=collate_batch)))
    batch={k:v.cuda() if torch.is_tensor(v) else v for k,v in batch.items()}
    output=model(batch)
    loss=torch.nn.functional.cross_entropy(output['logits'],batch['classification'])
    loss=loss+torch.nn.functional.smooth_l1_loss(output['regression'],batch['regression'])
    loss.backward()
    layers=[]
    for i,layer in enumerate(model.bert.encoder.layer):
        parameters=list(layer.parameters()); grads=[p.grad for p in parameters if p.grad is not None]
        layers.append({'layer':i,'trainable_tensors':sum(p.requires_grad for p in parameters),
                       'tensors_with_gradient':len(grads),'gradient_l1':sum(float(g.abs().sum()) for g in grads)})
    result={'status':'diagnostic_completed','evaluation_object':'legacy_gradient_flow_no_parameter_updates',
            'checkpoint':str(checkpoint),'split':'train','n':8,'optimizer_updates':0,
            'gradient_checkpointing':True,'checkpointing_setting':'Legacy Transformers default; no kwargs overridden',
            'bert_layers':layers,'upper_layers_have_nonzero_gradients':all(r['gradient_l1']>0 for r in layers[12:]),
            'task_head_gradient_l1':float(model.cls.weight.grad.abs().sum()),
            'scope':'Observed in current Python3.12/PyTorch2.8/Transformers4.47.1; does not prove historical training behavior under a different environment.'}
    (args.output/'gradient_diagnostic.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    (args.output/'config.json').write_text(json.dumps(cfg,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__': main()
