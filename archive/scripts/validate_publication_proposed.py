"""Verify the proposed model's regression-protocol loss and variance gradients."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]; sys.path[:0]=[str(ROOT/'research'),str(ROOT/'scripts')]
import torch
from msa.ablations import configure_ablation
from msa.data import AlignedDataset,collate_batch
from msa.factory import build_model
from msa.missing import apply_fixed_missing
from msa.utils import move_to_device
from train_publication import paired_objective


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(); args.output.mkdir(parents=True,exist_ok=True); torch.set_num_threads(6)
    cfg=json.loads((ROOT/'research/configs/publication_v1.json').read_text())
    cfg.update(audio_dim=5,vision_dim=20,max_len=50,model_family='proposed')
    cfg=configure_ablation(cfg,'A0')
    ds=AlignedDataset(ROOT/'data/public/mosi/aligned_50.pkl','train')
    batch=collate_batch([ds[i] for i in [1,2,3]])
    corrupted=apply_fixed_missing(batch,mask_seed=3,fixed_rate=.5,fixed_pattern='TAV',synchronous_prob=1.)
    clean=move_to_device(batch,torch.device('cuda')); corrupt=move_to_device(corrupted,torch.device('cuda'))
    model=build_model(cfg).cuda().train()
    with torch.amp.autocast('cuda',dtype=torch.float16): loss,parts=paired_objective(model,clean,corrupt,cfg)
    loss.backward(); gradients={}
    for name in ['bert.embeddings.word_embeddings.weight','bert.encoder.layer.0.attention.self.query.weight',
                 'bert.encoder.layer.11.output.dense.weight','imp_t.net.3.weight','router.4.weight','reg.weight']:
        value=dict(model.named_parameters())[name].grad
        assert value is not None and torch.isfinite(value).all() and value.abs().sum()>0,name
        gradients[name]=float(value.float().norm())
    sigma=model.imp_t.net[3].weight.grad[model.d:]
    assert sigma.abs().sum()>0
    report={'passed':True,'loss':float(loss.detach()),'loss_components':parts,'gradient_norms':gradients,
            'variance_output_grad_norm':float(sigma.float().norm()),'optimizer_updates':0,'test_evaluated':False}
    (args.output/'checks.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__': main()
