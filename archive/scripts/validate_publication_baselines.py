"""Check meaningful visibility, mask-replay, checkpoint and real BERT gradients."""
import argparse
import copy
import json
from pathlib import Path
import random
import sys

ROOT=Path(__file__).resolve().parents[1]; sys.path[:0]=[str(ROOT/'research'),str(ROOT/'scripts')]
import numpy as np
import torch
from msa.data import AlignedDataset,collate_batch
from msa.factory import build_model
from msa.checkpoint import save_research_checkpoint,load_research_checkpoint
from msa.missing import apply_fixed_missing
from msa.utils import move_to_device
from train_publication import paired_objective


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(); args.output.mkdir(parents=True,exist_ok=True); torch.set_num_threads(6)
    cfg=json.loads((ROOT/'research/configs/publication_v1.json').read_text())
    ds=AlignedDataset(ROOT/'data/public/mosi/aligned_50.pkl','train')
    batch=collate_batch([ds[i] for i in [1,2,3]])
    cfg.update(audio_dim=5,vision_dim=20,max_len=50,model_family='late_fusion',w_consistency=0.,w_impute=0.)
    kwargs=dict(prob=.95,min_rate=.05,max_rate=.5,synchronous_prob=.5,multiblock_prob=.5,
                min_blocks=2,max_blocks=5,extra_independent_prob=0.,pattern_weights=cfg['missing_pattern_weights'])
    state=random.getstate(); first=apply_fixed_missing(batch,mask_seed=cfg['mask_seed']+1000000,**kwargs)
    assert random.getstate()==state
    split=[apply_fixed_missing(collate_batch([ds[i]]),mask_seed=cfg['mask_seed']+1000000,**kwargs) for i in [1,2,3]]
    for m in ('text','audio','vision'):
        assert torch.equal(first[f'requested_missing_{m}'],torch.cat([x[f'requested_missing_{m}'] for x in split]))
    checks=['sample-keyed training masks invariant to batching and preserve Python RNG']
    tiny=dict(cfg,text_backend='token_embedding',token_embedding_dim=16,token_vocab_size=30522)
    for family in ['late_fusion','text_only']:
        model=build_model(dict(tiny,model_family=family)).eval()
        oc=model(batch)
        changed=copy.deepcopy(batch); changed['audio']=torch.randn_like(changed['audio']); changed['vision']=torch.randn_like(changed['vision'])
        if family=='text_only': assert torch.equal(oc['regression'],model(changed)['regression'])
        else:
            hidden=copy.deepcopy(batch); hidden['obs_audio'].zero_(); hidden['obs_vision'].zero_()
            changed['obs_audio'].zero_(); changed['obs_vision'].zero_()
            assert torch.equal(model(hidden)['regression'],model(changed)['regression'])
        path=args.output/f'{family}_tiny_roundtrip.pt'
        save_research_checkpoint(model,path,{'epoch':0},compact=True)
        restored,_=load_research_checkpoint(path)
        assert torch.equal(oc['regression'],restored(batch)['regression'])
        missing=apply_fixed_missing(batch,mask_seed=1,fixed_rate=1.,fixed_pattern='TAV',synchronous_prob=1.)
        assert torch.isfinite(model(missing)['regression']).all()
        checks.append(f'{family}: hidden audio/vision do not affect predictions; empty-observation finite; strict checkpoint replay exact')
    clean=move_to_device(batch,torch.device('cuda'))
    corrupt=move_to_device(apply_fixed_missing(batch,mask_seed=7,fixed_rate=.5,fixed_pattern='TAV',synchronous_prob=1.),torch.device('cuda'))
    for family in ['late_fusion','text_only']:
        real_cfg=dict(cfg,model_family=family)
        model=build_model(real_cfg).cuda().train()
        with torch.amp.autocast('cuda',dtype=torch.float16): loss,_=paired_objective(model,clean,corrupt,real_cfg)
        loss.backward()
        for name in ['embeddings.word_embeddings.weight','encoder.layer.0.attention.self.query.weight',
                     'encoder.layer.11.output.dense.weight']:
            p=dict(model.bert.named_parameters())[name]
            assert p.requires_grad and p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0,name
        assert model.reg.weight.grad is not None and model.reg.weight.grad.abs().sum()>0
        checks.append(f'{family}: original AutoDL BERT-base real clean/corrupt backward reaches embeddings, first and last layer, regression head; zero optimizer updates')
        del model,loss; torch.cuda.empty_cache()
    # Preserve compatibility with already archived default-family models.
    old=ROOT/'result/20261115_183818_635299_mosi_A0_full_seed1111'
    model,_=load_research_checkpoint(old/'checkpoints/best_joint.pt','cuda')
    valid=AlignedDataset(ROOT/'data/public/mosi/aligned_50.pkl','valid')
    inputs=move_to_device(collate_batch([valid[i] for i in range(16)]),torch.device('cuda'))
    with torch.inference_mode(): pred=model(inputs)['regression'].cpu().numpy()
    import pandas as pd
    saved=pd.read_csv(old/'predictions.csv').pred_regression.to_numpy()[:16]
    delta=float(np.max(np.abs(pred-saved))); assert delta<1e-5,delta
    checks.append(f'old A0 default-family checkpoint remains compatible: 16 valid prediction max delta {delta:.3g}')
    report={'checks':checks,'passed':len(checks),'optimizer_updates':0,'test_evaluated':False}
    (args.output/'checks.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__': main()
