"""Check the pinned TFR adapter before any formal baseline training."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'research'))
import torch
from msa.data import AlignedDataset,collate_batch
from msa.external_baselines import tfr_configuration
from msa.factory import build_model
from msa.checkpoint import save_research_checkpoint,load_research_checkpoint
from msa.missing import apply_fixed_missing
from msa.utils import move_to_device


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(); args.output.mkdir(parents=True,exist_ok=True); torch.set_num_threads(5)
    cfg=json.loads((ROOT/'research/configs/publication_v1.json').read_text())
    cfg.update(model_family='official_tfr',model_id='TFR',dataset='mosi',audio_dim=5,vision_dim=20,max_len=50)
    cfg=tfr_configuration(cfg); model=build_model(cfg).cuda().eval()
    ds=AlignedDataset(ROOT/'data/public/mosi/aligned_50.pkl','train')
    batch=collate_batch([ds[i] for i in [1,2,3]])
    corrupted=apply_fixed_missing(batch,mask_seed=5,fixed_rate=.5,fixed_pattern='TAV',synchronous_prob=1.)
    clean=move_to_device(batch,torch.device('cuda')); corrupt=move_to_device(corrupted,torch.device('cuda'))
    with torch.inference_mode():
        pred=model(corrupt)['regression']; native,rec=model.native_pair(clean,corrupt)
        delta=float((pred-native.squeeze(-1)).abs().max()); assert delta<1e-6,delta
        # Prediction must be independent of the clean targets and batch mates.
        other={k:v.clone() if torch.is_tensor(v) else v for k,v in clean.items()}
        other['audio']=torch.randn_like(other['audio']); other['vision']=torch.randn_like(other['vision'])
        other_native,_=model.native_pair(other,corrupt)
        oracle_delta=float((native-other_native).abs().max()); assert oracle_delta==0,oracle_delta
        singles=[]
        for i in range(3):
            row={k:v[i:i+1] if torch.is_tensor(v) or isinstance(v,list) else v for k,v in corrupt.items()}
            singles.append(model(row)['regression'])
        batch_delta=float((pred-torch.cat(singles)).abs().max()); assert batch_delta<1e-5,batch_delta
    checks={'prediction_only_matches_native':delta,'prediction_independent_of_clean_audio_vision_targets':oracle_delta,
            'prediction_batching_max_delta':batch_delta}
    model.train(); loss,parts=model.paired_loss(clean,corrupt,cfg); assert torch.isfinite(loss)
    loss.backward()
    for name in ['core.text_model.model.embeddings.word_embeddings.weight','core.generator_t.Model.linear.weight',
                 'core.align_subnet.Model.trans_l_with_a.layers.0.self_attn.in_proj_weight']:
        value=dict(model.named_parameters())[name].grad
        assert value is not None and torch.isfinite(value).all() and value.abs().sum()>0,name
        checks[name+'_grad_norm']=float(value.float().norm())
    model.zero_grad(set_to_none=True)
    with torch.amp.autocast('cuda',dtype=torch.float16): amp_loss,amp_parts=model.paired_loss(clean,corrupt,cfg)
    assert torch.isfinite(amp_loss)
    (128.*amp_loss).backward()
    gradient=model.bert.encoder.layer[0].attention.self.query.weight.grad
    assert gradient is not None and torch.isfinite(gradient).all() and gradient.abs().sum()>0
    checks['amp_loss']=float(amp_loss.detach()); checks['amp_real_backward_scale']=128.
    model.zero_grad(set_to_none=True); model.eval()
    with torch.inference_mode(): before=model(corrupt)['regression'].cpu()
    path=args.output/'tfr_roundtrip.pt'; save_research_checkpoint(model,path,{'epoch':0},compact=True)
    del model; torch.cuda.empty_cache()
    restored,payload=load_research_checkpoint(path,'cuda')
    state=restored.state_dict()
    for key,value in payload['state_dict'].items():
        assert torch.equal(value,state[key].cpu()),key
    with torch.inference_mode(): after=restored(corrupt)['regression'].cpu()
    replay_delta=float((before-after).abs().max()); assert replay_delta<1e-5,replay_delta
    checks.update(checkpoint_replay_max_delta=replay_delta,checkpoint_state_bitwise_equal=True,
                  checkpoint_prediction_absolute_tolerance=1e-5,optimizer_updates=0,test_evaluated=False,
                  native_loss_components=parts,passed=True)
    (args.output/'checks.json').write_text(json.dumps(checks,indent=2))
    (args.output/'adapter_config.json').write_text(json.dumps(cfg,indent=2))
    print(json.dumps(checks,indent=2),flush=True)


if __name__=='__main__': main()
