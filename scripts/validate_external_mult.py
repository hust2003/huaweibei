"""Exercise the real pinned MulT model before any publication training."""
import argparse
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'research'))
import torch
from torch.nn import functional as F
from msa.data import AlignedDataset,collate_batch
from msa.external_mult import mult_configuration
from msa.factory import build_model
from msa.checkpoint import save_research_checkpoint,load_research_checkpoint
from msa.missing import apply_fixed_missing
from msa.utils import move_to_device


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(); args.output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4); torch.manual_seed(991)
    cfg=json.loads((ROOT/'research/configs/publication_v1.json').read_text())
    cfg.update(model_family='official_mult',model_id='MULT',dataset='mosi',audio_dim=5,vision_dim=20,max_len=50)
    cfg=mult_configuration(cfg); model=build_model(cfg).cuda().eval()
    ds=AlignedDataset(ROOT/'data/public/mosi/aligned_50.pkl','train')
    batch=collate_batch([ds[i] for i in [1,2]])
    missing=apply_fixed_missing(batch,mask_seed=5,fixed_rate=.5,fixed_pattern='TAV',synchronous_prob=1.)
    clean=move_to_device(batch,torch.device('cuda')); corrupt=move_to_device(missing,torch.device('cuda'))
    checks={'parameters_total':sum(p.numel() for p in model.parameters()),
        'fusion_parameters':sum(p.numel() for p in model.core.parameters()),'native_stream_dimension':30}
    with torch.inference_mode():
        output=model(corrupt); reg=model.native(corrupt)[0].squeeze(-1)
        assert torch.equal(reg,output['regression'])
        changed={k:v.clone() if torch.is_tensor(v) else v for k,v in corrupt.items()}
        changed['audio'][1]=torch.randn_like(changed['audio'][1]); changed['vision'][1]=torch.randn_like(changed['vision'][1])
        changed['text_bert'][1,0]=103
        peer_delta=float((reg[0]-model(changed)['regression'][0]).abs()); assert peer_delta<1e-6,peer_delta
        singles=[]
        for i in range(2):
            row={k:v[i:i+1] if torch.is_tensor(v) or isinstance(v,list) else v for k,v in corrupt.items()}
            singles.append(model(row)['regression'])
        batch_delta=float((reg-torch.cat(singles)).abs().max()); assert batch_delta<1e-4,batch_delta
        loss,parts=model.paired_loss(clean,corrupt,cfg)
        expected=cfg['clean_loss_weight']*F.l1_loss(model(clean)['regression'],clean['regression'])+F.l1_loss(reg,clean['regression'])
        loss_delta=float((loss-expected).abs()); assert loss_delta<1e-6,loss_delta
        all_missing=apply_fixed_missing(batch,mask_seed=9,fixed_rate=1.,fixed_pattern='TAV',synchronous_prob=1.)
        assert torch.isfinite(model(move_to_device(all_missing,torch.device('cuda')))['regression']).all()
    checks.update(native_prediction_equal=True,native_paired_loss_max_delta=loss_delta,
        prediction_batching_max_delta=batch_delta,changed_peer_prediction_max_delta=peer_delta,all_missing_finite=True)
    model.train()
    with torch.amp.autocast('cuda',dtype=torch.float16): loss,parts=model.paired_loss(clean,corrupt,cfg)
    assert torch.isfinite(loss)
    (128*loss).backward()
    for name in ['text_model.model.embeddings.word_embeddings.weight',
        'core.trans_l_with_a.layers.0.self_attn.in_proj_weight','core.proj1.weight']:
        gradient=dict(model.named_parameters())[name].grad
        assert gradient is not None and torch.isfinite(gradient).all() and gradient.abs().sum()>0,name
        checks[name+'_scaled_grad_norm']=float(gradient.float().norm())
    model.zero_grad(set_to_none=True); model.eval()
    with torch.inference_mode(): before=model(corrupt)['regression'].cpu()
    info=save_research_checkpoint(model,args.output/'mult_roundtrip.pt',{'epoch':0},compact=True)
    del model,output,loss; torch.cuda.empty_cache()
    restored,payload=load_research_checkpoint(args.output/'mult_roundtrip.pt','cuda')
    state=restored.state_dict(); assert all(torch.equal(value,state[key].cpu()) for key,value in payload['state_dict'].items())
    with torch.inference_mode(): after=restored(corrupt)['regression'].cpu()
    replay=float((before-after).abs().max()); assert torch.allclose(before,after,atol=1e-5,rtol=1e-5),replay
    checks.update(checkpoint_state_bitwise_equal=True,checkpoint_prediction_max_delta=replay,
        checkpoint_info=info,amp_scale=128,optimizer_updates=0,test_evaluated=False,passed=True,loss_components=parts)
    (args.output/'checks.json').write_text(json.dumps(checks,indent=2))
    (args.output/'adapter_config.json').write_text(json.dumps(cfg,indent=2))
    print(json.dumps(checks,indent=2),flush=True)


if __name__=='__main__': main()
