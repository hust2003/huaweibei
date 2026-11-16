"""Real-model EMOE source/loss/masking/gradient/reload checks, without test data."""
import argparse
import importlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'research'))
import torch
from torch.nn import functional as F
from msa.data import AlignedDataset,collate_batch
from msa.external_emoe import emoe_configuration
from msa.factory import build_model
from msa.checkpoint import save_research_checkpoint,load_research_checkpoint
from msa.missing import apply_fixed_missing
from msa.utils import move_to_device


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(); args.output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4); torch.manual_seed(991)
    cfg=json.loads((ROOT/'research/configs/publication_v1.json').read_text())
    cfg.update(model_family='official_emoe',model_id='EMOE',dataset='mosi',audio_dim=5,vision_dim=20,max_len=50)
    cfg=emoe_configuration(cfg); model=build_model(cfg).cuda().eval()
    ds=AlignedDataset(ROOT/'data/public/mosi/aligned_50.pkl','train')
    batch=collate_batch([ds[i] for i in [1,2]])
    corrupt_cpu=apply_fixed_missing(batch,mask_seed=5,fixed_rate=.5,fixed_pattern='TAV',synchronous_prob=1.)
    clean=move_to_device(batch,torch.device('cuda')); corrupt=move_to_device(corrupt_cpu,torch.device('cuda'))
    checks={'parameters_total':sum(p.numel() for p in model.parameters()),
        'router_parameters':sum(p.numel() for p in model.core.Router.parameters())}
    with torch.inference_mode():
        output=model.native(corrupt); pred=model(corrupt)['regression']
        assert torch.equal(pred,output['logits_c'].squeeze(-1))
        singles=[]
        for i in range(2):
            row={k:v[i:i+1] if torch.is_tensor(v) or isinstance(v,list) else v for k,v in corrupt.items()}
            singles.append(model(row)['regression'])
        delta=float((pred-torch.cat(singles)).abs().max())
        # Semantic batch independence is checked at fixed shape, separating it
        # from different GEMM kernels selected for batch sizes one and two.
        changed={k:v.clone() if torch.is_tensor(v) else v for k,v in corrupt.items()}
        changed['audio'][1]=torch.randn_like(changed['audio'][1])
        changed['vision'][1]=torch.randn_like(changed['vision'][1])
        changed['text_bert'][1,0]=103
        peer_delta=float((pred[0]-model(changed)['regression'][0]).abs())
        checks.update(prediction_batching_max_delta=delta,prediction_changed_peer_max_delta=peer_delta,
            batch_predictions=pred.tolist(),single_predictions=torch.cat(singles).tolist())
        (args.output/'batching_checks.json').write_text(json.dumps(checks,indent=2))
        assert peer_delta<1e-6,peer_delta
        assert delta<1e-4,delta
        # Independent direct transcription of the author trainer (including channel order).
        utils=importlib.import_module('trains.utils.functions'); y=clean['regression'][:,None]
        w=output['channel_weight']; dist=torch.zeros_like(w)
        for i in range(len(y)):
            values=[utils.eva_imp(output['logits_'+m],y)[i] for m in ['l','v','a']]
            denominator=sum(1/(v+.1) for v in values)
            for j,v in enumerate(values): dist[i,j]=(1/(v+.1))/denominator
        teacher=(output['l_proj']*w[:,0:1]+output['v_proj']*w[:,1:2]+output['a_proj']*w[:,2:3]).detach()
        expected=F.l1_loss(output['logits_c'],y)+sum(F.l1_loss(output['logits_'+m],y) for m in ['l','v','a'])/3
        expected+=.1*(utils.entropy_balance(w)+.1*((dist.detach()-w)**2).mean())+.1*utils.uni_distill(output['c_proj'],teacher)
        actual,_=model.native_loss(output,clean['regression'])
        difference=float((actual-expected).abs()); assert difference<1e-6,difference
        checks['native_loss_transcription_max_delta']=difference
        all_missing=apply_fixed_missing(batch,mask_seed=9,fixed_rate=1.,fixed_pattern='TAV',synchronous_prob=1.)
        assert torch.isfinite(model(move_to_device(all_missing,torch.device('cuda')))['regression']).all()
        checks['whole_content_missing_finite']=True
    model.train()
    with torch.amp.autocast('cuda',dtype=torch.float16): loss,parts=model.paired_loss(clean,corrupt,cfg)
    assert torch.isfinite(loss),parts
    (128*loss).backward()
    for name in ['core.text_model.model.embeddings.word_embeddings.weight','core.Router.l1.weight',
                 'core.encoder_c.weight','core.proj1_c.weight']:
        value=dict(model.named_parameters())[name].grad
        assert value is not None and torch.isfinite(value).all() and value.abs().sum()>0,name
        checks[name+'_scaled_grad_norm']=float(value.float().norm())
    model.zero_grad(set_to_none=True); model.eval()
    with torch.inference_mode(): before=model(corrupt)['regression'].cpu()
    info=save_research_checkpoint(model,args.output/'emoe_roundtrip.pt',{'epoch':0},compact=True)
    del model,output,loss; torch.cuda.empty_cache()
    restored,payload=load_research_checkpoint(args.output/'emoe_roundtrip.pt','cuda')
    state=restored.state_dict()
    assert all(torch.equal(value,state[key].cpu()) for key,value in payload['state_dict'].items())
    with torch.inference_mode(): after=restored(corrupt)['regression'].cpu()
    replay=float((before-after).abs().max()); assert torch.allclose(before,after,atol=1e-5,rtol=1e-5),replay
    checks.update(checkpoint_state_bitwise_equal=True,checkpoint_prediction_max_delta=replay,
        checkpoint_info=info,amp_scale=128,optimizer_updates=0,test_evaluated=False,passed=True,
        loss_components=parts)
    (args.output/'checks.json').write_text(json.dumps(checks,indent=2))
    (args.output/'adapter_config.json').write_text(json.dumps(cfg,indent=2))
    print(json.dumps(checks,indent=2),flush=True)


if __name__=='__main__': main()
