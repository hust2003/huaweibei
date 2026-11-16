"""Semantic controls: context-MSE and context-NLL differ only in intended factors."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'research'))
import torch
from msa.ablations import configure_ablation
from msa.factory import build_model


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(); args.output.mkdir(parents=True,exist_ok=True); torch.set_num_threads(3)
    cfg=dict(text_backend='token_embedding',token_embedding_dim=16,token_vocab_size=30522,
        d_model=16,nhead=4,modality_layers=1,fusion_layers=1,dropout=.2,audio_dim=5,vision_dim=20,max_len=8,
        context_completion=True,context_information='observed')
    models={}
    for name,ablation in [('B2','A2'),('B3','A3')]:
        torch.manual_seed(7); models[name]=build_model(configure_ablation(cfg,ablation)).eval()
    a=models['B2'].state_dict(); b=models['B3'].state_dict()
    assert a.keys()==b.keys() and all(torch.equal(a[k],b[k]) for k in a)
    torch.manual_seed(9); ids=torch.randint(103,200,(3,8)); ids[:,0]=101; ids[:,-1]=102
    content=torch.ones(3,8,dtype=torch.bool); content[:,[0,7]]=False
    observed=content.clone(); observed[:,2:5]=False; ids[:,2:5]=100
    batch={'text_bert':torch.stack([ids,torch.ones_like(ids),torch.zeros_like(ids)],1),
        'audio':torch.randn(3,8,5),'vision':torch.randn(3,8,20),'content_mask':content,
        **{f'obs_{m}':observed for m in ('text','audio','vision')}}
    batch['audio'][~observed]=0; batch['vision'][~observed]=0
    outputs={name:model(batch) for name,model in models.items()}
    assert torch.equal(outputs['B2']['regression'],outputs['B3']['regression'])
    for name,out in outputs.items(): assert torch.count_nonzero(out['router_uncertainty'])==0
    for m in ('text','audio','vision'):
        lv=outputs['B2']['impute_logvar'][m]
        assert not lv.requires_grad and torch.count_nonzero(lv)==0
        assert outputs['B3']['impute_logvar'][m].requires_grad
    loss=sum((out-torch.randn_like(out)).square()[~observed&content].mean() for out in outputs['B2']['imputed'].values())
    loss.backward(); gradients={}
    for name in ['imp_t','imp_a','imp_v']:
        grad=getattr(models['B2'],name).net[3].weight.grad
        assert torch.count_nonzero(grad[16:])==0 and grad[:16].abs().sum()>0
        gradients[name]=float(grad[:16].norm())
    assert models['B2'].context_attention.in_proj_weight.grad.abs().sum()>0
    report={'passed':True,'common_shapes_and_initialization_equal':True,
        'initial_predictions_equal_without_variance_routing':True,'both_router_variance_inputs_zero':True,
        'MSE_logvar_constant_and_variance_rows_zero_gradient':True,'MSE_context_gradient_nonzero':True,
        'mean_output_gradient_norms':gradients,'optimizer_updates':0,'test_evaluated':False}
    (args.output/'checks.json').write_text(json.dumps(report,indent=2)); print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__': main()
