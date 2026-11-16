"""Test the exploratory context condition without claiming improved accuracy."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]; sys.path[:0]=[str(ROOT/'research'),str(ROOT/'scripts')]
import torch
from msa.ablations import configure_ablation
from msa.data import AlignedDataset,collate_batch
from msa.factory import build_model
from msa.checkpoint import save_research_checkpoint,load_research_checkpoint
from msa.missing import apply_fixed_missing
from msa.utils import move_to_device
from train_publication import paired_objective


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(); args.output.mkdir(parents=True,exist_ok=True); torch.set_num_threads(4)
    cfg=json.loads((ROOT/'research/configs/publication_v1.json').read_text())
    tiny=configure_ablation(dict(cfg,text_backend='token_embedding',token_embedding_dim=16,token_vocab_size=30522,
        d_model=16,nhead=4,modality_layers=1,fusion_layers=1,audio_dim=5,vision_dim=20,max_len=8),'A0')
    torch.manual_seed(7); base=build_model(tiny).eval()
    torch.manual_seed(7); context=build_model(dict(tiny,context_completion=True,context_information='observed')).eval()
    torch.manual_seed(7); zero=build_model(dict(tiny,context_completion=True,context_information='zero_control')).eval()
    for key,value in base.state_dict().items(): assert torch.equal(value,context.state_dict()[key]),key
    for key,value in context.state_dict().items(): assert torch.equal(value,zero.state_dict()[key]),key
    torch.manual_seed(9); hidden=[torch.randn(4,8,16) for _ in range(3)]
    masks=[torch.ones(4,8,dtype=torch.bool) for _ in range(3)]
    for mask in masks: mask[:,2:5]=False
    original=base._impute(*hidden,*masks)
    prediction=context._impute(*hidden,*masks); control=zero._impute(*hidden,*masks)
    for m in ('text','audio','vision'):
        assert torch.equal(original[1][m],control[1][m]) and torch.equal(original[2][m],control[2][m])
    changed=[x.clone() for x in hidden]
    for x,mask in zip(changed,masks): x[~mask]=100*torch.randn_like(x[~mask])
    hidden_change=context._impute(*changed,*masks)
    for m in ('text','audio','vision'):
        assert torch.equal(prediction[1][m],hidden_change[1][m]) and torch.equal(prediction[2][m],hidden_change[2][m])
    for completed,raw,mask in zip(prediction[0],hidden,masks): assert torch.equal(completed[mask],raw[mask])
    variance={m:float(prediction[2][m][:,2:5].mean(-1).var().detach()) for m in ('text','audio','vision')}
    original_variance={m:float(original[2][m][:,2:5].mean(-1).var().detach()) for m in ('text','audio','vision')}
    assert all(v>0 for v in variance.values())
    constant={m:torch.equal(original[2][m][:,2:5],original[2][m][0,2].expand_as(original[2][m][:,2:5]))
              for m in ('text','audio','vision')}
    assert all(constant.values())
    none=[torch.zeros_like(m) for m in masks]
    empty=context._impute(*hidden,*none)
    for m in ('text','audio','vision'): assert torch.isfinite(empty[1][m]).all() and torch.isfinite(empty[2][m]).all()
    checks={'common_initialization_bitwise_equal':True,'zero_context_matches_pointwise_imputer_exactly':True,
        'imputer_ignores_unobserved_latent_values':True,'observed_latents_retained_exactly':True,
        'context_logvar_variability_inside_synchronous_holes':variance,
        'pointwise_logvar_variability_same_holes':original_variance,
        'pointwise_logvars_exactly_constant':constant,
        'variance_note':'Floating variance reduction can return tiny nonzero values even for bitwise constant inputs; constancy is checked directly.',
        'all_missing_finite':True}
    del base,context,zero,original,prediction,control,hidden_change,empty
    cfg=configure_ablation(dict(cfg,audio_dim=5,vision_dim=20,max_len=50,model_family='proposed',model_id='B0',
                              context_completion=True,context_information='observed'),'A0')
    ds=AlignedDataset(ROOT/'data/public/mosi/aligned_50.pkl','train'); batch=collate_batch([ds[i] for i in [1,2,3]])
    corrupt=apply_fixed_missing(batch,mask_seed=7,fixed_rate=.5,fixed_pattern='TAV',synchronous_prob=1.)
    clean=move_to_device(batch,torch.device('cuda')); corrupt=move_to_device(corrupt,torch.device('cuda'))
    model=build_model(cfg).cuda().train()
    with torch.amp.autocast('cuda',dtype=torch.float16): loss,parts=paired_objective(model,clean,corrupt,cfg)
    (128*loss).backward(); norms={}
    for name in ['bert.embeddings.word_embeddings.weight','context_attention.in_proj_weight',
                 'context_to_condition.text.weight','imp_t.net.3.weight','router.4.weight']:
        value=dict(model.named_parameters())[name].grad
        assert value is not None and torch.isfinite(value).all() and value.abs().sum()>0,name
        norms[name]=float(value.float().norm()/128)
    model.zero_grad(set_to_none=True); model.eval()
    with torch.inference_mode(): before=model(corrupt)['regression'].cpu()
    path=args.output/'context_roundtrip.pt'; save_research_checkpoint(model,path,{'epoch':0},compact=True)
    del model; torch.cuda.empty_cache()
    restored,payload=load_research_checkpoint(path,'cuda'); state=restored.state_dict()
    for key,value in payload['state_dict'].items(): assert torch.equal(value,state[key].cpu()),key
    with torch.inference_mode(): after=restored(corrupt)['regression'].cpu()
    replay=float((before-after).abs().max()); assert replay<1e-5,replay
    checks.update(real_BERT_amp_gradients=norms,checkpoint_state_bitwise_equal=True,
        checkpoint_prediction_max_delta=replay,optimizer_updates=0,test_evaluated=False,
        scope='Architecture semantic validation only. Nonconstant variance and nonzero gradients do not establish calibration, useful routing, or better sentiment accuracy.')
    (args.output/'checks.json').write_text(json.dumps(checks,indent=2)); print(json.dumps(checks,indent=2),flush=True)


if __name__=='__main__': main()
