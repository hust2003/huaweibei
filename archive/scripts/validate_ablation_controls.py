"""Verify paired objectives/routing and lossless compact real-BERT checkpoint recovery."""
import argparse
import json
from pathlib import Path
import sys
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'research')); sys.path.insert(0,str(ROOT/'scripts'))
import torch
import pandas as pd
from msa.ablations import configure_ablation
from msa.model import HighAccuracyMSA
from msa.missing import apply_fixed_missing
from msa.losses import consistency_imputation_loss,supervised_loss
from msa.checkpoint import load_research_checkpoint,save_research_checkpoint
from msa.data import AlignedDataset,collate_batch
from msa.utils import move_to_device
from validate_research import toy_batch


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--real-checkpoint',type=Path,required=True)
    args=parser.parse_args(); args.output.mkdir(parents=True,exist_ok=True); torch.set_num_threads(6)
    checks=[]
    def check(name,callback):
        try:
            detail=callback(); checks.append({'check':name,'passed':True,'detail':detail})
            print('PASS',name,flush=True)
        except Exception:
            checks.append({'check':name,'passed':False,'error':traceback.format_exc()}); print(checks[-1]['error'],flush=True)
    def require(value):
        assert bool(value)
    cfg={'text_backend':'token_embedding','token_embedding_dim':32,'d_model':16,'nhead':4,
         'modality_layers':1,'fusion_layers':1,'max_len':8,'dropout':0.,'w_consistency':0.,'w_impute':1.}
    models={}
    for variant in ('A0','A2','A3'):
        torch.manual_seed(1111); models[variant]=HighAccuracyMSA(configure_ablation(cfg,variant)).eval()
    original=models['A0'].state_dict()
    check('identical_parameter_shapes_values_and_initial_rng_across_variants',lambda:require(all(
        set(m.state_dict())==set(original) and all(torch.equal(v,m.state_dict()[k]) for k,v in original.items())
        for m in models.values())))
    batch=toy_batch(); corrupt=apply_fixed_missing(batch,mask_seed=20261115,fixed_pattern='TAV',fixed_rate=.5)
    outputs={v:m(corrupt) for v,m in models.items()}
    check('A2_A3_same_mean_and_predictions_at_shared_initialization',lambda:require(
        torch.equal(outputs['A2']['probs'],outputs['A3']['probs']) and all(
        torch.equal(outputs['A2']['imputed'][m],outputs['A3']['imputed'][m]) for m in ('text','audio','vision'))))
    check('only_A0_passes_variance_to_router',lambda:require(
        torch.equal(outputs['A0']['router_uncertainty'],outputs['A0']['uncertainty']) and all(
        torch.count_nonzero(outputs[v]['router_uncertainty'])==0 for v in ('A2','A3'))))
    check('A2_logvariance_is_constant_and_has_no_autograd_path',lambda:require(all(
        not lv.requires_grad and torch.count_nonzero(lv)==0 for lv in outputs['A2']['impute_logvar'].values())))
    clean=models['A2'](batch)
    nll_out={**outputs['A3'],'impute_logvar':{m:torch.zeros_like(v) for m,v in outputs['A3']['impute_logvar'].items()}}
    lm,_=consistency_imputation_loss(clean,outputs['A2'],corrupt,models['A2'].cfg)
    ln,_=consistency_imputation_loss(clean,nll_out,corrupt,models['A3'].cfg)
    check('unit_variance_NLL_equals_half_MSE_control',lambda:require(torch.allclose(lm,ln,atol=1e-7,rtol=0)))
    for variant in ('A2','A3'):
        model=models[variant]; model.zero_grad(set_to_none=True)
        clean=model(batch); damaged=model(corrupt)
        loss,_=consistency_imputation_loss(clean,damaged,corrupt,model.cfg); loss.backward()
        norms={name:float(getattr(model,name).net[-1].weight.grad[model.d:].abs().sum()) for name in ('imp_t','imp_a','imp_v')}
        check(variant+'_variance_output_gradients_match_objective',lambda v=variant,n=norms:require(
            all(x==0 for x in n.values()) if v=='A2' else all(x>0 for x in n.values())))

    def real_check():
        model,payload=load_research_checkpoint(args.real_checkpoint,'cuda')
        ds=AlignedDataset(ROOT/'data/public/mosi/aligned_50.pkl','valid')
        real_batch=move_to_device(collate_batch([ds[i] for i in range(8)]),torch.device('cuda'))
        with torch.inference_mode(): before=model(real_batch)
        target=args.output/'checkpoints/compact_roundtrip.pt'
        info=save_research_checkpoint(model,target,{'epoch':payload['epoch'],'metrics':payload['metrics']},compact=True)
        del model; torch.cuda.empty_cache()
        restored,compact=load_research_checkpoint(target,'cuda')
        identical=all(torch.equal(value.cpu(),payload['state_dict'][name]) for name,value in restored.state_dict().items())
        require(identical)
        with torch.inference_mode(): after=restored(real_batch)
        del compact,payload
        maximum=max(float((before[key]-after[key]).abs().max()) for key in ('probs','regression'))
        require(maximum<=1e-5)
        require(torch.equal(before['probs'].argmax(-1),after['probs'].argmax(-1)))
        pd.DataFrame({'id':real_batch['id'],'before_regression':before['regression'].cpu().numpy(),
                      'after_regression':after['regression'].cpu().numpy()}).to_csv(args.output/'roundtrip_predictions.csv',index=False)
        gradient_details={}
        restored.bert.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        damaged=apply_fixed_missing(real_batch,mask_seed=20261115,fixed_pattern='TAV',fixed_rate=.5)
        base_cfg=dict(restored.cfg)
        for variant in ('A2','A3'):
            restored.cfg=configure_ablation(base_cfg,variant); restored.train(); restored.zero_grad(set_to_none=True)
            oc=restored(real_batch); om=restored(damaged)
            clean_loss,_=supervised_loss(oc,real_batch,restored.cfg); corrupt_loss,_=supervised_loss(om,real_batch,restored.cfg)
            auxiliary,_=consistency_imputation_loss(oc,om,damaged,restored.cfg)
            loss=.35*clean_loss+corrupt_loss+auxiliary; loss.backward()
            frozen=[p for p in restored.bert.parameters() if not p.requires_grad]
            upper=[sum(float(p.grad.abs().sum()) for p in layer.parameters() if p.grad is not None)
                   for layer in restored.bert.encoder.layer[12:]]
            variance=[float(getattr(restored,name).net[-1].weight.grad[restored.d:].abs().sum()) for name in ('imp_t','imp_a','imp_v')]
            require(all(p.grad is None for p in frozen) and all(x>0 for x in upper))
            require(all(x==0 for x in variance) if variant=='A2' else all(x>0 for x in variance))
            gradient_details[variant]={'loss':float(loss.detach()),'frozen_no_grad':True,
                                       'upper_layer_gradient_l1':upper,'variance_gradient_l1':variance}
            del oc,om,loss,clean_loss,corrupt_loss,auxiliary
        return {'state_tensors_bitwise_identical':identical,'roundtrip_max_prediction_delta':maximum,
                'prediction_numeric_tolerance':1e-5,'predicted_classes_identical':True,
                'checkpoint':info,'real_bert_gradient_checks':gradient_details,
                'scope':'Engineering checks on an existing public A0 model; zero optimizer updates, not formal ablation training.'}
    check('real_BERT_compact_roundtrip_and_A2_A3_gradients',real_check)
    result={'status':'passed' if all(row['passed'] for row in checks) else 'failed','checks':checks}
    (args.output/'checks.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    if result['status']!='passed': raise SystemExit('Ablation controls failed')


if __name__=='__main__': main()
