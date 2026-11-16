"""Executable semantic checks for the independent mask-corrected research version."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'research'))

import numpy as np
import torch
from msa.data import infer_observed_masks, with_research_masks
from msa.missing import apply_block_missing, apply_fixed_missing
from msa.model import HighAccuracyMSA, masked_mean
from msa.losses import consistency_imputation_loss


def toy_batch():
    ids=torch.tensor([[101,120,121,100,123,102,0,0],
                      [101,130,131,132,133,102,0,0]])
    att=(ids!=0).long()
    tb=torch.stack([ids,att,torch.zeros_like(ids)],1)
    audio=torch.randn(2,8,74); vision=torch.randn(2,8,35)
    audio[0,2]=0; vision[0,1]=0; vision[1]=0
    obs=infer_observed_masks(tb.numpy(),audio.numpy(),vision.numpy(),att.numpy()>0)
    batch={'id':['toy_1','toy_2'],'text_bert':tb,'audio':audio,'vision':vision,
           'valid_mask':att.bool(),'classification':torch.tensor([0,2]),
           'regression':torch.tensor([-1.,1.])}
    batch.update({f'obs_{m}':torch.from_numpy(o) for m,o in zip(('text','audio','vision'),obs)})
    return with_research_masks(batch)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(); args.output.mkdir(parents=True,exist_ok=True)
    random.seed(1111); np.random.seed(1111); torch.manual_seed(1111); torch.set_num_threads(4)
    checks=[]

    def check(name,callback):
        try:
            callback()
            checks.append({'check':name,'passed':True})
            print(f'PASS {name}',flush=True)
        except Exception:
            checks.append({'check':name,'passed':False,'traceback':traceback.format_exc()})
            print(checks[-1]['traceback'],flush=True)

    def require(value):
        assert bool(value)

    batch=toy_batch()
    check('attention_content_and_natural_observations',lambda:require(
        (batch['attention_mask'].sum(1)==6).all() and (batch['content_mask'].sum(1)==4).all()
        and not batch['obs_text'][0,3] and not batch['obs_audio'][0,2]
        and not batch['obs_vision'][1].any()))
    zero=apply_block_missing(batch,fixed_pattern='TAV',fixed_rate=0)
    check('zero_rate_preserves_every_original_tensor',lambda:require(all(
        torch.equal(value,zero[key]) for key,value in batch.items() if torch.is_tensor(value))))
    complete=apply_block_missing(batch,fixed_pattern='TAV',fixed_rate=1)
    check('synthetic_targets_are_original_observed_content_only',lambda:require(all(
        torch.equal(complete[f'synthetic_missing_{m}'],batch[f'original_obs_{m}']) and
        torch.equal(complete[f'requested_missing_{m}'],batch['content_mask']) and
        not complete[f'obs_{m}'].any() for m in ('text','audio','vision'))))
    check('special_tokens_padding_and_attention_are_preserved',lambda:require(
        torch.equal(batch['text_bert'][:,1:],complete['text_bert'][:,1:]) and
        torch.equal(batch['text_bert'][:,0][~batch['content_mask']],
                    complete['text_bert'][:,0][~batch['content_mask']])) )
    fractional=apply_block_missing(batch,fixed_pattern='TAV',fixed_rate=.49,fixed_position='begin')
    check('floor_rounding_and_realized_rate_accounting',lambda:require(
        torch.equal(fractional['requested_missing_text'].sum(1),torch.ones(2,dtype=torch.long)) and
        torch.allclose(fractional['requested_rate_text'],torch.full((2,),.25)) and
        fractional['new_missing_rate_vision'][1]==0 and fractional['final_missing_rate_vision'][1]==1))
    settings=dict(mask_seed=20261115,fixed_pattern='TAV',fixed_rate=.5)
    state=random.getstate(); fixed=apply_fixed_missing(batch,**settings)
    reversed_batch={k:v.flip(0) if torch.is_tensor(v) else v[::-1] if isinstance(v,list) else v
                    for k,v in batch.items()}
    reversed_fixed=apply_fixed_missing(reversed_batch,**settings)
    singles=[apply_fixed_missing({k:v[i:i+1] if torch.is_tensor(v) or isinstance(v,list) else v
                                for k,v in batch.items()},**settings) for i in range(2)]
    check('fixed_masks_ignore_batch_order_and_batch_size',lambda:require(all(
        torch.equal(fixed[f'requested_missing_{m}'],reversed_fixed[f'requested_missing_{m}'].flip(0)) and
        torch.equal(fixed[f'requested_missing_{m}'],torch.cat([r[f'requested_missing_{m}'] for r in singles]))
        for m in ('text','audio','vision')) and random.getstate()==state))

    cfg={'text_backend':'token_embedding','token_embedding_dim':32,'d_model':16,
         'nhead':4,'modality_layers':1,'fusion_layers':1,'max_len':8,'dropout':0.,
         'w_consistency':.25,'w_impute':.3}
    model=HighAccuracyMSA(cfg).eval()
    clean=model(batch); corrupt=model(fixed)
    check('observed_latents_are_preserved_exactly',lambda:require(all(
        torch.equal(corrupt['modal_latents'][m][fixed[f'obs_{m}']],
                    corrupt['completed_latents'][m][fixed[f'obs_{m}']])
        for m in ('text','audio','vision'))))
    altered={k:v.clone() if torch.is_tensor(v) else v for k,v in batch.items()}
    for key in ('audio','vision'):
        altered[key][~batch['content_mask']]=1e4
    check('noncontent_features_do_not_affect_predictions',lambda:require(
        torch.allclose(clean['probs'],model(altered)['probs'],atol=1e-6,rtol=0)))
    check('masked_pooling_excludes_specials_and_padding',lambda:require(
        torch.equal(masked_mean(torch.arange(16.).view(2,8,1),batch['content_mask']).flatten(),
                    torch.tensor([2.5,10.5]))))
    check('natural_missingness_contributes_to_routing_uncertainty',lambda:require(
        clean['uncertainty'][1,2]>0 and clean['uncertainty'][1,0]==0 and clean['uncertainty'][1,1]==0))
    all_missing=model(complete)
    no_content={k:v.clone() if torch.is_tensor(v) else v for k,v in complete.items()}
    no_content['content_mask'].zero_(); no_content['valid_mask'].zero_()
    check('all_modalities_missing_and_empty_content_stay_finite',lambda:require(
        torch.isfinite(all_missing['probs']).all() and torch.isfinite(model(no_content)['probs']).all()))
    check('logvariance_is_clamped',lambda:require(all(
        ((v>=-6)&(v<=4)).all() for v in corrupt['impute_logvar'].values())))
    loss,parts=consistency_imputation_loss(clean,corrupt,fixed,cfg)
    targets=[clean['logits'],clean['regression'],clean['embedding'],*clean['modal_latents'].values()]
    grads=torch.autograd.grad(loss,targets,allow_unused=True,retain_graph=True)
    check('clean_consistency_and_reconstruction_targets_stop_gradient',lambda:require(all(g is None for g in grads)))
    for v in corrupt['impute_logvar'].values(): v.retain_grad()
    loss.backward()
    supervised_modalities=[m for m in ('text','audio','vision') if fixed[f'synthetic_missing_{m}'].any()]
    check('variance_branches_receive_finite_nonzero_gradients',lambda:require(all(
        corrupt['impute_logvar'][m].grad is not None and torch.isfinite(corrupt['impute_logvar'][m].grad).all()
        and corrupt['impute_logvar'][m].grad.abs().sum()>0 for m in supervised_modalities)))
    invalid_targets={k:v.clone() if torch.is_tensor(v) else v for k,v in fixed.items()}
    for m in ('text','audio','vision'):
        invalid_targets[f'original_obs_{m}'].zero_(); invalid_targets[f'synthetic_missing_{m}'].fill_(True)
    _,invalid_parts=consistency_imputation_loss(clean,corrupt,invalid_targets,cfg)
    check('loss_defensively_rejects_natural_missing_targets',lambda:require(invalid_parts['impute']==0))

    torch.save({'clean':batch,'corrupt':fixed},args.output/'constructed_examples.pt')
    result={'status':'passed' if all(c['passed'] for c in checks) else 'failed',
            'checks':checks,'n_checks':len(checks),'passed':sum(c['passed'] for c in checks),
            'scope':'Constructed semantic checks with token embeddings; not a benchmark result or full BERT gradient test.'}
    (args.output/'checks.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    (args.output/'config.json').write_text(json.dumps(cfg,indent=2),encoding='utf-8')
    return 0 if result['status']=='passed' else 1


if __name__=='__main__':
    raise SystemExit(main())
