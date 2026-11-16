"""Intervene only on variance router features of a fixed completion model."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'research')); sys.path.insert(0,str(ROOT/'scripts'))
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from msa.checkpoint import load_research_checkpoint
from msa.data import AlignedDataset,collate_batch
from msa.public_metrics import mosi_metrics
from msa.utils import move_to_device
from diagnose_research import apply_saved_mask


@torch.inference_mode()
def forward(model,loader,requested,replacement=None):
    outputs={k:[] for k in ('probs','regression','router','uncertainty','availability')}; cursor={'offset':0}; offset=0; hook=None
    if replacement is not None:
        def replace(module,inputs):
            route=inputs[0].clone(); start=cursor['offset']; stop=start+len(route)
            route[:,-3:]=torch.as_tensor(replacement[start:stop],device=route.device,dtype=route.dtype)
            cursor['offset']=stop
            return (route,)
        hook=model.router.register_forward_pre_hook(replace)
    try:
        for batch in loader:
            stop=offset+len(batch['id']); batch=move_to_device(batch,torch.device('cuda'))
            corrupt=apply_saved_mask(batch,requested[offset:stop]); out=model(corrupt)
            for key in outputs: outputs[key].append(out[key].cpu().numpy())
            offset=stop
    finally:
        if hook is not None: hook.remove()
    return {key:np.concatenate(rows) for key,rows in outputs.items()}


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--mask-dir',type=Path,required=True); parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(); args.output.mkdir(parents=True,exist_ok=True); torch.set_num_threads(6)
    model,checkpoint=load_research_checkpoint(args.checkpoint,'cuda'); del checkpoint
    if model.cfg.get('model_family','proposed')!='proposed': raise ValueError('Variance intervention requires the completion architecture')
    if not model.cfg.get('route_uncertainty',True): raise ValueError('Diagnostic requires a model trained with variance routing')
    dataset=model.cfg.get('dataset','mosi'); publication=model.cfg.get('protocol_id')=='publication_v1'
    model_id=model.cfg.get('model_id',model.cfg.get('ablation','A0'))
    ds=AlignedDataset(ROOT/f'data/public/{dataset}/aligned_50.pkl','valid'); loader=DataLoader(ds,batch_size=16,shuffle=False,collate_fn=collate_batch)
    protocol=json.loads((args.mask_dir/'protocol.json').read_text()); pack=np.load(args.mask_dir/'fixed_masks.npz',allow_pickle=False)
    ids=[ds[i]['id'] for i in range(len(ds))]
    if pack['ids'].tolist()!=ids: raise RuntimeError('Mask ID/order mismatch')
    ycls=np.asarray(ds.d['classification_labels']).reshape(-1); yreg=np.asarray(ds.d['regression_labels']).reshape(-1)
    summaries=[]; predictions=[]
    for index,spec in enumerate(protocol['conditions']):
        if spec['pattern'] not in ('T','AV','TAV') or not np.isclose(spec['rate'],.5): continue
        requested=pack['requested_missing'][index]
        baseline=forward(model,loader,requested)
        identity=forward(model,loader,requested,baseline['uncertainty'])
        identity_error=float(np.max(np.abs(identity['regression']-baseline['regression'])))
        if identity_error>1e-5: raise RuntimeError('Identity router intervention changed predictions unexpectedly')
        generator=np.random.default_rng(int(hashlib.sha256(spec['condition_id'].encode()).hexdigest()[:8],16)+protocol['mask_seed'])
        permutation=generator.permutation(len(ds))
        # Preserve coarse observed-fraction strata to reduce confounding between
        # variance and availability. Singleton strata correctly remain unchanged.
        strata=np.floor(baseline['availability']*10+1e-6).astype(int)
        stratified=np.arange(len(ds))
        for group in np.unique(strata,axis=0):
            positions=np.flatnonzero(np.all(strata==group,axis=1)); stratified[positions]=generator.permutation(positions)
        interventions={'original':None,'zero':np.zeros_like(baseline['uncertainty']),
                       'unit_missing_indicator':(baseline['uncertainty']>0).astype(np.float32),
                       'within_condition_shuffle':baseline['uncertainty'][permutation],
                       'within_availability_bin_shuffle':baseline['uncertainty'][stratified],
                       'condition_mean':np.broadcast_to(baseline['uncertainty'].mean(0),baseline['uncertainty'].shape).copy()}
        base_pred=np.where(baseline['regression']<0,0,np.where(baseline['regression']>0,2,1)) if publication else baseline['probs'].argmax(1)
        for mode,replacement in interventions.items():
            out=baseline if replacement is None else forward(model,loader,requested,replacement)
            pred=np.where(out['regression']<0,0,np.where(out['regression']>0,2,1)) if publication else out['probs'].argmax(1)
            metrics=mosi_metrics(ycls,pred,yreg,out['regression'])
            summaries.append({**spec,'intervention':mode,'seed':model.cfg['seed'],'n':len(ds),
                'model_id':model_id,'dataset':dataset,'decision_rule':'regression_sign' if publication else 'joint_head_argmax',
                'identity_forward_max_regression_delta':identity_error,
                'mean_abs_variance_feature_change':0. if replacement is None else float(np.abs(replacement-baseline['uncertainty']).mean()),
                'mean_abs_router_weight_change':float(np.abs(out['router']-baseline['router']).mean()),
                'expert_top1_changed_fraction':float((out['router'].argmax(1)!=baseline['router'].argmax(1)).mean()),
                'mean_abs_regression_change':float(np.abs(out['regression']-baseline['regression']).mean()),
                'class_changed_fraction':float((pred!=base_pred).mean()),**metrics})
            for i,sid in enumerate(ids):
                predictions.append({'condition_id':spec['condition_id'],'intervention':mode,'id':sid,
                    'true_class':int(ycls[i]),'true_regression':float(yreg[i]),'pred_class':int(pred[i]),
                    'pred_regression':float(out['regression'][i]),'p_negative':float(out['probs'][i,0]),
                    'p_neutral':float(out['probs'][i,1]),'p_positive':float(out['probs'][i,2])})
        pd.DataFrame(summaries).to_csv(args.output/'routing_interventions.csv',index=False)
        print('Router interventions completed:',spec['condition_id'],flush=True)
    pd.DataFrame(predictions).to_csv(args.output/'predictions.csv',index=False)
    result={'status':'fixed_model_routing_interventions_completed','dataset':dataset,'split':'valid',
            'seed':model.cfg['seed'],'model_id':model_id,'mask_seed':protocol['mask_seed'],'conditions':len(summaries)//len(interventions),
            'interventions':list(interventions),
            'availability_bins':'floor(10 * observed_fraction + 1e-6), three-modal joint strata; singleton strata unchanged',
            'optimizer_updates':0,'test_evaluated':False,
            'scope':'Only last three router input slots change; encoder, imputation mean, inputs, weights and labels remain fixed. One deterministic shuffle per condition, descriptive only. Not a retrained architecture ablation.'}
    (args.output/'diagnostic.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    frame=pd.DataFrame(summaries)
    summary=frame[frame.intervention!='original'].groupby('intervention')[
        ['mean_abs_router_weight_change','mean_abs_regression_change','class_changed_fraction']].mean()
    summary.to_csv(args.output/'intervention_summary.csv')
    lines=[f'# 固定{model_id}的路由方差输入诊断','',result['scope'],'',
           '三个机制 × T/AV/TAV × 50%名义缺失；每条件一份预固定shuffle，只作描述。不是重训练消融或总体因果解释。','',
           '| 干预 | 专家权重平均绝对变化 | 回归平均绝对变化 | 类别改变比例 |','| --- | ---: | ---: | ---: |']
    for name,row in summary.iterrows():
        lines.append(f"| {name} | {row.mean_abs_router_weight_change:.6f} | {row.mean_abs_regression_change:.6f} | {100*row.class_changed_fraction:.3f}% |")
    (args.output/'analysis.md').write_text('\n'.join(lines),encoding='utf-8')
    print(summary.to_string(),flush=True)


if __name__=='__main__': main()
