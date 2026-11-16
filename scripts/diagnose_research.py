"""Fixed-mask validation diagnostics for robustness, uncertainty and dense routing."""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'research'))
import numpy as np
import pandas as pd
from scipy.stats import norm,spearmanr
import torch
from torch.utils.data import DataLoader
from msa.data import AlignedDataset,collate_batch
from msa.model import HighAccuracyMSA
from msa.public_metrics import mosi_metrics
from msa.utils import move_to_device
from msa.checkpoint import load_research_checkpoint

MODALITIES=['text','audio','vision']


def apply_saved_mask(batch,requested):
    out={k:v.clone() if torch.is_tensor(v) else v for k,v in batch.items()}
    for mi,m in enumerate(MODALITIES):
        mask=torch.from_numpy(requested[:,mi]).to(batch['content_mask'].device)
        if (mask & ~out['content_mask']).any(): raise RuntimeError('Saved mask includes non-content positions')
        out[f'synthetic_missing_{m}']=mask & out[f'original_obs_{m}'] & out['content_mask']
        out[f'obs_{m}'] &= ~mask
        if m=='text':
            out['text_bert'][:,0][mask]=100
            if 'text' in out: out['text'][mask]=0
        else: out[m][mask]=0
    return out


def plots(output,missing,routing,quantiles,model_label):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    folder=output/'plots'; folder.mkdir(exist_ok=True)
    clean=float(missing.loc[missing.condition_id=='clean','acc2_excluding_zero'].iloc[0])
    fig,axis=plt.subplots(figsize=(6.2,4.1))
    for mechanism,frame in missing[missing.mechanism!='none'].groupby('mechanism'):
        grouped=frame.groupby('rate').acc2_excluding_zero.mean()
        axis.plot([0,*grouped.index],[100*clean,*(100*grouped.values)],marker='o',label=mechanism)
    axis.set(xlabel='Requested missing fraction (floor rounding)',ylabel='Acc-2 excluding true zero (%)',
             title=f'MOSI valid, {model_label}; mean across 7 patterns')
    axis.legend(fontsize=8); axis.grid(alpha=.2); fig.tight_layout()
    for suffix in ('png','svg'): fig.savefig(folder/f'robustness_curve.{suffix}',dpi=170)
    plt.close(fig)
    subset=routing[(routing.mechanism=='single_block') & np.isclose(routing.rate,.5)]
    names=['T','A','V','TA','TV','AV','TAV']
    matrix=subset.set_index('pattern').loc[names,[f'weight_{name}' for name in names]].to_numpy()
    fig,axis=plt.subplots(figsize=(5.5,4.5)); shown=axis.imshow(matrix,aspect='auto',cmap='Blues')
    axis.set_xticks(range(7),names); axis.set_yticks(range(7),names)
    axis.set(xlabel='Dense expert',ylabel='Missing modalities',title=f'{model_label}: 50% single-block routing')
    for i in range(7):
        for j in range(7): axis.text(j,i,f'{matrix[i,j]:.2f}',ha='center',va='center',fontsize=8)
    fig.colorbar(shown,ax=axis,label='Mean weight'); fig.tight_layout()
    for suffix in ('png','svg'): fig.savefig(folder/f'routing_50percent.{suffix}',dpi=170)
    plt.close(fig)
    fig,axis=plt.subplots(figsize=(5.7,4.))
    for modality,frame in quantiles.groupby('modality'):
        axis.plot(frame['quantile'],frame['mse'],marker='o',label=modality)
    axis.set(xlabel='Predicted-variance quantile (pooled conditions)',ylabel='Latent reconstruction MSE',
             title='MOSI valid: descriptive uncertainty diagnostic')
    axis.legend(); axis.grid(alpha=.2); fig.tight_layout()
    for suffix in ('png','svg'): fig.savefig(folder/f'variance_quantiles.{suffix}',dpi=170)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,required=True); parser.add_argument('--mask-dir',type=Path,required=True)
    parser.add_argument('--data',type=Path,default=ROOT/'data/public/mosi/aligned_50.pkl')
    parser.add_argument('--output',type=Path,required=True); parser.add_argument('--batch-size',type=int,default=16)
    args=parser.parse_args(); args.output.mkdir(parents=True,exist_ok=True); torch.set_num_threads(6)
    model,ckpt=load_research_checkpoint(args.checkpoint,'cuda')
    cfg=dict(model.cfg); epoch=int(ckpt['epoch']); del ckpt
    if cfg.get('model_family','proposed')!='proposed': raise ValueError('Reconstruction uncertainty requires a proposed-family completion model')
    model_id=cfg.get('model_id',cfg.get('ablation','A0'))
    fixed_training_distribution=cfg.get('protocol_id')=='publication_v1'
    ds=AlignedDataset(args.data,'valid'); loader=DataLoader(ds,batch_size=args.batch_size,collate_fn=collate_batch,shuffle=False)
    protocol=json.loads((args.mask_dir/'protocol.json').read_text())
    masks=np.load(args.mask_dir/'fixed_masks.npz',allow_pickle=False)
    if masks['ids'].tolist()!=[ds[i]['id'] for i in range(len(ds))]: raise RuntimeError('Fixed mask IDs/order mismatch')
    learned_variance=cfg.get('imputation_objective','heteroscedastic_nll')!='unit_variance_mse'
    config={'model':cfg,'checkpoint_epoch':epoch,'protocol':protocol,'split':'valid',
            'uncertainty_mode':'learned_heteroscedastic_variance' if learned_variance else 'fixed_unit_variance_control',
            'nominal_curriculum_max_rate_at_selected_checkpoint':float(cfg['max_missing_rate']) if fixed_training_distribution else .2+.3*(epoch-1)/max(cfg['epochs']-1,1),
            'training_rate_policy':'fixed_distribution_from_epoch_one' if fixed_training_distribution else '40_epoch_linear_nominal_curriculum',
            'note':'Actual masking traces and rate policy define exposure. No test evaluation or retraining in this diagnostic. Concurrent GPU training means elapsed time is not a latency benchmark.'}
    (args.output/'config.json').write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding='utf-8')
    clean_targets={m:[] for m in MODALITIES}
    with torch.inference_mode():
        for batch in loader:
            out=model(move_to_device(batch,torch.device('cuda')))
            for m in MODALITIES: clean_targets[m].append(out['modal_latents'][m].cpu())
    clean_targets={m:torch.cat(values) for m,values in clean_targets.items()}
    conditions=[]; route_rows=[]; uncertainty_rows=[]; all_positions=[]; all_predictions=[]
    started=time.perf_counter()
    with torch.inference_mode():
        for condition_index,spec in enumerate(protocol['conditions']):
            prediction_rows=[]; routers=[]; uncertainties=[]; by_modality={m:[] for m in MODALITIES}; offset=0
            for batch in loader:
                stop=offset+len(batch['id']); clean=move_to_device(batch,torch.device('cuda'))
                corrupt=apply_saved_mask(clean,masks['requested_missing'][condition_index,offset:stop])
                out=model(corrupt); probabilities=out['probs'].cpu().numpy(); regressions=out['regression'].cpu().numpy()
                if not np.isfinite(probabilities).all() or not np.isfinite(regressions).all(): raise RuntimeError('Nonfinite outputs')
                routers.append(out['router'].cpu().numpy()); uncertainties.append(out['uncertainty'].cpu().numpy())
                for i,sid in enumerate(batch['id']):
                    prediction_rows.append({'condition_id':spec['condition_id'],'id':sid,
                        'true_class':int(batch['classification'][i]),'true_regression':float(batch['regression'][i]),
                        'pred_class':(0 if regressions[i]<0 else 2 if regressions[i]>0 else 1) if fixed_training_distribution else int(probabilities[i].argmax()),'pred_regression':float(regressions[i]),
                        'p_negative':float(probabilities[i,0]),'p_neutral':float(probabilities[i,1]),'p_positive':float(probabilities[i,2])})
                for m in MODALITIES:
                    mask=corrupt[f'synthetic_missing_{m}']
                    if not mask.any(): continue
                    target=clean_targets[m][offset:stop].cuda(); mu=out['imputed'][m]; lv=out['impute_logvar'][m]
                    variance=lv.exp(); difference=mu-target; squared=difference.square()
                    indices=mask.nonzero().cpu().numpy()
                    frame=pd.DataFrame({'condition_id':spec['condition_id'],'modality':m,
                                        'id':[batch['id'][i] for i,_ in indices],'position':indices[:,1],
                                        'variance':variance.mean(-1)[mask].cpu().numpy(),
                                        'mse':squared.mean(-1)[mask].cpu().numpy(),
                                        'gaussian_nll':(.5*(squared/variance+lv+math.log(2*math.pi))).mean(-1)[mask].cpu().numpy()})
                    for coverage in (.5,.8,.95):
                        z=float(norm.ppf((1+coverage)/2))
                        observed=(difference.abs()<=z*variance.sqrt()).float().mean(-1)
                        frame[f'coverage_{int(100*coverage)}']=observed[mask].cpu().numpy()
                    by_modality[m].append(frame)
                offset=stop
            predictions=pd.DataFrame(prediction_rows)
            metrics=mosi_metrics(predictions.true_class,predictions.pred_class,predictions.true_regression,predictions.pred_regression)
            conditions.append({**spec,'dataset':'mosi','split':'valid','seed':cfg['seed'],
                               'mask_seed':protocol['mask_seed'],'n':len(ds),**metrics})
            all_predictions.append(predictions)
            routing=np.concatenate(routers); uncertainty=np.concatenate(uncertainties)
            route={**spec,'mean_entropy':float(-(routing*np.log(routing.clip(1e-12))).sum(1).mean())}
            for i,name in enumerate(model.expert_names):
                route[f'weight_{name}']=float(routing[:,i].mean())
                route[f'top1_fraction_{name}']=float((routing.argmax(1)==i).mean())
            for i,m in enumerate(MODALITIES): route[f'uncertainty_{m}']=float(uncertainty[:,i].mean())
            route_rows.append(route)
            for m,frames in by_modality.items():
                if not frames: continue
                positions=pd.concat(frames,ignore_index=True); all_positions.append(positions)
                defined=positions.variance.nunique()>1 and positions.mse.nunique()>1
                correlation=float(spearmanr(positions.variance,positions.mse).statistic) if defined else float('nan')
                uncertainty_rows.append({**spec,'modality':m,'positions':len(positions),
                    'learned_variance':learned_variance,'spearman_defined':defined,
                    'constant_variance':positions.variance.nunique()==1,
                    'spearman_variance_mse':correlation,'mean_variance':float(positions.variance.mean()),
                    'mean_mse':float(positions.mse.mean()),'mean_gaussian_nll':float(positions.gaussian_nll.mean()),
                    **{f'coverage_{level}':float(positions[f'coverage_{level}'].mean()) for level in (50,80,95)}})
            # Keep usable partial tables if a later condition fails or is interrupted.
            pd.DataFrame(conditions).to_csv(args.output/'missingness_summary.csv',index=False)
            pd.DataFrame(route_rows).to_csv(args.output/'routing_summary.csv',index=False)
            pd.DataFrame(uncertainty_rows).to_csv(args.output/'uncertainty_summary.csv',index=False)
            if condition_index%10==0 or condition_index==len(protocol['conditions'])-1:
                print(f'Diagnosed {condition_index+1}/{len(protocol["conditions"])} conditions; current={spec["condition_id"]}',flush=True)
    missing=pd.DataFrame(conditions); routing=pd.DataFrame(route_rows); positions=pd.concat(all_positions,ignore_index=True)
    pd.concat(all_predictions,ignore_index=True).to_csv(args.output/'predictions.csv',index=False)
    positions.to_csv(args.output/'uncertainty_positions.csv',index=False)
    quantile_rows=[]; pooled=[]
    for modality,frame in positions.groupby('modality'):
        quantile_defined=frame.variance.nunique()>1
        bins=pd.qcut(frame.variance,5,labels=False,duplicates='drop') if quantile_defined else pd.Series(0,index=frame.index)
        for quantile,group in frame.groupby(bins):
            quantile_rows.append({'modality':modality,'quantile':int(quantile)+1,'positions':len(group),
                                  'variance':float(group.variance.mean()),'mse':float(group.mse.mean()),
                                  'quantile_defined':quantile_defined})
        correlation_defined=frame.variance.nunique()>1 and frame.mse.nunique()>1
        pooled.append({'modality':modality,'positions':len(frame),
                       'spearman_variance_mse':float(spearmanr(frame.variance,frame.mse).statistic) if correlation_defined else None,
                       'learned_variance':learned_variance,'spearman_defined':correlation_defined,
                       'coverage_95':float(frame.coverage_95.mean()),'mean_mse':float(frame.mse.mean())})
    quantiles=pd.DataFrame(quantile_rows); quantiles.to_csv(args.output/'uncertainty_quantiles.csv',index=False)
    pd.DataFrame(pooled).to_csv(args.output/'uncertainty_pooled.csv',index=False)
    plots(args.output,missing,routing,quantiles,f"{model_id} seed{cfg['seed']}")
    report={'status':'validation_diagnostics_completed','dataset':'standard_mosi','split':'valid',
            'seed':cfg['seed'],'ablation':cfg.get('ablation','A0'),'model_id':model_id,
            'protocol_id':cfg.get('protocol_id','legacy_research_development'),'learned_variance':learned_variance,
            'mask_seed':protocol['mask_seed'],'unique_samples':len(ds),
            'conditions':len(conditions),'forward_sample_evaluations':len(ds)*len(conditions),
            'checkpoint_epoch':epoch,'elapsed_seconds':time.perf_counter()-started,
            'pooled_uncertainty':pooled,'test_evaluated':False,
            'coverage_definition':'Marginal Gaussian coverage across latent dimensions, then mean over synthetic originally-observed positions',
            'correlation_scope':'Descriptive, repeated samples across conditions; no independent-observation significance claims',
            'note':'Input-perturbation diagnostics of one fixed validation-selected model, not retrained ablations or calibrated-confidence claims.'}
    (args.output/'diagnostic.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    lines=['# MOSI验证集缺失与机制诊断','',
           f"固定seed{cfg['seed']}第{epoch}轮checkpoint，{len(ds)}条valid，{len(conditions)}种条件。不是test结果或重训练式结构消融。",'',
           '## 方差与误差（跨条件描述性汇总）','','| 模态 | 位置数 | Spearman | 95%名义覆盖的实际覆盖 |',
           '| --- | ---: | ---: | ---: |']
    for row in pooled:
        correlation=f"{row['spearman_variance_mse']:.4f}" if row['spearman_defined'] else '无定义（方差恒定）'
        lines.append(f"| {row['modality']} | {row['positions']} | {correlation} | {100*row['coverage_95']:.2f}% |")
    if not learned_variance: lines+=['','本模型采用固定单位方差，仅为MSE控制；这里的覆盖率/NLL不是学习到的不确定性校准结果。']
    lines+=['','覆盖率为各latent维度的边际覆盖，非整个向量同时覆盖。跨条件重复样本的汇总相关只作描述，不作独立样本显著性检验。',
            '',f"选中checkpoint时训练采样的名义最大缺失率为{config['nominal_curriculum_max_rate_at_selected_checkpoint']:.4f}；策略为{config['training_rate_policy']}，实际率以保存的mask及统计为准。",'',
            '路由为样本级稠密七专家softmax，全部专家参与计算；本轮不作为延迟或FLOPs实测。',
            '', '![缺失曲线](plots/robustness_curve.png)','', '![路由](plots/routing_50percent.png)','',
            '![方差分组](plots/variance_quantiles.png)','']
    (args.output/'analysis.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__': main()
