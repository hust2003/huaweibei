"""Audit complete matched-seed development results, including clean-relative loss."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]; sys.path[:0]=[str(ROOT/'research'),str(ROOT/'scripts')]
import numpy as np
import pandas as pd
from msa.public_metrics import mosi_metrics
from summarize_core_ablations import scopes,sha_file,METRICS


def read(path): return json.loads(path.read_text())


def collect(args):
    entries={}
    for stage in args.evaluation_stage:
        for key,value in read(stage/'evaluations.json').items():
            model,seed=key.rsplit('_',1)
            if model not in args.models: continue
            if key in entries and entries[key]!=value: raise RuntimeError('Ambiguous evaluation selection')
            entries[key]=value
    protocol=read(args.mask_dir/'protocol.json'); mask_hash=sha_file(args.mask_dir/'fixed_masks.npz')
    with np.load(args.mask_dir/'fixed_masks.npz',allow_pickle=False) as handle: ids=handle['ids'].tolist()
    expected=[c['condition_id'] for c in protocol['conditions']]
    all_frames=[]; registry=[]; traces={}; labels=None; recompute_max=0.; protocol_hashes=set()
    for model in args.models:
        for seed in [1111,1112,1113]:
            key=f'{model}_{seed}'; entry=entries.get(key)
            if not entry or entry['status']!='succeeded': raise RuntimeError(f'Incomplete matched evaluation: {key}')
            folder=Path(entry['run_dir']); evaluation=read(folder/'evaluation.json')
            checkpoint=Path(evaluation['checkpoint']['path']); training=checkpoint.parent.parent
            cfg=read(training/'config.json'); metrics=read(training/'metrics.json')
            if cfg['protocol_id']!='publication_v1' or cfg['dataset']!=protocol['dataset'] or metrics['test_evaluated']:
                raise RuntimeError('Unexpected dataset/protocol/test use')
            protocol_hashes.add(cfg['protocol_sha256'])
            if evaluation['fixed_masks']['sha256']!=mask_hash or sha_file(checkpoint)!=evaluation['checkpoint']['sha256']:
                raise RuntimeError('Fixed masks or selected checkpoint changed')
            summary=pd.read_csv(folder/'missingness_summary.csv'); predictions=pd.read_csv(folder/'predictions.csv')
            if summary.condition_id.tolist()!=expected or len(predictions)!=len(ids)*len(expected):
                raise RuntimeError('Incomplete condition/prediction grid')
            if predictions.duplicated(['condition_id','id']).any(): raise RuntimeError('Duplicate predictions')
            for condition,frame in predictions.groupby('condition_id',sort=False):
                if frame.id.tolist()!=ids: raise RuntimeError('Validation sample order differs')
                current=frame[['id','true_class','true_regression']].reset_index(drop=True)
                if labels is None: labels=current
                elif not current.equals(labels): raise RuntimeError('Validation labels differ')
                values=mosi_metrics(frame.true_class,frame.pred_class,frame.true_regression,frame.pred_regression)
                row=summary.set_index('condition_id').loc[condition]
                error=max(abs(float(row[m])-values[m]) for m in METRICS)
                recompute_max=max(recompute_max,error)
                if error>1e-10: raise RuntimeError(f'Metric mismatch: {key}/{condition}')
            all_frames.append(summary); traces[key]=training/'mask_trace'
            params=read(training/'parameters.json')
            registry.append({'model_id':model,'seed':seed,'best_epoch':metrics['best_epoch'],
                'epochs_completed':metrics['epochs_completed'],'parameters':params['total'],
                'text_lr':cfg['text_lr'],'other_lr':cfg['lr'],'task_objective':cfg['task_objective'],
                'external_adapter':cfg.get('external_adapter_label','self_implemented_reference'),
                'training_run':str(training),'evaluation_run':str(folder),'checkpoint':str(checkpoint),
                'checkpoint_sha256':evaluation['checkpoint']['sha256'],'skipped_amp_updates':metrics['skipped_updates']})
            print(f'Audited {key}: {len(expected)} conditions x {len(ids)} samples',flush=True)
    if len(protocol_hashes)!=1: raise RuntimeError('Base common protocol file changed between runs')
    common_epochs=min(len(list(path.glob('epoch_*.npz'))) for path in traces.values())
    if common_epochs<1: raise RuntimeError('Missing actual training masks')
    for epoch in range(1,common_epochs+1):
        reference=None
        for key,path in traces.items():
            with np.load(path/f'epoch_{epoch:02d}.npz',allow_pickle=False) as archive:
                current=(archive['ids'].copy(),archive['requested_missing_packed'].copy())
            if reference is None: reference=current
            elif not all(np.array_equal(x,y) for x,y in zip(reference,current)):
                raise RuntimeError(f'Actual training mask replay differs: {key}/epoch{epoch}')
    audit={'dataset':protocol['dataset'],'models_checked':len(registry),'validation_samples':len(ids),'conditions':len(expected),
        'prediction_rows_recomputed':len(registry)*len(ids)*len(expected),'max_metric_error':recompute_max,
        'mask_sha256':mask_hash,'common_protocol_sha256':next(iter(protocol_hashes)),
        'actual_training_mask_common_epochs_checked':common_epochs,
        'actual_training_mask_ids_and_bits_identical_across_all_runs':True,'test_evaluated':False}
    return pd.concat(all_frames,ignore_index=True),pd.DataFrame(registry),audit


def aggregate(frame,comparisons):
    rows=[]
    for (model,seed),group in frame.groupby(['model_id','seed']):
        clean=group[group.condition_id=='clean'].iloc[0]
        for scope,mask in scopes(group).items():
            selected=group[mask]
            row={'model_id':model,'seed':seed,'scope':scope,'conditions':len(selected)}
            for metric in METRICS:
                row[metric]=float(selected[metric].mean())
                row[metric+'_minus_clean']=row[metric]-float(clean[metric])
            rows.append(row)
    per_seed=pd.DataFrame(rows); measures=[*METRICS,*[m+'_minus_clean' for m in METRICS]]
    means=per_seed.groupby(['model_id','scope'])[measures].agg(['mean','std']).reset_index()
    means.columns=['_'.join(x).rstrip('_') for x in means.columns]
    differences=[]
    for comparison in comparisons:
        left,right=comparison.split(':')
        a=per_seed[per_seed.model_id==left].set_index(['seed','scope'])
        b=per_seed[per_seed.model_id==right].set_index(['seed','scope'])
        if len(a)!=len(b) or a.empty: raise RuntimeError('Missing comparison member')
        for (seed,scope),row in a.iterrows():
            differences.append({'comparison':left+'−'+right,'seed':seed,'scope':scope,
                                **{m:float(row[m]-b.loc[(seed,scope),m]) for m in measures}})
    paired=pd.DataFrame(differences)
    return per_seed,means,paired


def plots(frame,models,output,dataset):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'svg.fonttype':'none','pdf.fonttype':42})
    fig,axes=plt.subplots(2,3,figsize=(11.5,6.5),sharex=True)
    mechanisms=['single_block','multi_block','random_positions']
    for column,mechanism in enumerate(mechanisms):
        for model in models:
            part=frame[(frame.model_id==model)&(frame.mechanism==mechanism)]
            for row,metric,scale in [(0,'acc2_excluding_zero',100),(1,'mae',1)]:
                data=part.groupby(['seed','rate'])[metric].mean().groupby('rate').agg(['mean','std'])
                x=data.index.to_numpy(); mean=scale*data['mean']; sd=scale*data['std']
                line=axes[row,column].plot(x,mean,marker='o',markersize=3,label=model)[0]
                axes[row,column].fill_between(x,mean-sd,mean+sd,color=line.get_color(),alpha=.12)
                axes[row,column].grid(alpha=.2)
        axes[0,column].set_title(mechanism); axes[1,column].set_xlabel('Requested missing fraction')
    axes[0,0].set_ylabel('Nonzero Acc-2 (%)'); axes[1,0].set_ylabel('MAE')
    axes[0,-1].legend(fontsize=8)
    fig.suptitle(f'{dataset.upper()} validation development: 3 training seeds; mean across 7 patterns')
    fig.tight_layout()
    for ext in ['png','svg','pdf']: fig.savefig(output/f'validation_robustness.{ext}',dpi=250)
    plt.close(fig)


def report(output,means,paired,audit,registry):
    lines=[f"# 共同骨干{audit['dataset'].upper()}验证比较（开发阶段）",'',
        '全部为valid开发结果，未评估test。每项3个训练seed，误差为样本标准差；相同mask跨模型复用，重复条件不作为独立训练。',
        '', '| 范围 | 模型 | Nonzero Acc-2 (%) | MAE | Pearson |', '| --- | --- | ---: | ---: | ---: |']
    for scope in ['clean','corrupt_macro_126','TAV_50_three_mechanisms','single_block_TAV_50']:
        for _,row in means[means.scope==scope].iterrows():
            lines.append(f"| {scope} | {row.model_id} | {100*row.acc2_excluding_zero_mean:.3f} ± {100*row.acc2_excluding_zero_std:.3f} | {row.mae_mean:.4f} ± {row.mae_std:.4f} | {row.pearson_mean:.4f} ± {row.pearson_std:.4f} |")
    lines+=['','## 配对差值及相对clean退化','',
        '左减右。高值指标正差更好、MAE负差更好。额外抗缺失=扰动差−clean差，用于区分总体预测差异与缺失特有变化。',
        '', '| 对照 | 扰动Acc-2差(pp) | 额外抗缺失Acc-2差(pp) | 扰动MAE差 |', '| --- | ---: | ---: | ---: |']
    if not paired.empty:
        for name,group in paired[paired.scope=='corrupt_macro_126'].groupby('comparison'):
            a=100*group.acc2_excluding_zero; b=100*group.acc2_excluding_zero_minus_clean; c=group.mae
            lines.append(f'| {name} | {a.mean():.3f} ± {a.std():.3f} | {b.mean():.3f} ± {b.std():.3f} | {c.mean():.4f} ± {c.std():.4f} |')
    lines+=['','## 完整性与解释范围','',
        f"重算{audit['prediction_rows_recomputed']:,}行预测，指标最大差异{audit['max_metric_error']:.3g}；核对所有选中checkpoint和评价mask哈希。共同训练的前{audit['actual_training_mask_common_epochs_checked']}轮，全部模型/seed逐ID实际请求mask逐bit相同。",'',
        '每个方法的学习率、参数量、适配说明和来源见model_registry.csv；相同输入/缺失/选择预算不代表架构与原生辅助损失被强制相同。外部方法属于明确登记的共同协议适配，不能把其结果称为原论文数字复现。', '',
        '三seed的差异方向、MAE/Acc-2权衡以及困难模式均需共同判断。此表未完成跨数据集、正式test、调参预算与效率证据，不作为最终主表或SOTA宣称。','',
        '![同掩码验证曲线](validation_robustness.png)','',
        '原始汇总：[各seed范围](scope_by_seed.csv)、[全部条件](all_conditions.csv)、[配对差值](paired_by_seed.csv)、[注册表](model_registry.csv)、[审计](integrity.json)。','']
    (output/'development_comparison.md').write_text('\n'.join(lines),encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation-stage',type=Path,action='append',required=True)
    parser.add_argument('--mask-dir',type=Path,required=True)
    parser.add_argument('--models',nargs='+',required=True)
    parser.add_argument('--comparisons',nargs='*',default=[])
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(); args.output.mkdir(parents=True,exist_ok=True)
    frame,registry,audit=collect(args); per_seed,means,paired=aggregate(frame,args.comparisons)
    for name,data in [('all_conditions',frame),('model_registry',registry),('scope_by_seed',per_seed),('scope_mean_std',means),('paired_by_seed',paired)]:
        data.to_csv(args.output/f'{name}.csv',index=False)
    (args.output/'integrity.json').write_text(json.dumps(audit,indent=2))
    plots(frame,args.models,args.output,audit['dataset']); report(args.output,means,paired,audit,registry)
    print(means[means.scope.isin(['clean','corrupt_macro_126'])][['model_id','scope','mae_mean','mae_std','acc2_excluding_zero_mean','acc2_excluding_zero_std']].to_string(index=False),flush=True)


if __name__=='__main__': main()
