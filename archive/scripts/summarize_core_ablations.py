"""Audit all nine validation runs and describe paired A0/A2/A3 effects."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'research'))
import numpy as np
import pandas as pd
from msa.ablations import configure_ablation
from msa.metrics import joint_score
from msa.public_metrics import mosi_metrics

VARIANTS=('A0','A2','A3')
SEEDS=(1111,1112,1113)
METRICS=('accuracy','macro_f1','weighted_f1','mae','pearson','acc2_including_zero',
         'weighted_f1_binary_including_zero','acc2_excluding_zero',
         'weighted_f1_binary_excluding_zero','acc7')
CONFIG_EXCEPTIONS={'seed','ablation','imputation_objective','route_uncertainty',
                   'ablation_description','imputation_shape_control','metric_protocol'}


def read(path): return json.loads(path.read_text())


def sha_file(path):
    digest=hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda:handle.read(8*2**20),b''): digest.update(chunk)
    return digest.hexdigest()


def training_run(variant,seed):
    candidates=[p for p in sorted((ROOT/'result').glob(f'*mosi_{variant}_full_seed{seed}'))
                if read(p/'run.json')['status']=='succeeded']
    if len(candidates)!=1: raise RuntimeError(f'Expected one successful training: {variant}/{seed}; got {candidates}')
    return candidates[0]


def scopes(frame):
    return {
        'clean':frame.condition_id=='clean',
        'corrupt_macro_126':frame.condition_id!='clean',
        'requested_rates_10_to_50_macro_105':(frame.rate>0)&(frame.rate<=.5),
        'requested_rate_60_macro_21':np.isclose(frame.rate,.6),
        'TAV_50_three_mechanisms':(frame.pattern=='TAV')&np.isclose(frame.rate,.5),
        'single_block_TAV_50':frame.condition_id=='single_block_TAV_50',
        'T_50_three_mechanisms':(frame.pattern=='T')&np.isclose(frame.rate,.5),
        'AV_50_three_mechanisms':(frame.pattern=='AV')&np.isclose(frame.rate,.5),
    }


def audit_and_collect(evaluations,protocol,mask_path):
    mask_hash=hashlib.sha256(mask_path.read_bytes()).hexdigest()
    with np.load(mask_path,allow_pickle=False) as masks: ids=masks['ids'].tolist()
    if len(ids)!=229 or len(set(ids))!=229: raise RuntimeError('Unexpected validation sample set')
    expected=[s['condition_id'] for s in protocol['conditions']]
    if len(expected)!=127: raise RuntimeError('Expected 127 conditions')
    all_frames=[]; model_rows=[]; configs={}; stats={}; max_error=0.; labels=None; exact_zero={}
    for variant in VARIANTS:
        for seed in SEEDS:
            key=f'{variant}_{seed}'; entry=evaluations[key]
            if entry['status']!='succeeded': raise RuntimeError(f'Incomplete diagnostics: {key}')
            folder=Path(entry['run_dir']); meta=read(folder/'run.json')
            train=training_run(variant,seed); train_meta=read(train/'run.json')
            cfg=read(train/'config.json'); metrics=read(train/'metrics.json')
            cfg=configure_ablation(cfg,variant); configs[key]=cfg
            if cfg['test_evaluated'] or not cfg['validation_only'] or metrics['test_evaluated']:
                raise RuntimeError('Unexpected test evaluation')
            if read(folder/'config.json')['protocol']!=protocol: raise RuntimeError(f'Protocol differs: {key}')
            if not any(row['sha256']==mask_hash and Path(row['path']).name==mask_path.name for row in meta['data']):
                raise RuntimeError(f'Mask hash mismatch: {key}')
            checkpoint=(train/'checkpoints/best_joint.pt').resolve()
            checkpoint_records=[row for row in meta['checkpoints'] if row['path']==str(checkpoint)]
            if len(checkpoint_records)!=1:
                raise RuntimeError(f'Diagnostic checkpoint differs from selected model: {key}')
            checkpoint_record=checkpoint_records[0]
            if checkpoint.stat().st_size!=checkpoint_record['bytes'] or sha_file(checkpoint)!=checkpoint_record['sha256']:
                raise RuntimeError(f'Checkpoint changed since evaluation: {key}')
            predictions=pd.read_csv(folder/'predictions.csv')
            if predictions.duplicated(['condition_id','id']).any() or len(predictions)!=127*229:
                raise RuntimeError(f'Duplicate or absent predictions: {key}')
            summary=pd.read_csv(folder/'missingness_summary.csv')
            if summary.condition_id.tolist()!=expected: raise RuntimeError(f'Condition ordering mismatch: {key}')
            for condition,group in predictions.groupby('condition_id',sort=False):
                if group.id.tolist()!=ids: raise RuntimeError(f'IDs/order differ: {key}/{condition}')
                current=group[['id','true_class','true_regression']].reset_index(drop=True)
                if labels is None: labels=current
                elif not current.equals(labels): raise RuntimeError(f'Labels differ: {key}/{condition}')
                recomputed=mosi_metrics(group.true_class,group.pred_class,group.true_regression,group.pred_regression)
                saved=summary.set_index('condition_id').loc[condition]
                error=max(abs(float(saved[m])-recomputed[m]) for m in METRICS)
                max_error=max(max_error,error)
                if error>1e-10: raise RuntimeError(f'Saved metrics not reproduced: {key}/{condition}; {error}')
            clean=summary[summary.condition_id=='clean'].iloc[0]
            # A0's old metric-protocol prose predates the exact-zero sign fix; none of
            # these saved nonzero-target predictions is exactly zero. Recompute anyway.
            clean_delta=max(abs(float(clean[m])-metrics['metrics'][m]) for m in METRICS)
            if clean_delta>1e-5: raise RuntimeError(f'Checkpoint clean predictions changed: {key}; {clean_delta}')
            exact_zero[key]=int(((predictions.condition_id=='clean')&(predictions.true_regression!=0)&(predictions.pred_regression==0)).sum())
            history=pd.read_csv(train/'history.csv')
            best_epoch=int(history.loc[history.joint_score.idxmax(),'epoch'])
            if best_epoch!=metrics['best_epoch']: raise RuntimeError(f'Invalid checkpoint selection: {key}')
            best_metrics=history.set_index('epoch').loc[best_epoch]
            if abs(joint_score(best_metrics)-float(best_metrics.joint_score))>1e-8:
                raise RuntimeError(f'Selection score differs: {key}')
            stats[key]=pd.read_csv(train/'augmentation_stats.csv')
            summary['ablation']=variant; all_frames.append(summary)
            model_rows.append({'ablation':variant,'seed':seed,'best_epoch':best_epoch,
                'epochs_completed':metrics['epochs_completed'],
                'nominal_curriculum_max_at_best':.2+.3*(best_epoch-1)/39,
                'skipped_amp_updates':metrics['skipped_updates'],
                'train_run':str(train),'evaluation_run':str(folder),'checkpoint':str(checkpoint),
                'checkpoint_bytes':checkpoint_record['bytes'],'checkpoint_sha256':checkpoint_record['sha256'],
                'clean_prediction_max_metric_delta':clean_delta,
                'source_snapshot_sha256':hashlib.sha256((train/'source.zip').read_bytes()).hexdigest(),
                'training_started_at':train_meta['started_at']})
            print(f'Audited {key}: all 127 x 229 predictions and checkpoint selection',flush=True)
    reference={k:v for k,v in configs['A0_1111'].items() if k not in CONFIG_EXCEPTIONS}
    for key,cfg in configs.items():
        common={k:v for k,v in cfg.items() if k not in CONFIG_EXCEPTIONS}
        if common!=reference: raise RuntimeError(f'Common training configuration changed: {key}')
    augmentation=[]
    for seed in SEEDS:
        shared=min(len(stats[f'{v}_{seed}']) for v in VARIANTS)
        if shared%3: raise RuntimeError('Incomplete augmentation statistics')
        ref=stats[f'A0_{seed}'].iloc[:shared].reset_index(drop=True)
        for variant in VARIANTS[1:]:
            if not ref.equals(stats[f'{variant}_{seed}'].iloc[:shared].reset_index(drop=True)):
                raise RuntimeError(f'Paired augmentation trace differs: {variant}/{seed}')
        augmentation.append({'seed':seed,'common_epochs_checked':shared//3,'identical':True})
    return pd.concat(all_frames,ignore_index=True),pd.DataFrame(model_rows),{
        'models_checked':9,'conditions_per_model':127,'samples_per_condition':229,
        'saved_prediction_rows_recomputed':9*127*229,'max_metric_recompute_error':max_error,
        'fixed_mask_sha256':mask_hash,'common_training_config_matched':True,
        'exact_zero_predictions_on_nonzero_clean_targets':exact_zero,
        'augmentation_counts_match_on_all_shared_epochs':augmentation,
        'metric_description_note':'Old A0 metric description used >=0 for both variants; this audit recomputes official nonzero >0 from saved predictions. No nonzero-target exact-zero predictions occur in selected A0 clean predictions.',
        'test_evaluated':False}


def aggregate(frame):
    rows=[]
    for (variant,seed),group in frame.groupby(['ablation','seed']):
        for scope,mask in scopes(group).items():
            selected=group[mask]
            if selected.empty: raise RuntimeError(f'Empty scope: {scope}')
            rows.append({'ablation':variant,'seed':seed,'scope':scope,'conditions':len(selected),
                         **{m:float(selected[m].mean()) for m in METRICS}})
    per_seed=pd.DataFrame(rows)
    means=per_seed.groupby(['ablation','scope'])[list(METRICS)].agg(['mean','std']).reset_index()
    means.columns=['_'.join(c).rstrip('_') if isinstance(c,tuple) else c for c in means.columns]
    deltas=[]
    for name,left,right in [('variance_router_A0_minus_A3','A0','A3'),
                            ('nll_objective_A3_minus_A2','A3','A2'),
                            ('combined_A0_minus_A2','A0','A2')]:
        lhs=per_seed[per_seed.ablation==left].set_index(['seed','scope'])
        rhs=per_seed[per_seed.ablation==right].set_index(['seed','scope'])
        for (seed,scope),row in lhs.iterrows():
            deltas.append({'comparison':name,'seed':seed,'scope':scope,
                           **{m:float(row[m]-rhs.loc[(seed,scope),m]) for m in METRICS}})
    paired=pd.DataFrame(deltas)
    paired_summary=paired.groupby(['comparison','scope'])[list(METRICS)].agg(['mean','std']).reset_index()
    paired_summary.columns=['_'.join(c).rstrip('_') if isinstance(c,tuple) else c for c in paired_summary.columns]
    conditions=frame.groupby(['ablation','condition_id','mechanism','pattern','rate'])[list(METRICS)].agg(['mean','std']).reset_index()
    conditions.columns=['_'.join(c).rstrip('_') if isinstance(c,tuple) else c for c in conditions.columns]
    return per_seed,means,paired,paired_summary,conditions


def plot_results(frame,per_seed,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors={'A0':'#1565c0','A2':'#d27a00','A3':'#43833e'}
    fig,axes=plt.subplots(1,3,figsize=(12,3.6),sharey=True)
    for axis,(mechanism,group) in zip(axes,frame[frame.mechanism!='none'].groupby('mechanism')):
        for variant in VARIANTS:
            seed_rates=group[group.ablation==variant].groupby(['seed','rate']).acc2_excluding_zero.mean()
            summary=seed_rates.groupby('rate').agg(['mean','std'])
            x=summary.index.to_numpy(); mean=100*summary['mean']; sd=100*summary['std']
            axis.plot(x,mean,marker='o',label=variant,color=colors[variant])
            axis.fill_between(x,mean-sd,mean+sd,color=colors[variant],alpha=.15)
        axis.set(title=mechanism,xlabel='Requested missing fraction'); axis.grid(alpha=.2)
    axes[0].set_ylabel('Nonzero Acc-2 (%), mean across 7 patterns')
    axes[-1].legend(); fig.suptitle('MOSI validation: mean +/- sample SD across 3 seeds')
    fig.tight_layout()
    for suffix in ('png','svg'): fig.savefig(output/f'core_robustness.{suffix}',dpi=180)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(8,3.7))
    for axis,scope in zip(axes,('clean','corrupt_macro_126')):
        for seed in SEEDS:
            group=per_seed[(per_seed.seed==seed)&(per_seed.scope==scope)].set_index('ablation').loc[list(VARIANTS)]
            axis.plot(VARIANTS,100*group.acc2_excluding_zero,marker='o',label=f'seed {seed}')
        axis.set(title=scope,ylabel='Nonzero Acc-2 (%)'); axis.grid(alpha=.2)
    axes[-1].legend(fontsize=8); fig.tight_layout()
    for suffix in ('png','svg'): fig.savefig(output/f'paired_seeds.{suffix}',dpi=180)
    plt.close(fig)


def write_report(output,means,paired_summary,models,audit,intervention):
    def cell(row,name,scale=1.):
        return f"{scale*row[name+'_mean']:.3f} ± {scale*row[name+'_std']:.3f}"
    lines=['# MOSI核心消融：三种子验证结果','',
        'A0：异方差NLL+方差路由；A2：0.5MSE+路由方差槽置零；A3：异方差NLL+路由方差槽置零。',
        '', '相同原始BERT、音视频特征、40轮上限、早停8、训练缺失课程与valid选择规则。全部使用相同固定valid掩码；未评估test。以下为3个训练seed的均值±样本标准差。',
        '', '| 范围 | 模型 | Nonzero Acc-2 (%) | MAE ↓ | Pearson |',
        '| --- | --- | ---: | ---: | ---: |']
    labels={'clean':'无人工缺失','corrupt_macro_126':'126种扰动等权宏平均',
            'TAV_50_three_mechanisms':'TAV 50%，三机制均值','single_block_TAV_50':'TAV 50%，单块'}
    for scope,label in labels.items():
        for variant in VARIANTS:
            row=means[(means.scope==scope)&(means.ablation==variant)].iloc[0]
            lines.append(f"| {label} | {variant} | {cell(row,'acc2_excluding_zero',100)} | {cell(row,'mae')} | {cell(row,'pearson')} |")
    lines+=['','## 同seed配对差异','','差异为左侧模型减右侧模型；Acc-2正值更好、MAE负值更好。三个seed不用于显著性或普遍有效性结论。',
        '', '| 对照 | 范围 | Acc-2差值（百分点） | MAE差值 |', '| --- | --- | ---: | ---: |']
    for comparison in ('variance_router_A0_minus_A3','nll_objective_A3_minus_A2','combined_A0_minus_A2'):
        for scope in ('clean','corrupt_macro_126','TAV_50_three_mechanisms'):
            row=paired_summary[(paired_summary.comparison==comparison)&(paired_summary.scope==scope)].iloc[0]
            lines.append(f"| {comparison} | {labels[scope]} | {cell(row,'acc2_excluding_zero',100)} | {cell(row,'mae')} |")
    lines+=['','## 完整性与适用范围','',
        f"已从保存的逐样本预测重算 {audit['saved_prediction_rows_recomputed']:,} 行；全部指标最大重算差异 {audit['max_metric_recompute_error']:.3g}。九个模型的229个ID、标签、127个条件、掩码SHA-256与checkpoint路径均核对。",'',
        '三个seed在所有共享训练轮次的实际增广计数完全一致；这核对的是逐轮汇总计数，原训练未保存逐位置掩码，不冒充逐位置训练轨迹证据。共同训练配置相同；A0旧指标描述的非零二分类符号边界说明已在此次从预测重算时统一。', '',
        'MSE与NLL比较同时改变了补全误差的自适应加权和方差学习，因此只归因于该目标整体。A0/A3隔离方差路由输入，但缺失感知的latent、可用率和专家本身都保留。A2保留未使用的方差输出槽以维持共有初始化，不把它当作参数量优化。','',
        '所有checkpoint按无人工缺失valid联合分数选择；此阶段也用valid诊断设计，不能把这些数字作为最终test主表。126种扰动重复使用同229个样本，宏平均只是所列条件的等权描述，不等同现实缺失分布或独立重复实验。', '',
        '现有补全器只接收其他两模态同位置的观测latent。同步TAV空洞会形成全零条件与常量方差；跨条件相关或整体性能不能消除该结构限制。', '',
        '早停使名义课程上限尚未升至0.5；多块和额外独立块也会改变实际率。各模型具体选择轮次如下，运行时长因并发不用于效率比较。','',
        '| 模型 | seed | 最佳轮 | 完成轮 | 最佳轮名义最大率 | AMP跳过更新 |', '| --- | ---: | ---: | ---: | ---: | ---: |']
    for _,row in models.iterrows():
        lines.append(f"| {row.ablation} | {row.seed} | {row.best_epoch} | {row.epochs_completed} | {row.nominal_curriculum_max_at_best:.4f} | {row.skipped_amp_updates} |")
    if intervention:
        lines+=['','## 固定模型的方差输入干预','',
            f'独立诊断：[完整结果]({intervention}/analysis.md)。仅A0 seed1111，三个机制×T/AV/TAV×50%，每个条件一份确定性shuffle；没有参数更新。','',
            '干预只改路由输入的最后三个方差值，保留同一潜表示、补全均值和权重。其结果说明当前固定模型对这些数值的局部敏感性；重训练对照与固定权重干预的估计对象不同，不能相互替代。']
    lines+=['','![三机制缺失曲线](core_robustness.png)','', '![配对seed](paired_seeds.png)', '',
        '完整数据：[每条件均值/标准差](condition_mean_std.csv)、[各seed范围汇总](scope_by_seed.csv)、[配对差值](paired_differences_by_seed.csv)、[完整性审计](integrity.json)、[模型与checkpoint](models.csv)。','']
    (output/'core_ablation_report.md').write_text('\n'.join(lines),encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation-stage',type=Path,required=True)
    parser.add_argument('--mask-dir',type=Path,required=True)
    parser.add_argument('--intervention-dir',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(); args.output.mkdir(parents=True,exist_ok=True)
    protocol=read(args.mask_dir/'protocol.json')
    frame,models,audit=audit_and_collect(read(args.evaluation_stage/'evaluations.json'),protocol,args.mask_dir/'fixed_masks.npz')
    per_seed,means,paired,paired_summary,conditions=aggregate(frame)
    for name,table in [('all_conditions',frame),('models',models),('scope_by_seed',per_seed),
                       ('scope_mean_std',means),('paired_differences_by_seed',paired),
                       ('paired_differences_mean_std',paired_summary),('condition_mean_std',conditions)]:
        table.to_csv(args.output/f'{name}.csv',index=False)
    (args.output/'integrity.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
    plot_results(frame,per_seed,args.output)
    write_report(args.output,means,paired_summary,models,audit,args.intervention_dir)
    print(means[means.scope.isin(['clean','corrupt_macro_126','TAV_50_three_mechanisms'])][
        ['ablation','scope','acc2_excluding_zero_mean','acc2_excluding_zero_std','mae_mean','mae_std']].to_string(index=False),flush=True)
    print('Saved audited paired results:',args.output,flush=True)


if __name__=='__main__': main()
