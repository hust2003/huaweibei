"""Verify completed artifacts and generate the first-round, measured-only report."""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'research'))
import numpy as np
import pandas as pd
from msa.public_metrics import mosi_metrics


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(); args.output.mkdir(parents=True,exist_ok=True)
    result=ROOT/'result'; rows=[]; verification=[]; configs=[]
    for directory in sorted(result.glob('*mosi_A0_full_seed*')):
        metric_path=directory/'metrics.json'
        if not metric_path.exists(): continue
        report=json.loads(metric_path.read_text()); run=json.loads((directory/'run.json').read_text())
        if run['status']!='succeeded': continue
        predictions=pd.read_csv(directory/'predictions.csv')
        actual=mosi_metrics(predictions.true_class,predictions.pred_class,predictions.true_regression,predictions.pred_regression)
        maximum_delta=max(abs(actual[k]-report['metrics'][k]) for k in actual)
        assert maximum_delta<1e-12 and len(predictions)==229 and report['test_evaluated'] is False
        config=json.loads((directory/'config.json').read_text()); configs.append(config)
        rows.append({'dataset':'standard_mosi','model':'A0','seed':report['seed'],'split':'valid',
                     'n':229,'best_epoch':report['best_epoch'],'epochs_completed':report['epochs_completed'],
                     'training_seconds':report['training_seconds'],'run_dir':directory.name,**actual})
        verification.append({'run_dir':directory.name,'seed':report['seed'],'prediction_rows':229,
                             'max_metric_recomputation_delta':maximum_delta,
                             'exact_zero_regression_predictions':int((predictions.pred_regression==0).sum())})
    frame=pd.DataFrame(rows).sort_values('seed')
    assert frame.seed.tolist()==[1111,1112,1113]
    normalized=[{k:v for k,v in c.items() if k not in ('seed','metric_protocol')} for c in configs]
    assert all(c==normalized[0] for c in normalized[1:]),'Training configurations differ beyond seed/metric-boundary documentation'
    metrics=['accuracy','macro_f1','weighted_f1','mae','pearson','acc2_including_zero',
             'weighted_f1_binary_including_zero','acc2_excluding_zero','weighted_f1_binary_excluding_zero','acc7']
    aggregates=pd.DataFrame([{'dataset':'standard_mosi','model':'A0','split':'valid','n_seeds':3,
                             'metric':name,'mean':frame[name].mean(),'sample_std':frame[name].std(ddof=1)} for name in metrics])
    frame.to_csv(result/'public_validation_by_seed.csv',index=False)
    aggregates.to_csv(result/'public_validation_mean_std.csv',index=False)
    frame.to_csv(args.output/'metrics_by_seed.csv',index=False)
    aggregates.to_csv(args.output/'mean_std.csv',index=False)
    diagnostic_dir=next(result.glob('*mosi_A0_seed1111_valid_diagnostics'))
    uncertainty=pd.read_csv(diagnostic_dir/'uncertainty_summary.csv')
    undefined=uncertainty[uncertainty.spearman_variance_mse.isna()]
    assert set(undefined.pattern)=={'TAV'}
    undefined.to_csv(args.output/'constant_variance_conditions.csv',index=False)
    missing=pd.read_csv(diagnostic_dir/'missingness_summary.csv')
    difficult=missing[(missing.mechanism=='single_block') & (missing.pattern=='TAV') & np.isclose(missing.rate,.5)].iloc[0]
    overlap_path=next(result.glob('*competition_public_mosei_overlap/overlap.json'))
    overlap=json.loads(overlap_path.read_text())
    report={'status':'first_round_verified','prediction_verification':verification,
            'configurations_identical_except_seed_and_metric_boundary_documentation':True,
            'std_definition':'sample standard deviation, ddof=1','test_evaluated':False,
            'constant_variance_conditions':len(undefined),
            'data_root':str((ROOT/'data').resolve()),'result_root':str(result.resolve()),
            'academic_turbo_enabled_by_this_session':False,
            'lowercase_acceleration_proxy_variables_present':{name:bool(os.environ.get(name)) for name in ('http_proxy','https_proxy')}}
    (args.output/'verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    summary={row.metric:row for row in aggregates.itertuples()}
    lines=['# 首轮真实实验结果','',
           '全部公开特征已获取、校验并放入数据盘；已完成历史复现、独立掩码修正、完整BERT梯度验证、MOSI三种子A0训练和固定缺失诊断。',
           '', '## 数据与存储','',
           '| 数据集 | train / valid / test | 文件 | 状态 |','| --- | --- | --- | --- |',
           '| MOSI | 1284 / 229 / 686 | data/public/mosi/aligned_50.pkl | 官方SHA-256及数据审计通过 |',
           '| MOSEI | 16326 / 1871 / 4659 | data/public/mosei/aligned_50.pkl | 官方SHA-256及数据审计通过 |',
           '| CH-SIMS | 1368 / 456 / 457 | data/public/ch_sims/unaligned_39.pkl | 官方SHA-256通过；共享来源视频的提供方划分已记录 |',
           '',
           '实际数据目录：`/root/autodl-tmp/expp/data/`。实际结果目录：`/root/autodl-tmp/expp/result/`。工程内对应路径为软链接，原数据及比赛权重迁移前后逐文件哈希一致。',
           '',
           '刚下载的BERT副本已按用户要求删除；当前使用AutoDL公共bert-large-uncased.zip，在数据盘解压并保留来源哈希。本轮未启用学术加速，未改动原有系统网络变量。',
           '',
           '比赛3395/728/727条分别完整包含于公开MOSEI的train/valid/test对应划分；没有跨划分ID重叠。公开训练始终从原始预训练模型初始化，未用比赛checkpoint。',
           '', '## MOSI A0：三个固定种子的验证结果','',
           '仅valid选择checkpoint；test尚未用于模型评估。二分类基于回归输出，Non0排除真实零标签并以>0为正；Has0保留零并以>=0为正。标准差采用ddof=1。',
           '', '| seed | 最优epoch | 停止epoch | Acc2排除零 | MAE | Pearson |',
           '| --- | ---: | ---: | ---: | ---: | ---: |']
    for row in frame.itertuples():
        lines.append(f'| {row.seed} | {row.best_epoch} | {row.epochs_completed} | {100*row.acc2_excluding_zero:.3f}% | {row.mae:.5f} | {row.pearson:.5f} |')
    lines+=['','| 指标 | mean ± sample std |','| --- | --- |']
    for name,percentage in [('acc2_excluding_zero',True),('weighted_f1_binary_excluding_zero',True),('mae',False),('pearson',False)]:
        row=summary[name]; scale=100 if percentage else 1; unit='%' if percentage else ''
        lines.append(f'| {name} | {scale*row.mean:.4f} ± {scale*row.sample_std:.4f}{unit} |')
    lines+=['','三份229行预测均独立复算通过。首个运行Non0原代码使用>=0，选中预测没有精确零值，按官方>0复算结果不变；checkpoint选择本身不依赖二分类指标。',
           '', '## 固定缺失与机制诊断','',
           f'固定seed1111模型、229条valid、127种条件。50%单块TAV缺失时Acc2排除零为{100*difficult.acc2_excluding_zero:.3f}%，MAE={difficult.mae:.5f}。这是输入扰动诊断，不是重训练消融。',
           '',
           f'发现重要限制：{len(undefined)}条模态/条件诊断均来自同步TAV缺失，预测方差在这些条件的位置间恒定，Spearman无定义。其他模态同位置均不可观测时，当前逐位置补全MLP的条件输入被掩码置零，不能用该方差区分这些位置的相对补全难度。不能据 pooled 正相关宣称所有缺失机制下置信度有效。',
           '',
           '下一步需先完成A2均值MSE/无方差路由与A3异方差NLL/无方差路由，再与A0比较。同步TAV的上下文补全若改结构，必须作为独立新版本验证，不覆盖本轮模型。',
           '',
           '当前选中checkpoint可能早于课程最终缺失率0.5；已在诊断配置记录选中轮次的名义缺失上限。额外独立块也会改变实际缺失率。',
           '',f'[完整诊断与图表](../{diagnostic_dir.name}/analysis.md)',
           '', '## 尚未完成','',
           '- A2/A3及其余重训练式结构消融、简单late-fusion和官方方法公平对比。',
           '- 完整公开MOSEI训练；CH-SIMS中文骨干、非对齐时序及[-1,1]预测头适配。',
           '- 冻结方案后的test最终评价、公开多数据集主表和SCI正文。',
           '', '## 终端同步监视','',
           '```bash','cd /root/expp','bash scripts/watch_experiments.sh','```','',
           '后续执行命令经`scripts/step.sh`显示并记录到`result/execution_steps.log`。本报告只记录实际完成的本轮工作。','']
    (args.output/'first_round_report.md').write_text('\n'.join(lines),encoding='utf-8')
    print(frame[['seed','best_epoch','epochs_completed','acc2_excluding_zero','mae','pearson']].to_string(index=False))
    print(aggregates[['metric','mean','sample_std']].to_string(index=False))
    print('Verified first round. Report:',args.output/'first_round_report.md',flush=True)


if __name__=='__main__': main()
