"""Write small, measured-only indexes for runs under result/."""
import csv
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def write_csv(path,rows):
    if not rows: return
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',newline='',encoding='utf-8') as handle:
        writer=csv.DictWriter(handle,fieldnames=fields); writer.writeheader(); writer.writerows(rows)


def main():
    result=ROOT/'result'; rows=[]; measured=[]; pilot_rows=[]; public_rows=[]; audits=[]; acquisitions=[]; diagnostics=[]
    for path in sorted(result.glob('*/run.json')):
        run=json.loads(path.read_text(encoding='utf-8')); directory=path.parent
        row={k:run.get(k) for k in ('experiment_id','status','seed','mask_seed','split','evaluation_object','elapsed_seconds','exit_code','code_sha256')}
        row['directory']=directory.relative_to(ROOT).as_posix()
        if (directory/'metrics.json').exists():
            metrics=json.loads((directory/'metrics.json').read_text(encoding='utf-8'))
            row.update(n=metrics['n'],**metrics['metrics'])
            if metrics.get('status')=='legacy_validation_evaluated':
                measured.append(dict(row,model='legacy_single_joint',dataset='competition_full',
                                     checkpoint_epoch=metrics.get('checkpoint_epoch'),
                                     historical_reproduction_passed=metrics.get('historical_reproduction_passed')))
            elif metrics.get('dataset')=='standard_mosi':
                public_rows.append(dict(row,dataset='standard_mosi',ablation=metrics['ablation'],
                                        best_epoch=metrics['best_epoch'],test_evaluated=False))
        if (directory/'pilot.json').exists():
            pilot_rows.append(json.loads((directory/'pilot.json').read_text(encoding='utf-8')))
        for filename,collection in [('data_audit.json',audits),('provenance.json',acquisitions),('gradient_diagnostic.json',diagnostics)]:
            if (directory/filename).exists():
                payload=json.loads((directory/filename).read_text(encoding='utf-8')); payload['run_dir']=directory.name; collection.append(payload)
        rows.append(row)
    write_csv(result/'summary.csv',rows)
    write_csv(result/'metrics_by_seed.csv',measured)
    write_csv(result/'pilot_summary.csv',pilot_rows)
    write_csv(result/'public_validation_by_seed.csv',public_rows)
    lines=['# 远程实验记录','',
           '新运行均保存在各自目录；原始 legacy 文件、数据和权重保留。时间均为北京时间。',
           '', '## 已完成的首轮验证','',
           '- 原始传输清单248个文件校验通过；完整比赛数据3395/728/727，划分间无样本ID及来源视频重叠。',
           '- 历史权重8条GPU前向通过；完整728条valid单模型复现通过，五项指标与checkpoint记录的最大差异小于1e-7。',
           '- 独立研究版本15项构造语义检查通过；首次包导入失败及修复后重跑均保留。',
           '- 完整BERT梯度审计通过，冻结embeddings与前12层，后12层及补全/方差/路由分支有非零梯度。',
           '- 修正版100次成功参数更新完成，实际掩码与保存checkpoint已复核。此为比赛checkpoint工程warmstart，不能作为公开基准或正式修正版重训结果。','']
    finalized=sorted(result.glob('*first_round_finalize/first_round_report.md'))
    if finalized:
        relative=finalized[-1].relative_to(result).as_posix()
        lines[3:3]=[f'**最新首轮报告：[{finalized[-1].parent.name}]({relative})**，含三种子统计、数据盘位置和同步TAV方差退化限制。','']
    core=sorted(result.glob('*core_ablation_summary/core_ablation_report.md'))
    if core:
        lines[3:3]=[f"**核心消融已完成：**[A0/A2/A3九模型、127组valid条件及配对三种子汇总]({core[-1].relative_to(result).as_posix()})。存在指标权衡和seed差异，test未评估。",'']
    catalogs=sorted(result.glob('*available_weights_verified_catalog/available_weights.md'))
    if catalogs:
        lines[3:3]=[f"**现有可用权重：**[11份已核验文件，无需重新上传]({catalogs[-1].relative_to(result).as_posix()})。",'']
    if measured:
        lines+=['| 数据 / 评价对象 | n | Accuracy | Macro-F1 | MAE | Pearson |',
                '| --- | ---: | ---: | ---: | ---: | ---: |']
        for row in measured:
            lines.append(f"| 比赛valid / 单模型未校正 | {row['n']} | {100*row['accuracy']:.4f}% | {100*row['macro_f1']:.4f}% | {row['mae']:.7f} | {row['pearson']:.7f} |")
        lines+=['','历史比赛复现只有seed1111，不计算其三种子mean±std；公开MOSI模型另列。','']
    for p in pilot_rows:
        lines+=['## '+p['dataset']+' pipeline pilot实测','',
                f"- 评价对象：{p['evaluation_object']}。",
                f"- 成功更新 {p['completed_updates']} 次，尝试 {p['attempts']} 次；AMP溢出跳过的尝试未计入成功更新。",
                f"- batch={p['batch_size']}，累积={p['grad_accum']}，训练样本处理次数={p['samples_seen']}，仅访问train。",
                f"- 训练循环耗时 {p['training_seconds']:.2f} 秒，稳定更新平均 {p['seconds_per_update_excluding_first_two']:.4f} 秒/次。",
                f"- 峰值GPU已分配显存 {p['peak_gpu_memory_allocated_bytes']/2**30:.3f} GiB；参数 {p['parameters']:,}，可训练参数 {p['trainable_parameters']:,}。",
                f"- 同条件40轮训练循环估计 {p['estimated_40_epoch_training_hours_excluding_validation_and_checkpoint_io']:.3f} 小时，不含验证、checkpoint I/O，也不是全程训练实测。",'']
    lines+=['## 存储与公开数据','',
            '工程中的data、legacy_inference/weights、result均为数据盘链接，实际位置是/root/autodl-tmp/expp/内对应目录。系统盘只保留代码、环境和小型材料。',
            '',
            '用户要求删除的新下载BERT副本已经删除。当前原始BERT由/root/autodl-pub/BERT-Pretrain-Model/bert-large-uncased.zip解压至数据盘，未重新下载模型。',
            '',
            '后续公开特征下载强制检查目标必须解析到/root/autodl-tmp，并显示每5秒速度、平均速度、ETA和可恢复分块。学术加速尚未启用；原有系统网络变量未改动。','']
    for item in acquisitions:
        if item.get('status')=='downloaded_sha256_verified':
            lines.append(f"- {item['dataset']}：已获取并通过维护者SHA-256校验；[来源记录]({item['run_dir']}/provenance.json)。")
    for item in audits:
        lines.append(f"- {item['dataset']} 审计：{item['status']}；划分样本量 "+'/'.join(str(item['splits'][s]['n']) for s in ('train','valid','test'))+f"；[审计结果]({item['run_dir']}/data_audit.json)。")
    if public_rows:
        lines+=['','## MOSI完整训练的验证选择结果','','每行对应一次训练，按valid选点；test未评价。匹配三种子汇总见顶部核心消融报告。','',
                '| 模型 | seed | 最优epoch | Acc2排除零 | MAE | Pearson |','| --- | ---: | ---: | ---: | ---: | ---: |']
        for row in public_rows:
            lines.append(f"| {row['ablation']} | {row['seed']} | {row['best_epoch']} | {100*row['acc2_excluding_zero']:.3f}% | {row['mae']:.5f} | {row['pearson']:.5f} |")
    if diagnostics:
        lines+=['','## 梯度检查点诊断','',
                '当前环境实测：原legacy默认梯度检查点在冻结embeddings/前12层时，后12层虽requires_grad=True也无梯度；任务头有梯度。独立版本use_reentrant=False已通过完整BERT梯度及实际参数更新检查。此结果仅代表当前环境，不据此推断旧环境历史训练。','']
    lines+=['## 运行索引','','| 运行目录 | 状态 | 用途 |','| --- | --- | --- |']
    for row in rows:
        name=Path(row['directory']).name
        lines.append(f"| [{name}]({name}/summary.md) | {row['status']} | {row['evaluation_object']} |")
    lines+=['','## 复现与结果边界','',
            '环境：项目`.venv`复用AutoDL CUDA PyTorch 2.8.0+cu128，Python3.12.3；推理依赖固定见`requirements-experiment.txt`。与原报告的PyTorch2.6不同，历史推理已实测数值一致。',
            '',
            '早期run.json的packages字典遇到系统与虚拟环境同名包会被系统版本覆盖。已修复归档器；对应历史运行增加environment_resolution_note.json，实际NumPy导入版本为1.26.4。原始run.json保留。',
            '',
            '每轮包含命令、日志、开始结束时间、退出码、环境、源代码快照/哈希、数据/权重哈希及实际产物。summary.csv是所有运行索引；metrics_by_seed.csv仅含历史完整验证指标；pilot_summary.csv仅含pipeline测量；public_validation_by_seed.csv仅含实际完成的公开数据验证结果。',
            '',
            '公开实验持续采用标准划分审计、原始预训练初始化、统一评估掩码和三种子训练。全部超参数与checkpoint选择仅使用train/valid；test用于冻结方案的最终评价。','']
    (result/'README.md').write_text('\n'.join(lines),encoding='utf-8')
    print(f'Indexed {len(rows)} recorded runs; full validation rows={len(measured)}, engineering pilots={len(pilot_rows)}')


if __name__=='__main__': main()
