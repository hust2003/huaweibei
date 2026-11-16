"""Document existing usable weights without copying or downloading them."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda:handle.read(8*2**20),b''): h.update(chunk)
    return h.hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--core-summary',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(); args.output.mkdir(parents=True,exist_ok=True)
    rows=[]
    legacy_run=ROOT/'result/20261115_180922_283407_legacy_valid_full_seed1111'
    legacy=json.loads((legacy_run/'run.json').read_text())
    if legacy['status']!='succeeded': raise RuntimeError('Legacy model verification did not succeed')
    source=legacy['checkpoints'][0]; path=Path(source['path']).resolve()
    rows.append({'name':'competition_seed1111_best_joint','purpose':'比赛模型推理复现',
                 'path':str(path),'format':'full_state','bytes':path.stat().st_size,
                 'sha256':sha(path),'verification':str(legacy_run),'dependency':''})
    if rows[-1]['sha256']!=source['sha256']: raise RuntimeError('Legacy checkpoint changed')
    base=ROOT/'data/pretrained/bert-large-uncased/pytorch_model.bin'
    rows.append({'name':'AutoDL_original_bert_large_uncased','purpose':'公开实验原始预训练初始化',
                 'path':str(base.resolve()),'format':'original_pretrained','bytes':base.stat().st_size,
                 'sha256':sha(base),'verification':'Original base SHA checked on every compact restore','dependency':''})
    base_hash=rows[-1]['sha256']
    with (args.core_summary/'models.csv').open() as handle:
        for model in csv.DictReader(handle):
            path=Path(model['checkpoint']); info_path=Path(model['train_run'])/'checkpoint_info.json'
            info=json.loads(info_path.read_text()) if info_path.exists() else {'format':'full_state'}
            compact=info['format']=='frozen_bert_reference_v1'
            if compact and info['frozen_reference']['sha256']!=base_hash: raise RuntimeError('Compact reference mismatch')
            rows.append({'name':f"MOSI_{model['ablation']}_seed{model['seed']}",
                'purpose':'公开MOSI训练模型，valid选取、test未评估','path':str(path.resolve()),
                'format':info['format'],'bytes':path.stat().st_size,'sha256':sha(path),
                'verification':model['evaluation_run'],'dependency':str(base.resolve()) if compact else ''})
            if rows[-1]['sha256']!=model['checkpoint_sha256']: raise RuntimeError(f'Checkpoint changed: {path}')
    with (args.output/'available_weights.csv').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    (args.output/'available_weights.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
    lines=['# 当前可用权重','',
        '不需要重新上传。sum只作为参考；当前公开实验已有原始预训练权重和九个新训练的MOSI模型，比赛seed1111也已完成严格加载与完整valid复现。', '',
        '| 权重 | 用途 | 大小（GB，十进制） | 格式 |', '| --- | --- | ---: | --- |']
    for row in rows:
        lines.append(f"| [{row['name']}]({row['path']}) | {row['purpose']} | {row['bytes']/1e9:.3f} | {row['format']} |")
    lines+=['','A2/A3采用无损冻结参数引用格式，需保留本机原始BERT，使用`research/msa/checkpoint.py`的`load_research_checkpoint`恢复。共享冻结权重的SHA-256和省略键集均严格核对，已实测重载一致。它们是有效模型文件；其体积较小源于避免重复保存冻结BERT。', '',
        '以上路径都指向数据盘；不复制新权重或下载新模型。逐文件SHA-256与验证运行记录保存在同目录CSV/JSON。','']
    (args.output/'available_weights.md').write_text('\n'.join(lines),encoding='utf-8')
    print(f'Verified {len(rows)} existing weight files: 1 original BERT + 1 competition + 9 MOSI checkpoints',flush=True)
    print('No upload, download, copying or deletion required.',flush=True)


if __name__=='__main__': main()
