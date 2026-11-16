"""Readable SSH terminal monitor for commands, downloads and recorded experiments."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import shutil
import sys
import time
from zoneinfo import ZoneInfo

ROOT=Path(__file__).resolve().parents[1]


def read_json(path):
    try: return json.loads(path.read_text(encoding='utf-8'))
    except (FileNotFoundError,json.JSONDecodeError): return None


def render():
    lines=[f"expp 实验终端监视 | {datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y-%m-%d %H:%M:%S')} 北京时间"]
    for name,path in [('系统盘','/'),('数据盘','/root/autodl-tmp')]:
        disk=shutil.disk_usage(path)
        lines.append(f'{name}: 已用 {disk.used/2**30:.2f} / {disk.total/2**30:.2f} GiB')
    lines+=['','下载状态（实际目录 /root/autodl-tmp/expp/data/public）：']
    latest={}
    for p in sorted((ROOT/'result').glob('*/provenance.json')):
        r=read_json(p)
        if r and r.get('status')=='downloaded_sha256_verified': latest[r['dataset']]=r
    for dataset in ['MOSI','MOSEI','CH-SIMS']:
        item=latest.get(dataset)
        if item: lines.append(f"  {dataset}: 已完成，SHA-256通过，{item['bytes']/1e9:.3f} GB")
    for p in sorted((ROOT/'result').glob('*/download_progress.json')):
        r=read_json(p)
        if r and r['status']!='downloaded_sha256_verified':
            lines.append(f"  {r['dataset']}: {r['percent'] or 0:.1f}% | 即时 {r['instant_MB_per_second']:.2f} MB/s | 平均 {r['average_MB_per_second']:.2f} MB/s")
    runs=[]
    for p in sorted((ROOT/'result').glob('*/run.json')):
        r=read_json(p)
        if r: runs.append((p.parent,r))
    lines+=['','正在执行：']
    active=[(p,r) for p,r in runs if r['status'] in ('running','initializing')]
    if not active: lines.append('  当前没有运行中的记录任务。')
    for directory,run in active:
        lines.append(f"  {run['experiment_id']} [{run['status']}]")
        lines.append(f"    命令: {run['shell_command']}")
        history=read_json(directory/'history.json')
        if history:
            row=history[-1]; cfg=read_json(directory/'config.json') or {}
            use_mae=cfg.get('selection_metric')=='mae'
            best=min(history,key=lambda x:x['mae']) if use_mae else max(history,key=lambda x:x.get('joint_score',float('-inf')))
            lines.append(f"    epoch={row['epoch']} loss={row['train_loss']:.4f} valid MAE={row['mae']:.4f} Acc2(nonzero)={100*row.get('acc2_excluding_zero',0):.2f}% best_epoch={best['epoch']} selection={'MAE' if use_mae else 'joint'}")
        else:
            log=directory/'console.log'
            if log.exists(): lines.extend('    '+line[:240] for line in log.read_text(errors='replace').splitlines()[-2:])
    lines+=['','最近完成/中断的操作：']
    for directory,run in [(p,r) for p,r in runs if r['status'] not in ('running','initializing')][-6:]:
        lines.append(f"  [{run['status']}] {run['experiment_id']} exit={run.get('exit_code')}")
    step_log=ROOT/'result/execution_steps.log'
    lines+=['','最近终端步骤：']
    if step_log.exists(): lines+=step_log.read_text(errors='replace').splitlines()[-8:]
    else: lines.append('  后续实际命令经 scripts/step.sh 输出到 result/execution_steps.log。')
    lines+=['','逐轮完整原始日志在 result/<运行目录>/console.log；Ctrl+C 退出监视，不会中断训练。']
    return '\n'.join(lines)


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--follow',action='store_true'); parser.add_argument('--interval',type=float,default=3.)
    args=parser.parse_args()
    try:
        while True:
            if args.follow and sys.stdout.isatty(): print('\033[2J\033[H',end='')
            print(render(),flush=True)
            if not args.follow: break
            time.sleep(args.interval)
    except KeyboardInterrupt: print('\n监视已退出；实验进程不受影响。')


if __name__=='__main__': main()
