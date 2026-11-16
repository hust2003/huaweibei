"""Print and save the latest per-dataset measured download speeds."""
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def main():
    latest={}
    for path in sorted((ROOT/'result').glob('*/download_progress.json')):
        row=json.loads(path.read_text()); row['run_dir']=path.parent.name
        latest[row['dataset']]=row
    lines=['# 下载实时状态','','所有数据实际保存到 `/root/autodl-tmp/expp/data/public/`。',
           '下载进程每5秒更新各轮download_progress.json和console.log；本表为最近一次检查快照。',
           '', '| 数据 | 已下载 / 总量 | 进度 | 即时速度 | 平均速度 | 预计剩余 | 状态 |',
           '| --- | --- | --- | --- | --- | --- | --- |']
    for name,row in latest.items():
        size=f"{row['bytes_received']/1e6:.1f} / {row['total_bytes']/1e6:.1f} MB" if row['total_bytes'] else f"{row['bytes_received']/1e6:.1f} MB"
        percentage=f"{row['percent']:.1f}%" if row['percent'] is not None else '?'
        eta=f"{row['eta_seconds']/60:.1f}分钟" if row['eta_seconds'] is not None else '?'
        lines.append(f"| [{name}]({row['run_dir']}/console.log) | {size} | {percentage} | {row['instant_MB_per_second']:.2f} MB/s | {row['average_MB_per_second']:.2f} MB/s | {eta} | {row['status']} |")
    (ROOT/'result/download_status.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('\n'.join(lines))


if __name__=='__main__': main()
