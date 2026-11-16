#!/usr/bin/env python3
"""
典型样本专项核对工具：人工核对时间戳的准确性。
用于验证forced alignment的质量。
"""
from __future__ import annotations
import json
import argparse
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from q1.load_label_xlsx import load_label_xlsx


def load_timestamp_audit(json_path: str) -> dict:
    """加载时间戳审计文件"""
    with open(json_path) as f:
        return json.load(f)


def verify_sample_timestamps(
    sample_id: str,
    timestamp_json: str,
    ground_truth_text: str
) -> dict:
    """
    核对单个样本的时间戳质量。
    
    检查项：
    1. 单词级时间戳是否连续
    2. Audio帧时间戳是否覆盖全程
    3. Vision帧时间戳是否覆盖全程
    4. 统一窗口是否无重叠无空隙
    5. 单词文本是否与ground truth匹配
    """
    data = load_timestamp_audit(timestamp_json)
    
    issues = []
    
    # 1. 检查单词时间戳连续性
    words = data['words']
    for i in range(len(words) - 1):
        gap = words[i+1]['start_sec'] - words[i]['end_sec']
        if abs(gap) > 0.1:  # 允许100ms误差
            issues.append({
                'type': 'word_gap',
                'word_index': i,
                'gap_sec': gap,
                'word1': words[i]['word'],
                'word2': words[i+1]['word']
            })
    
    # 2. 检查Audio帧覆盖
    audio_frames = data['audio_frames']
    expected_duration = data['total_duration_sec']
    actual_audio_duration = audio_frames[-1]['end_sec'] if audio_frames else 0
    coverage_ratio = actual_audio_duration / expected_duration
    if coverage_ratio < 0.95:
        issues.append({
            'type': 'audio_coverage',
            'expected_sec': expected_duration,
            'actual_sec': actual_audio_duration,
            'coverage': coverage_ratio
        })
    
    # 3. 检查Vision帧覆盖
    vision_frames = data['vision_frames']
    actual_vision_duration = vision_frames[-1]['timestamp_sec'] if vision_frames else 0
    coverage_ratio_v = actual_vision_duration / expected_duration
    if coverage_ratio_v < 0.95:
        issues.append({
            'type': 'vision_coverage',
            'expected_sec': expected_duration,
            'actual_sec': actual_vision_duration,
            'coverage': coverage_ratio_v
        })
    
    # 4. 检查统一窗口的连续性
    windows = data['unified_windows']
    for i in range(len(windows) - 1):
        if windows[i]['end_sec'] != windows[i+1]['start_sec']:
            issues.append({
                'type': 'window_gap',
                'window_index': i,
                'gap_sec': windows[i+1]['start_sec'] - windows[i]['end_sec']
            })
    
    # 5. 检查单词文本匹配
    aligned_text = ' '.join([w['word'] for w in words])
    gt_words = ground_truth_text.lower().split()
    aligned_words = [w['word'].lower() for w in words]
    
    if len(gt_words) != len(aligned_words):
        issues.append({
            'type': 'word_count_mismatch',
            'ground_truth_count': len(gt_words),
            'aligned_count': len(aligned_words)
        })
    
    # 计算单词匹配率
    matches = sum(1 for g, a in zip(gt_words, aligned_words) if g == a)
    word_match_rate = matches / max(len(gt_words), len(aligned_words))
    
    return {
        'sample_id': sample_id,
        'n_issues': len(issues),
        'issues': issues,
        'word_match_rate': word_match_rate,
        'audio_coverage': coverage_ratio if audio_frames else 0,
        'vision_coverage': coverage_ratio_v if vision_frames else 0,
        'status': 'PASS' if len(issues) == 0 and word_match_rate > 0.8 else 'FAIL'
    }


def verify_typical_samples(
    timestamp_dir: str,
    manifest_xlsx: str,
    output_csv: str,
    sample_ids: list = None
):
    """
    批量核对典型样本。
    
    Args:
        timestamp_dir: 时间戳审计文件目录
        manifest_xlsx: 附件1 manifest（包含ground truth text）
        output_csv: 输出核对报告
        sample_ids: 要核对的样本ID列表（None则核对全部）
    """
    # 加载manifest (使用自定义加载器)
    data = load_label_xlsx(manifest_xlsx)
    
    # 兼容字典格式
    if isinstance(data, list):
        df = pd.DataFrame(data)
    else:
        df = data
    
    df['video_id'] = df['video_id'].astype(str)
    df['clip_id'] = df['clip_id'].astype(str)
    
    # 构建ground truth映射
    gt_map = {
        f"{row.video_id}$_${row.clip_id}": str(row.text)
        for _, row in df.iterrows()
    }
    
    # 如果没有指定样本，核对前10个
    if sample_ids is None:
        json_files = sorted(Path(timestamp_dir).glob('*.json'))[:10]
        sample_ids = [f.stem for f in json_files]
    
    # 逐个核对
    results = []
    for sample_id in sample_ids:
        json_path = Path(timestamp_dir) / f'{sample_id}.json'
        
        if not json_path.exists():
            print(f"⚠ Missing: {json_path}")
            continue
        
        gt_text = gt_map.get(sample_id, "")
        if not gt_text:
            print(f"⚠ No ground truth for {sample_id}")
            continue
        
        print(f"Verifying {sample_id}...")
        result = verify_sample_timestamps(sample_id, str(json_path), gt_text)
        results.append(result)
    
    # 保存报告
    summary = pd.DataFrame([
        {
            'sample_id': r['sample_id'],
            'status': r['status'],
            'n_issues': r['n_issues'],
            'word_match_rate': r['word_match_rate'],
            'audio_coverage': r['audio_coverage'],
            'vision_coverage': r['vision_coverage']
        }
        for r in results
    ])
    
    summary.to_csv(output_csv, index=False)
    
    # 打印统计
    print(f"\n✓ Verification complete: {output_csv}")
    print(f"  Total samples: {len(results)}")
    print(f"  PASS: {sum(1 for r in results if r['status'] == 'PASS')}")
    print(f"  FAIL: {sum(1 for r in results if r['status'] == 'FAIL')}")
    print(f"  Mean word match rate: {summary['word_match_rate'].mean():.2%}")
    print(f"  Mean audio coverage: {summary['audio_coverage'].mean():.2%}")
    print(f"  Mean vision coverage: {summary['vision_coverage'].mean():.2%}")
    
    # 保存详细问题
    detailed_json = str(Path(output_csv).with_suffix('.detailed.json'))
    with open(detailed_json, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"  Detailed issues: {detailed_json}")


def main():
    ap = argparse.ArgumentParser(
        description="验证时间戳质量的典型样本核对工具"
    )
    ap.add_argument('--timestamp-dir', required=True,
                    help='时间戳审计文件目录')
    ap.add_argument('--manifest', required=True,
                    help='附件1 manifest XLSX')
    ap.add_argument('--output', default='timestamp_verification.csv',
                    help='输出核对报告CSV')
    ap.add_argument('--sample-ids', nargs='+',
                    help='指定要核对的样本ID（可选）')
    args = ap.parse_args()
    
    verify_typical_samples(
        args.timestamp_dir,
        args.manifest,
        args.output,
        args.sample_ids
    )


if __name__ == '__main__':
    main()
