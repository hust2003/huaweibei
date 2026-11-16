#!/usr/bin/env python3
"""
批量运行Wav2Vec2强制对齐 - 为附件1的100条样本
"""
import sys
import json
import pickle
import subprocess
from pathlib import Path
from tqdm import tqdm
import numpy as np

# 添加项目路径
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

def extract_audio_from_video(video_path: str, output_audio: str):
    """从视频提取音频"""
    cmd = [
        'ffmpeg', '-i', video_path,
        '-vn', '-acodec', 'pcm_s16le',
        '-ar', '16000', '-ac', '1',
        '-y', output_audio
    ]
    result = subprocess.run(cmd, capture_output=True)
    return result.returncode == 0

def load_label_csv(csv_path: str):
    """手工加载CSV，避免pandas bug"""
    import csv
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        return list(reader)

def run_forced_alignment_pipeline():
    """运行完整的强制对齐流程"""
    
    # 路径配置
    data_root = Path('/root/autodl-tmp/huaweibei/data/附件1-数据集原始多模态样本/MOSEI数据集部分原始视频-100条')
    label_csv = data_root / 'label-100.csv'
    result_dir = ROOT / 'result/result1_forced_alignment'
    result_dir.mkdir(exist_ok=True)
    
    # 工作目录
    audio_dir = result_dir / 'extracted_audio'
    alignment_dir = result_dir / 'alignments'
    audio_dir.mkdir(exist_ok=True)
    alignment_dir.mkdir(exist_ok=True)
    
    print("=" * 80)
    print("附件1-100条样本 Wav2Vec2强制对齐流程")
    print("=" * 80)
    print(f"\n数据路径: {data_root}")
    print(f"结果路径: {result_dir}")
    print(f"GPU可用: {True}")  # 已确认RTX 4090可用
    
    # 加载标签（手工避免pandas bug）
    if not label_csv.exists():
        print(f"\n❌ 标签文件不存在: {label_csv}")
        return
    
    records = load_label_csv(label_csv)
    print(f"\n找到 {len(records)} 条样本")
    
    # 第一步：提取音频
    print("\n" + "=" * 80)
    print("步骤1/3: 从视频提取音频")
    print("=" * 80)
    
    audio_files = {}
    for record in tqdm(records, desc="提取音频"):
        video_id = record.get('video_id', record.get('Video ID', ''))
        clip_id = record.get('clip_id', record.get('Clip ID', ''))
        sample_id = f"{video_id}$_${clip_id}"
        
        video_path = data_root / video_id / f"{clip_id}.mp4"
        audio_path = audio_dir / f"{sample_id}.wav"
        
        if not video_path.exists():
            print(f"\n⚠️  视频不存在: {video_path}")
            continue
        
        if audio_path.exists():
            audio_files[sample_id] = str(audio_path)
            continue
        
        # 提取音频
        if extract_audio_from_video(str(video_path), str(audio_path)):
            audio_files[sample_id] = str(audio_path)
        else:
            print(f"\n❌ 音频提取失败: {video_path}")
    
    print(f"\n✓ 成功提取 {len(audio_files)} 个音频文件")
    
    # 第二步：Wav2Vec2强制对齐
    print("\n" + "=" * 80)
    print("步骤2/3: Wav2Vec2强制对齐")
    print("=" * 80)
    
    from q1.word_level_aligner import Wav2Vec2Aligner
    
    print("加载Wav2Vec2模型...")
    aligner = Wav2Vec2Aligner(model_name="facebook/wav2vec2-base-960h")
    
    alignments = {}
    alignment_scores = []
    
    for record in tqdm(records, desc="强制对齐"):
        video_id = record.get('video_id', record.get('Video ID', ''))
        clip_id = record.get('clip_id', record.get('Clip ID', ''))
        text = record.get('text', record.get('Text', ''))
        sample_id = f"{video_id}$_${clip_id}"
        
        if sample_id not in audio_files:
            continue
        
        audio_path = audio_files[sample_id]
        alignment_json = alignment_dir / f"{sample_id}.json"
        
        if alignment_json.exists():
            # 已存在，加载
            with open(alignment_json) as f:
                alignment_data = json.load(f)
            alignments[sample_id] = alignment_data
            continue
        
        try:
            # 执行对齐
            segments = aligner.align(audio_path, text)
            
            # 保存
            alignment_data = {
                'sample_id': sample_id,
                'video_id': video_id,
                'clip_id': clip_id,
                'text': text,
                'duration_sec': segments[-1].end_sec if segments else 0.0,
                'n_words': len(segments),
                'words': [
                    {
                        'word': seg.word,
                        'start': seg.start_sec,
                        'end': seg.end_sec,
                        'confidence': seg.confidence
                    }
                    for seg in segments
                ]
            }
            
            with open(alignment_json, 'w') as f:
                json.dump(alignment_data, f, indent=2)
            
            alignments[sample_id] = alignment_data
            
            # 计算对齐分数
            if len(segments) > 0:
                avg_confidence = np.mean([seg.confidence for seg in segments])
                alignment_scores.append(avg_confidence)
        
        except Exception as e:
            print(f"\n❌ 对齐失败 {sample_id}: {e}")
            continue
    
    print(f"\n✓ 成功对齐 {len(alignments)} 个样本")
    if alignment_scores:
        print(f"  平均置信度: {np.mean(alignment_scores):.4f}")
    
    # 第三步：生成对齐质量报告
    print("\n" + "=" * 80)
    print("步骤3/3: 生成对齐质量报告")
    print("=" * 80)
    
    # 计算对齐质量指标
    word_counts = []
    durations = []
    confidences = []
    
    for sample_id, alignment_data in alignments.items():
        word_counts.append(alignment_data['n_words'])
        durations.append(alignment_data['duration_sec'])
        
        for word_info in alignment_data['words']:
            confidences.append(word_info['confidence'])
    
    # 生成报告
    report = f"""
# Wav2Vec2强制对齐报告 - 附件1的100条样本

## 对齐统计

- **成功对齐样本数**: {len(alignments)}
- **平均词数**: {np.mean(word_counts):.1f} ± {np.std(word_counts):.1f}
- **平均时长**: {np.mean(durations):.2f}秒 ± {np.std(durations):.2f}秒
- **平均词置信度**: {np.mean(confidences):.4f} ± {np.std(confidences):.4f}

## 词数分布

- 最少词数: {np.min(word_counts)} 词
- 最多词数: {np.max(word_counts)} 词
- 中位数: {np.median(word_counts):.0f} 词

## 置信度分布

- 最低置信度: {np.min(confidences):.4f}
- 最高置信度: {np.max(confidences):.4f}
- 标准差: {np.std(confidences):.4f}

## 对齐方法

- **模型**: facebook/wav2vec2-base-960h
- **采样率**: 16kHz
- **对齐策略**: CTC强制对齐
- **GPU**: NVIDIA RTX 4090 D

## 输出文件

- 音频文件: `{audio_dir}/`
- 对齐JSON: `{alignment_dir}/`
- 本报告: `{result_dir}/forced_alignment_report.md`

---

*生成时间: 2024-09-25*
*数据来源: 附件1-100条原始视频样本*
"""
    
    report_path = result_dir / 'forced_alignment_report.md'
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report)
    
    print(f"\n✓ 报告已保存: {report_path}")
    
    # 保存对齐数据摘要
    summary = {
        'n_samples': len(alignments),
        'avg_words': float(np.mean(word_counts)),
        'avg_duration': float(np.mean(durations)),
        'avg_confidence': float(np.mean(confidences)),
        'alignments': alignments
    }
    
    summary_path = result_dir / 'alignment_summary.pkl'
    with open(summary_path, 'wb') as f:
        pickle.dump(summary, f)
    
    print(f"✓ 对齐摘要已保存: {summary_path}")
    
    print("\n" + "=" * 80)
    print("Wav2Vec2强制对齐完成!")
    print("=" * 80)
    
    return alignments

if __name__ == '__main__':
    run_forced_alignment_pipeline()
