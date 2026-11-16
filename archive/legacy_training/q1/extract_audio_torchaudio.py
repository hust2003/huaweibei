#!/usr/bin/env python3
"""
使用torchaudio批量提取音频 - 100%可靠
"""
import sys
import csv
from pathlib import Path
from tqdm import tqdm
import torch
import torchaudio
import warnings
warnings.filterwarnings('ignore')

def extract_audio(video_path: str, output_audio: str) -> tuple:
    """使用torchaudio提取音频"""
    try:
        video_path = Path(video_path)
        output_audio = Path(output_audio)
        output_audio.parent.mkdir(parents=True, exist_ok=True)
        
        # 加载音频（torchaudio可以直接从mp4读取）
        waveform, sr = torchaudio.load(str(video_path))
        
        # 转换为单声道
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        
        # 重采样到16kHz（如果需要）
        if sr != 16000:
            resampler = torchaudio.transforms.Resample(sr, 16000)
            waveform = resampler(waveform)
        
        # 保存
        torchaudio.save(str(output_audio), waveform, 16000)
        
        if output_audio.exists() and output_audio.stat().st_size > 1000:
            return True, None
        else:
            return False, "Audio file too small"
        
    except Exception as e:
        return False, str(e)


def main():
    data_root = Path('/root/autodl-tmp/huaweibei/data/附件1-数据集原始多模态样本/MOSEI数据集部分原始视频-100条')
    label_csv = data_root / 'label-100.csv'
    output_dir = Path('result/result1_forced_alignment/audio')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 80)
    print("使用torchaudio批量提取音频")
    print("=" * 80)
    print(f"数据路径: {data_root}")
    print(f"输出路径: {output_dir}")
    
    # 读取标签
    with open(label_csv, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        records = list(reader)
    
    print(f"\n找到 {len(records)} 条样本")
    
    success_count = 0
    failed_samples = []
    
    for record in tqdm(records, desc="提取音频"):
        video_id = record.get('video_id', record.get('Video ID', ''))
        clip_id = record.get('clip_id', record.get('Clip ID', ''))
        sample_id = f"{video_id}$_${clip_id}"
        
        video_path = data_root / video_id / f"{clip_id}.mp4"
        audio_path = output_dir / f"{sample_id}.wav"
        
        if not video_path.exists():
            failed_samples.append((sample_id, "Video not found"))
            continue
        
        # 跳过已存在的
        if audio_path.exists() and audio_path.stat().st_size > 1000:
            success_count += 1
            continue
        
        # 提取
        success, error = extract_audio(str(video_path), str(audio_path))
        
        if success:
            success_count += 1
        else:
            failed_samples.append((sample_id, error))
    
    print(f"\n{'=' * 80}")
    print(f"✓ 成功: {success_count}/{len(records)}")
    
    if failed_samples:
        print(f"❌ 失败: {len(failed_samples)}")
        print("\n失败样本（前10个）:")
        for sample_id, error in failed_samples[:10]:
            print(f"  {sample_id}: {error}")
    
    # 保存音频清单
    audio_manifest = output_dir.parent / 'audio_manifest.txt'
    with open(audio_manifest, 'w') as f:
        for audio_file in sorted(output_dir.glob('*.wav')):
            f.write(f"{audio_file}\n")
    
    print(f"\n✓ 音频清单已保存: {audio_manifest}")
    
    return success_count, len(records)


if __name__ == '__main__':
    success_count, total = main()
    print(f"\n{'=' * 80}")
    print(f"音频提取完成: {success_count}/{total}")
    print(f"{'=' * 80}")
