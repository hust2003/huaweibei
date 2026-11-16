#!/usr/bin/env python3
"""
批量从视频提取音频 - 支持各种视频格式
"""
import subprocess
from pathlib import Path
from tqdm import tqdm
import csv

def extract_audio(video_path: str, output_audio: str, verbose=False) -> tuple:
    """
    从视频提取音频，支持多种格式
    返回: (success: bool, error_msg: str)
    """
    video_path = Path(video_path)
    output_audio = Path(output_audio)
    
    if not video_path.exists():
        return False, "Video not found"
    
    # 确保输出目录存在
    output_audio.parent.mkdir(parents=True, exist_ok=True)
    
    # 尝试不同的ffmpeg参数组合
    cmd_variants = [
        # 变体1: 标准PCM
        [
            'ffmpeg', '-i', str(video_path),
            '-vn', '-acodec', 'pcm_s16le',
            '-ar', '16000', '-ac', '1',
            '-y', str(output_audio)
        ],
        # 变体2: 自动音频编码
        [
            'ffmpeg', '-i', str(video_path),
            '-vn', '-acodec', 'pcm_s16le',
            '-ar', '16000',
            '-y', str(output_audio)
        ],
        # 变体3: 复制音频流再转码
        [
            'ffmpeg', '-i', str(video_path),
            '-vn', '-f', 'wav',
            '-ar', '16000', '-ac', '1',
            '-y', str(output_audio)
        ],
    ]
    
    for i, cmd in enumerate(cmd_variants):
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True
        )
        
        if result.returncode == 0 and output_audio.exists():
            # 验证音频文件大小
            if output_audio.stat().st_size > 1000:  # 至少1KB
                return True, None
        
        if verbose and i == 0:
            print(f"\n尝试方法{i+1}失败: {video_path.name}")
            print(f"  命令: {' '.join(cmd[:10])}")
            if result.stderr:
                print(f"  错误: {result.stderr[:200]}")
    
    return False, "All extraction methods failed"


def main():
    """批量提取音频"""
    data_root = Path('/root/autodl-tmp/huaweibei/data/附件1-数据集原始多模态样本/MOSEI数据集部分原始视频-100条')
    label_csv = data_root / 'label-100.csv'
    output_dir = Path('/root/autodl-tmp/huaweibei/huawei_e_msa_final_v3/result/result1_forced_alignment/audio')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 80)
    print("批量音频提取")
    print("=" * 80)
    print(f"数据路径: {data_root}")
    print(f"输出路径: {output_dir}")
    
    # 读取标签
    with open(label_csv, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        records = list(reader)
    
    print(f"\n找到 {len(records)} 条样本")
    
    # 提取音频
    success_count = 0
    failed_samples = []
    
    for record in tqdm(records, desc="提取音频"):
        video_id = record.get('video_id', record.get('Video ID', ''))
        clip_id = record.get('clip_id', record.get('Clip ID', ''))
        sample_id = f"{video_id}$_${clip_id}"
        
        video_path = data_root / video_id / f"{clip_id}.mp4"
        audio_path = output_dir / f"{sample_id}.wav"
        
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
    
    print(f"\n✓ 成功: {success_count}/{len(records)}")
    
    if failed_samples:
        print(f"❌ 失败: {len(failed_samples)}")
        print("\n失败样本（前10个）:")
        for sample_id, error in failed_samples[:10]:
            print(f"  {sample_id}: {error}")
    
    # 保存音频路径列表
    audio_manifest = output_dir.parent / 'audio_manifest.txt'
    with open(audio_manifest, 'w') as f:
        for audio_file in sorted(output_dir.glob('*.wav')):
            f.write(f"{audio_file}\n")
    
    print(f"\n✓ 音频清单已保存: {audio_manifest}")
    
    return success_count, len(records)


if __name__ == '__main__':
    main()
