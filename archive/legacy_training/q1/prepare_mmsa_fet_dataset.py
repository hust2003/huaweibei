#!/usr/bin/env python3
"""
准备MMSA-FET特征提取所需的数据集格式
将附件1的视频和标签转换为MMSA-FET兼容的目录结构
"""
import argparse
import shutil
import sys
from pathlib import Path
import pandas as pd


def prepare_mmsa_fet_dataset(video_root, label_xlsx, output_dir):
    """
    准备MMSA-FET数据集
    
    Args:
        video_root: 视频根目录
        label_xlsx: 标签Excel文件
        output_dir: 输出目录
    """
    video_root = Path(video_root)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 读取标签
    df = pd.read_excel(label_xlsx, dtype={'video_id': str, 'clip_id': str})
    print(f"Loaded {len(df)} samples from {label_xlsx}")
    
    # 创建输出目录结构
    video_out = output_dir / 'Raw'
    video_out.mkdir(exist_ok=True)
    
    # 复制视频文件
    copied = 0
    missing = 0
    
    for idx, row in df.iterrows():
        video_id = str(row['video_id'])
        clip_id = str(row['clip_id'])
        
        # 源视频路径
        src_video = video_root / video_id / f'{clip_id}.mp4'
        
        # 目标路径 - 使用sample_id作为文件名
        sample_id = f'{video_id}$_${clip_id}'
        dst_video = video_out / f'{sample_id}.mp4'
        
        if src_video.exists():
            shutil.copy2(src_video, dst_video)
            copied += 1
        else:
            print(f"Warning: Video not found: {src_video}")
            missing += 1
    
    print(f"\n=== Dataset Preparation Summary ===")
    print(f"Total samples: {len(df)}")
    print(f"Videos copied: {copied}")
    print(f"Videos missing: {missing}")
    print(f"Output directory: {output_dir}")
    
    # 保存标签文件
    label_out = output_dir / 'labels.csv'
    
    # 创建MMSA-FET格式的标签文件
    mmsa_labels = []
    for idx, row in df.iterrows():
        video_id = str(row['video_id'])
        clip_id = str(row['clip_id'])
        sample_id = f'{video_id}$_${clip_id}'
        
        mmsa_labels.append({
            'id': sample_id,
            'text': str(row['text']),
            'label': float(row['label']),
            'annotation': str(row['annotation']),
        })
    
    pd.DataFrame(mmsa_labels).to_csv(label_out, index=False)
    print(f"Saved labels to: {label_out}")
    
    return copied


def main():
    parser = argparse.ArgumentParser(description='Prepare MMSA-FET dataset')
    parser.add_argument('--video-root', required=True, help='Root directory containing videos')
    parser.add_argument('--label-xlsx', required=True, help='Label Excel file')
    parser.add_argument('--out', required=True, help='Output directory')
    
    args = parser.parse_args()
    
    copied = prepare_mmsa_fet_dataset(args.video_root, args.label_xlsx, args.out)
    
    if copied == 0:
        print("\nError: No videos were copied. Please check paths.")
        return 1
    
    print("\n✓ Dataset preparation completed successfully")
    return 0


if __name__ == '__main__':
    sys.exit(main())
