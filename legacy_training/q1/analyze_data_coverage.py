#!/usr/bin/env python3
"""
P0-1 & P0-2: 补全问题1数据覆盖率统计和可视化
"""
import os
import sys
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def analyze_data_coverage(project_root):
    """分析数据覆盖率"""
    
    # 读取特征摘要数据
    feature_path = project_root / 'result/result1/feature_summary_100.csv'
    df_features = pd.read_csv(feature_path)
    
    print("="*60)
    print("数据覆盖率统计分析")
    print("="*60)
    
    # 从长格式转换为宽格式进行分析
    # 每个sample_id有三行（text, audio, vision）
    samples = df_features.groupby('sample_id')
    
    # 构建分析数据框
    analysis_data = []
    for sample_id, group in samples:
        row = {'sample_id': sample_id}
        
        # 获取第一行的共同属性
        row['video_id'] = group.iloc[0]['video_id']
        row['annotation'] = group.iloc[0]['annotation']
        row['regression_label'] = group.iloc[0]['regression_label']
        
        # 提取每个模态的信息
        for _, feat_row in group.iterrows():
            modality = feat_row['modality']
            row[f'{modality}_length'] = feat_row['effective_length']
            row[f'{modality}_max_len'] = feat_row['normalized_length']
            row[f'{modality}_padding_rate'] = feat_row['padding_rate']
            row[f'{modality}_valid'] = feat_row['extraction_success']
        
        analysis_data.append(row)
    
    df = pd.DataFrame(analysis_data)
    
    # 映射标签
    label_map = {'Negative': 0, 'Neutral': 1, 'Positive': 2}
    df['label'] = df['annotation'].map(label_map)
    
    # 1. 模态有效性统计
    modality_stats = {
        'text': {
            'total_samples': len(df),
            'valid_samples': int(df['text_valid'].sum()),
            'valid_rate': float(df['text_valid'].mean()),
            'avg_length': float(df[df['text_valid']]['text_length'].mean()),
        },
        'audio': {
            'total_samples': len(df),
            'valid_samples': int(df['audio_valid'].sum()),
            'valid_rate': float(df['audio_valid'].mean()),
            'avg_length': float(df[df['audio_valid']]['audio_length'].mean()),
        },
        'vision': {
            'total_samples': len(df),
            'valid_samples': int(df['vision_valid'].sum()),
            'valid_rate': float(df['vision_valid'].mean()),
            'avg_length': float(df[df['vision_valid']]['vision_length'].mean()),
        }
    }
    
    print("\n模态有效性统计:")
    for modality, stats in modality_stats.items():
        print(f"  {modality.upper()}:")
        print(f"    Valid samples: {stats['valid_samples']}/{stats['total_samples']}")
        print(f"    Valid rate: {stats['valid_rate']*100:.2f}%")
        print(f"    Avg length (when valid): {stats['avg_length']:.2f}")
    
    # 2. 多模态组合统计
    df['all_valid'] = df['text_valid'] & df['audio_valid'] & df['vision_valid']
    df['text_audio'] = df['text_valid'] & df['audio_valid']
    df['text_vision'] = df['text_valid'] & df['vision_valid']
    df['audio_vision'] = df['audio_valid'] & df['vision_valid']
    df['text_only'] = df['text_valid'] & ~df['audio_valid'] & ~df['vision_valid']
    df['audio_only'] = ~df['text_valid'] & df['audio_valid'] & ~df['vision_valid']
    df['vision_only'] = ~df['text_valid'] & ~df['audio_valid'] & df['vision_valid']
    
    combination_stats = {
        'all_three_modalities': df['all_valid'].sum(),
        'text_audio_only': (df['text_audio'] & ~df['vision_valid']).sum(),
        'text_vision_only': (df['text_vision'] & ~df['audio_valid']).sum(),
        'audio_vision_only': (df['audio_vision'] & ~df['text_valid']).sum(),
        'text_only': df['text_only'].sum(),
        'audio_only': df['audio_only'].sum(),
        'vision_only': df['vision_only'].sum(),
        'none_valid': (~df['text_valid'] & ~df['audio_valid'] & ~df['vision_valid']).sum(),
    }
    
    print("\n多模态组合统计:")
    for combo, count in combination_stats.items():
        print(f"  {combo}: {count} ({count/len(df)*100:.2f}%)")
    
    # 3. 填充率统计
    padding_stats = {
        'text_padding_rate': df['text_padding_rate'].mean(),
        'audio_padding_rate': df['audio_padding_rate'].mean(),
        'vision_padding_rate': df['vision_padding_rate'].mean(),
    }
    
    print("\n平均填充率:")
    for modality, rate in padding_stats.items():
        print(f"  {modality}: {rate*100:.2f}%")
    
    # 4. 情感标签分布
    label_dist = df['label'].value_counts().sort_index()
    print("\n情感标签分布:")
    for label, count in label_dist.items():
        print(f"  Label {label}: {count} ({count/len(df)*100:.2f}%)")
    
    # 保存统计结果
    coverage_stats = {
        'modality_stats': modality_stats,
        'combination_stats': combination_stats,
        'padding_stats': padding_stats,
        'label_distribution': label_dist.to_dict(),
        'total_samples': len(df),
    }
    
    stats_path = project_root / 'result/result1/data_coverage_statistics.json'
    with open(stats_path, 'w') as f:
        # 转换numpy类型为python类型
        def convert(obj):
            if isinstance(obj, (np.integer, np.floating)):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, dict):
                return {k: convert(v) for k, v in obj.items()}
            return obj
        
        json.dump(convert(coverage_stats), f, indent=2)
    
    print(f"\n✓ Saved: {stats_path}")
    
    # 生成文本摘要
    summary_lines = []
    summary_lines.append("="*60)
    summary_lines.append("数据覆盖率统计摘要")
    summary_lines.append("="*60)
    summary_lines.append("")
    summary_lines.append(f"总样本数: {len(df)}")
    summary_lines.append("")
    summary_lines.append("模态有效率:")
    summary_lines.append(f"  Text:   {modality_stats['text']['valid_rate']*100:.2f}%")
    summary_lines.append(f"  Audio:  {modality_stats['audio']['valid_rate']*100:.2f}%")
    summary_lines.append(f"  Vision: {modality_stats['vision']['valid_rate']*100:.2f}%")
    summary_lines.append("")
    summary_lines.append("多模态完整度:")
    summary_lines.append(f"  全部三模态有效: {df['all_valid'].sum()} ({df['all_valid'].mean()*100:.2f}%)")
    summary_lines.append("")
    summary_lines.append("平均填充率:")
    summary_lines.append(f"  Text:   {padding_stats['text_padding_rate']*100:.2f}%")
    summary_lines.append(f"  Audio:  {padding_stats['audio_padding_rate']*100:.2f}%")
    summary_lines.append(f"  Vision: {padding_stats['vision_padding_rate']*100:.2f}%")
    summary_lines.append("="*60)
    
    summary_path = project_root / 'result/result1/modality_coverage_summary.txt'
    with open(summary_path, 'w') as f:
        f.write('\n'.join(summary_lines))
    
    print(f"✓ Saved: {summary_path}")
    
    return df, coverage_stats

def plot_modality_coverage_heatmap(df, output_dir):
    """绘制模态覆盖率热图"""
    
    # 创建覆盖率矩阵
    coverage_matrix = []
    for _, row in df.iterrows():
        coverage_matrix.append([
            1 if row['text_valid'] else 0,
            1 if row['audio_valid'] else 0,
            1 if row['vision_valid'] else 0,
        ])
    
    coverage_matrix = np.array(coverage_matrix[:50])  # 显示前50个样本
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    sns.heatmap(coverage_matrix.T, 
                cmap=['#ffcccc', '#66cc66'],
                cbar_kws={'label': 'Valid (1) / Invalid (0)'},
                yticklabels=['Text', 'Audio', 'Vision'],
                xticklabels=[f'S{i+1}' for i in range(len(coverage_matrix))],
                ax=ax)
    
    ax.set_xlabel('Sample Index')
    ax.set_ylabel('Modality')
    ax.set_title('Modality Valid Coverage Heatmap (First 50 Samples)')
    
    plt.tight_layout()
    plt.savefig(output_dir / 'modality_valid_coverage_heatmap.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("✓ Generated modality_valid_coverage_heatmap.png")

def plot_effective_length_distribution(df, output_dir):
    """绘制有效长度分布"""
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    modalities = ['text', 'audio', 'vision']
    colors = ['steelblue', 'coral', 'mediumseagreen']
    
    for i, (mod, color) in enumerate(zip(modalities, colors)):
        valid_mask = df[f'{mod}_valid']
        lengths = df[valid_mask][f'{mod}_length']
        
        axes[i].hist(lengths, bins=30, color=color, alpha=0.7, edgecolor='black')
        axes[i].axvline(lengths.mean(), color='red', linestyle='--', linewidth=2, 
                       label=f'Mean: {lengths.mean():.1f}')
        axes[i].set_xlabel('Effective Length')
        axes[i].set_ylabel('Frequency')
        axes[i].set_title(f'{mod.upper()} Effective Length Distribution')
        axes[i].legend()
        axes[i].grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'effective_length_distribution.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("✓ Generated effective_length_distribution.png")

def plot_padding_rate_distribution(df, output_dir):
    """绘制填充率分布"""
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    modalities = ['text', 'audio', 'vision']
    colors = ['steelblue', 'coral', 'mediumseagreen']
    
    for i, (mod, color) in enumerate(zip(modalities, colors)):
        padding_rates = df[f'{mod}_padding_rate'] * 100
        
        axes[i].hist(padding_rates, bins=30, color=color, alpha=0.7, edgecolor='black')
        axes[i].axvline(padding_rates.mean(), color='red', linestyle='--', linewidth=2, 
                       label=f'Mean: {padding_rates.mean():.1f}%')
        axes[i].set_xlabel('Padding Rate (%)')
        axes[i].set_ylabel('Frequency')
        axes[i].set_title(f'{mod.upper()} Padding Rate Distribution')
        axes[i].legend()
        axes[i].grid(alpha=0.3)
        axes[i].set_xlim([0, 100])
    
    plt.tight_layout()
    plt.savefig(output_dir / 'padding_rate_distribution.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("✓ Generated padding_rate_distribution.png")

def plot_typical_alignment_examples(df, output_dir):
    """绘制典型对齐示例"""
    
    # 为每个情感类别选择一个示例
    for label in [0, 1, 2]:
        label_name = ['Negative', 'Neutral', 'Positive'][label]
        
        # 选择一个该标签且三模态都有效的样本
        candidates = df[(df['label'] == label) & 
                       df['text_valid'] & 
                       df['audio_valid'] & 
                       df['vision_valid']]
        
        if len(candidates) == 0:
            continue
        
        sample = candidates.iloc[0]
        
        fig, axes = plt.subplots(3, 1, figsize=(12, 8))
        
        # Text
        text_len = int(sample['text_length'])
        text_pad = int(sample['text_max_len'] - text_len)
        axes[0].barh([0], [text_len], color='steelblue', label='Effective')
        axes[0].barh([0], [text_pad], left=[text_len], color='lightgray', label='Padding')
        axes[0].set_xlim([0, sample['text_max_len']])
        axes[0].set_ylim([-0.5, 0.5])
        axes[0].set_yticks([])
        axes[0].set_xlabel('Text Sequence Length')
        axes[0].set_title(f'Text: {text_len}/{int(sample["text_max_len"])} '
                         f'({sample["text_padding_rate"]*100:.1f}% padding)')
        axes[0].legend(loc='upper right')
        axes[0].grid(axis='x', alpha=0.3)
        
        # Audio
        audio_len = int(sample['audio_length'])
        audio_pad = int(sample['audio_max_len'] - audio_len)
        axes[1].barh([0], [audio_len], color='coral', label='Effective')
        axes[1].barh([0], [audio_pad], left=[audio_len], color='lightgray', label='Padding')
        axes[1].set_xlim([0, sample['audio_max_len']])
        axes[1].set_ylim([-0.5, 0.5])
        axes[1].set_yticks([])
        axes[1].set_xlabel('Audio Sequence Length')
        axes[1].set_title(f'Audio: {audio_len}/{int(sample["audio_max_len"])} '
                         f'({sample["audio_padding_rate"]*100:.1f}% padding)')
        axes[1].legend(loc='upper right')
        axes[1].grid(axis='x', alpha=0.3)
        
        # Vision
        vision_len = int(sample['vision_length'])
        vision_pad = int(sample['vision_max_len'] - vision_len)
        axes[2].barh([0], [vision_len], color='mediumseagreen', label='Effective')
        axes[2].barh([0], [vision_pad], left=[vision_len], color='lightgray', label='Padding')
        axes[2].set_xlim([0, sample['vision_max_len']])
        axes[2].set_ylim([-0.5, 0.5])
        axes[2].set_yticks([])
        axes[2].set_xlabel('Vision Sequence Length')
        axes[2].set_title(f'Vision: {vision_len}/{int(sample["vision_max_len"])} '
                         f'({sample["vision_padding_rate"]*100:.1f}% padding)')
        axes[2].legend(loc='upper right')
        axes[2].grid(axis='x', alpha=0.3)
        
        fig.suptitle(f'Typical Alignment Example: {label_name} Sentiment (ID: {sample["video_id"]})', 
                    fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        filename = f'typical_alignment_{label_name.lower()}.png'
        plt.savefig(output_dir / filename, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"✓ Generated {filename}")

def main():
    project_root = Path(__file__).parent.parent
    output_dir = project_root / 'result/result1'
    
    print("=== Generating P0-1 & P0-2: Data Coverage Analysis ===\n")
    
    # P0-1: 统计分析
    df, stats = analyze_data_coverage(project_root)
    
    # P0-2: 可视化
    plot_modality_coverage_heatmap(df, output_dir)
    plot_effective_length_distribution(df, output_dir)
    plot_padding_rate_distribution(df, output_dir)
    plot_typical_alignment_examples(df, output_dir)
    
    print("\n✓ P0-1 & P0-2 completed successfully")
    return 0

if __name__ == '__main__':
    sys.exit(main())
