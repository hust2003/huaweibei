#!/usr/bin/env python3
"""
P0-2: 问题1新增覆盖率/有效长度/padding图表
"""
import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def plot_modality_coverage_heatmap(df_wide, output_dir):
    """模态有效覆盖率热力图"""
    fig, ax = plt.subplots(figsize=(10, 14))
    
    # 准备数据：100个样本 × 3个模态
    coverage_matrix = df_wide[['text_effective_length', 'audio_effective_length', 
                                'vision_effective_length']].values / 50.0
    
    # 绘制热力图
    im = ax.imshow(coverage_matrix, aspect='auto', cmap='YlGn', vmin=0, vmax=1)
    
    ax.set_xlabel('Modality')
    ax.set_ylabel('Sample Index')
    ax.set_title('Modality Valid Coverage Heatmap (100 Samples)')
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(['Text', 'Audio', 'Vision'])
    ax.set_yticks(range(0, 100, 10))
    ax.set_yticklabels(range(0, 100, 10))
    
    # 添加colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Effective Coverage (0-1)')
    
    plt.tight_layout()
    plt.savefig(output_dir / 'modality_valid_coverage_heatmap.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✓ Generated modality_valid_coverage_heatmap.png")

def plot_effective_length_distribution(df_wide, output_dir):
    """有效长度分布"""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    modalities = [
        ('text_effective_length', 'Text', axes[0]),
        ('audio_effective_length', 'Audio', axes[1]),
        ('vision_effective_length', 'Vision', axes[2]),
    ]
    
    for col, name, ax in modalities:
        data = df_wide[col]
        
        # Violin plot
        parts = ax.violinplot([data], positions=[0], showmeans=True, showmedians=True)
        
        # Box plot overlay
        bp = ax.boxplot([data], positions=[0], widths=0.3, patch_artist=True,
                        boxprops=dict(facecolor='lightblue', alpha=0.5))
        
        ax.set_ylabel('Effective Length')
        ax.set_title(f'{name} Effective Length Distribution')
        ax.set_xticks([])
        ax.grid(axis='y', alpha=0.3)
        
        # 添加统计信息
        mean_val = data.mean()
        median_val = data.median()
        ax.text(0.05, 0.95, f'Mean: {mean_val:.1f}\nMedian: {median_val:.1f}',
                transform=ax.transAxes, va='top', fontsize=9,
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig(output_dir / 'effective_length_distribution.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✓ Generated effective_length_distribution.png")

def plot_padding_rate_distribution(df_wide, output_dir):
    """Padding比例分布"""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    modalities = [
        ('text_padding_rate', 'Text', axes[0]),
        ('audio_padding_rate', 'Audio', axes[1]),
        ('vision_padding_rate', 'Vision', axes[2]),
    ]
    
    for col, name, ax in modalities:
        data = df_wide[col]
        
        # Histogram
        ax.hist(data, bins=20, color='coral', alpha=0.7, edgecolor='black')
        ax.set_xlabel('Padding Rate')
        ax.set_ylabel('Frequency')
        ax.set_title(f'{name} Padding Rate Distribution')
        ax.grid(axis='y', alpha=0.3)
        
        # 添加统计信息
        mean_val = data.mean()
        median_val = data.median()
        ax.axvline(mean_val, color='red', linestyle='--', linewidth=2, label=f'Mean: {mean_val:.3f}')
        ax.axvline(median_val, color='blue', linestyle='--', linewidth=2, label=f'Median: {median_val:.3f}')
        ax.legend()
    
    plt.tight_layout()
    plt.savefig(output_dir / 'padding_rate_distribution.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✓ Generated padding_rate_distribution.png")

def plot_typical_alignment_by_polarity(df_wide, manifest_df, output_dir):
    """按极性绘制典型对齐样本"""
    
    # 合并数据
    merged = df_wide.merge(manifest_df[['sample_id', 'annotation', 'label']], on='sample_id')
    
    # 选择典型样本
    polarities = {
        'Positive': merged[merged['annotation'] == 'Positive'].iloc[0] if len(merged[merged['annotation'] == 'Positive']) > 0 else None,
        'Neutral': merged[merged['annotation'] == 'Neutral'].iloc[0] if len(merged[merged['annotation'] == 'Neutral']) > 0 else None,
        'Negative': merged[merged['annotation'] == 'Negative'].iloc[0] if len(merged[merged['annotation'] == 'Negative']) > 0 else None,
    }
    
    for polarity, sample in polarities.items():
        if sample is None:
            continue
        
        fig, axes = plt.subplots(3, 1, figsize=(12, 8))
        
        sample_id = str(sample['sample_id']).replace('$', '-').replace('_', '-')
        
        # 模拟序列位置（实际应该读取真实特征）
        text_len = int(sample['text_effective_length'])
        audio_len = int(sample['audio_effective_length'])
        vision_len = int(sample['vision_effective_length'])
        
        # Text
        axes[0].barh(0, text_len, height=0.5, color='steelblue', alpha=0.7, label='Effective')
        if text_len < 50:
            axes[0].barh(0, 50-text_len, left=text_len, height=0.5, color='lightgray', alpha=0.5, label='Padding')
        axes[0].set_xlim(0, 50)
        axes[0].set_ylim(-0.5, 0.5)
        axes[0].set_xlabel('Position')
        axes[0].set_ylabel('Text')
        axes[0].legend(loc='upper right')
        axes[0].set_title(f'Sample: {sample_id} | Polarity: {polarity} | Regression: {sample["label"]:.2f}', fontsize=10)
        
        # Audio
        axes[1].barh(0, audio_len, height=0.5, color='coral', alpha=0.7, label='Effective')
        if audio_len < 50:
            axes[1].barh(0, 50-audio_len, left=audio_len, height=0.5, color='lightgray', alpha=0.5, label='Padding')
        axes[1].set_xlim(0, 50)
        axes[1].set_ylim(-0.5, 0.5)
        axes[1].set_xlabel('Position')
        axes[1].set_ylabel('Audio')
        axes[1].legend(loc='upper right')
        
        # Vision
        axes[2].barh(0, vision_len, height=0.5, color='mediumseagreen', alpha=0.7, label='Effective')
        if vision_len < 50:
            axes[2].barh(0, 50-vision_len, left=vision_len, height=0.5, color='lightgray', alpha=0.5, label='Padding')
        axes[2].set_xlim(0, 50)
        axes[2].set_ylim(-0.5, 0.5)
        axes[2].set_xlabel('Position')
        axes[2].set_ylabel('Vision')
        axes[2].legend(loc='upper right')
        
        plt.tight_layout()
        filename = f'typical_alignment_{polarity.lower()}.png'
        plt.savefig(output_dir / filename, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"✓ Generated {filename}")

def main():
    project_root = Path(__file__).parent.parent
    result_dir = project_root / 'result' / 'result1'
    figures_dir = result_dir / 'figures_enhanced'
    figures_dir.mkdir(parents=True, exist_ok=True)
    
    # 读取数据
    df_wide = pd.read_csv(result_dir / 'feature_summary_wide_100.csv')
    manifest_df = pd.read_csv(result_dir / 'attachment1_manifest.csv')
    
    print("=== Generating P0-2 Plots ===")
    
    # 1. 覆盖率热力图
    plot_modality_coverage_heatmap(df_wide, figures_dir)
    
    # 2. 有效长度分布
    plot_effective_length_distribution(df_wide, figures_dir)
    
    # 3. Padding率分布
    plot_padding_rate_distribution(df_wide, figures_dir)
    
    # 4. 典型对齐样本
    plot_typical_alignment_by_polarity(df_wide, manifest_df, figures_dir)
    
    print("\n✓ P0-2 completed successfully")
    return 0

if __name__ == '__main__':
    sys.exit(main())
