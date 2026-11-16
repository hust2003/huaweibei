#!/usr/bin/env python3
"""
生成Q1论文级别图表
"""
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# 设置论文风格
plt.rcParams.update({
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 12,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 9,
    'figure.titlesize': 12,
    'font.family': 'serif',
})


def save_figure(fig, output_dir, name):
    """保存多种格式"""
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / f"{name}.png", dpi=300, bbox_inches='tight')
    fig.savefig(output_dir / f"{name}.pdf", bbox_inches='tight')
    fig.savefig(output_dir / f"{name}.svg", bbox_inches='tight')
    print(f"Saved {name}")


def fig_q1_pipeline(output_dir):
    """Q1流程图"""
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.axis('off')
    
    stages = [
        "Raw Video\n(100 samples)",
        "MSA-FET\nExtraction",
        "Text (BERT)\nAudio (openSMILE)\nVision (OpenFace)",
        "Truncate/Pad\nto 50 positions",
        "Aligned Features\n(93 complete)"
    ]
    
    x_pos = np.linspace(0.1, 0.9, len(stages))
    for i, (x, stage) in enumerate(zip(x_pos, stages)):
        ax.text(x, 0.5, stage, ha='center', va='center',
                bbox=dict(boxstyle='round,pad=0.5', facecolor='lightblue', edgecolor='black'),
                fontsize=10)
        if i < len(stages) - 1:
            ax.annotate('', xy=(x_pos[i+1]-0.08, 0.5), xytext=(x+0.08, 0.5),
                       arrowprops=dict(arrowstyle='->', lw=2))
    
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title('Q1: Multimodal Feature Extraction Pipeline', fontsize=12, fontweight='bold')
    save_figure(fig, output_dir, 'fig_q1_pipeline')
    plt.close()


def fig_q1_modality_coverage(wide_df, output_dir):
    """模态覆盖率"""
    fig, ax = plt.subplots(figsize=(6, 4))
    
    coverage = {
        'Text': (wide_df['text_effective_length'] > 0).sum(),
        'Audio': (wide_df['audio_effective_length'] > 0).sum(),
        'Vision': (wide_df['vision_effective_length'] > 0).sum(),
        'All Three': wide_df['all_modalities_success'].sum()
    }
    
    bars = ax.bar(coverage.keys(), coverage.values(), color=['#3498db', '#2ecc71', '#e74c3c', '#9b59b6'])
    ax.axhline(100, color='gray', linestyle='--', linewidth=1, alpha=0.5)
    ax.set_ylabel('Valid Samples (out of 100)')
    ax.set_title('Q1: Modality Coverage', fontweight='bold')
    ax.set_ylim(0, 105)
    
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 1,
               f'{int(height)}\n({100*height/100:.0f}%)',
               ha='center', va='bottom', fontsize=9)
    
    save_figure(fig, output_dir, 'fig_q1_modality_coverage')
    plt.close()


def fig_q1_length_distribution(wide_df, output_dir):
    """有效长度分布"""
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    
    modalities = ['text', 'audio', 'vision']
    colors = ['#3498db', '#2ecc71', '#e74c3c']
    
    for ax, mod, color in zip(axes, modalities, colors):
        lengths = wide_df[f'{mod}_effective_length']
        ax.hist(lengths, bins=20, color=color, alpha=0.7, edgecolor='black')
        ax.axvline(lengths.mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {lengths.mean():.1f}')
        ax.set_xlabel('Effective Length (out of 50)')
        ax.set_ylabel('Count')
        ax.set_title(f'{mod.capitalize()} Effective Length', fontweight='bold')
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    save_figure(fig, output_dir, 'fig_q1_length_distribution')
    plt.close()


def fig_q1_alignment_example(features, output_dir):
    """真实对齐示例"""
    # 选择一个三模态完整的样本
    test_data = features['test']
    valid_indices = []
    for i in range(len(test_data['id'])):
        text_norm = np.linalg.norm(test_data['text'][i], axis=-1)
        audio_norm = np.linalg.norm(test_data['audio'][i], axis=-1)
        vision_norm = np.linalg.norm(test_data['vision'][i], axis=-1)
        if (text_norm > 1e-6).any() and (audio_norm > 1e-6).any() and (vision_norm > 1e-6).any():
            valid_indices.append(i)
    
    idx = valid_indices[0] if valid_indices else 0
    sample_id = str(test_data['id'][idx]).replace('$', '').replace('_', ' ')
    
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    
    # Text heatmap
    text_feat = test_data['text'][idx].T  # (768, 50)
    im1 = axes[0].imshow(text_feat[:100], aspect='auto', cmap='RdBu_r', interpolation='nearest')
    axes[0].set_ylabel('Text Dimension')
    axes[0].text(0.01, 1.05, f'Sample: {sample_id}', transform=axes[0].transAxes, 
                fontweight='bold', fontsize=11)
    plt.colorbar(im1, ax=axes[0], fraction=0.046, pad=0.04)
    
    # Audio heatmap
    audio_feat = test_data['audio'][idx].T  # (25, 50)
    im2 = axes[1].imshow(audio_feat, aspect='auto', cmap='RdBu_r', interpolation='nearest')
    axes[1].set_ylabel('Audio Dimension')
    plt.colorbar(im2, ax=axes[1], fraction=0.046, pad=0.04)
    
    # Vision heatmap
    vision_feat = test_data['vision'][idx].T  # (171, 50)
    im3 = axes[2].imshow(vision_feat[:100], aspect='auto', cmap='RdBu_r', interpolation='nearest')
    axes[2].set_ylabel('Vision Dimension')
    axes[2].set_xlabel('Temporal Position (0-50)')
    plt.colorbar(im3, ax=axes[2], fraction=0.046, pad=0.04)
    
    plt.tight_layout()
    save_figure(fig, output_dir, 'fig_q1_alignment_example')
    plt.close()


def fig_q1_duration_vs_length(wide_df, manifest_df, output_dir):
    """视频时长 vs 有效长度"""
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    
    merged = wide_df.merge(manifest_df[['sample_id', 'duration_sec']], on='sample_id')
    
    modalities = ['text', 'audio', 'vision']
    colors = ['#3498db', '#2ecc71', '#e74c3c']
    
    for ax, mod, color in zip(axes, modalities, colors):
        x = merged['duration_sec']
        y = merged[f'{mod}_effective_length']
        ax.scatter(x, y, alpha=0.6, color=color, s=30)
        
        # 拟合线
        valid = y > 0
        if valid.sum() > 1:
            z = np.polyfit(x[valid], y[valid], 1)
            p = np.poly1d(z)
            x_line = np.linspace(x.min(), x.max(), 100)
            ax.plot(x_line, p(x_line), 'r--', linewidth=2, alpha=0.8)
        
        ax.set_xlabel('Video Duration (sec)')
        ax.set_ylabel(f'{mod.capitalize()} Effective Length')
        ax.set_title(f'{mod.capitalize()}', fontweight='bold')
        ax.grid(alpha=0.3)
        ax.set_ylim(-5, 55)
    
    plt.tight_layout()
    save_figure(fig, output_dir, 'fig_q1_duration_vs_length')
    plt.close()


def fig_q1_vision_quality(wide_df, output_dir):
    """视觉质量分析"""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    
    # 有效长度分布
    vision_lengths = wide_df['vision_effective_length']
    axes[0].hist(vision_lengths, bins=25, color='#e74c3c', alpha=0.7, edgecolor='black')
    axes[0].axvline(vision_lengths.mean(), color='blue', linestyle='--', linewidth=2, 
                   label=f'Mean: {vision_lengths.mean():.1f}')
    axes[0].set_xlabel('Vision Effective Length')
    axes[0].set_ylabel('Count')
    axes[0].set_title('Vision Effective Length Distribution', fontweight='bold')
    axes[0].legend()
    axes[0].grid(axis='y', alpha=0.3)
    
    # padding率分布
    padding_rates = wide_df['vision_padding_rate'] * 100
    axes[1].hist(padding_rates, bins=25, color='#9b59b6', alpha=0.7, edgecolor='black')
    axes[1].axvline(padding_rates.mean(), color='blue', linestyle='--', linewidth=2,
                   label=f'Mean: {padding_rates.mean():.1f}%')
    axes[1].set_xlabel('Vision Padding Rate (%)')
    axes[1].set_ylabel('Count')
    axes[1].set_title('Vision Padding Rate Distribution', fontweight='bold')
    axes[1].legend()
    axes[1].grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    save_figure(fig, output_dir, 'fig_q1_vision_quality')
    plt.close()


def main():
    root = Path(__file__).resolve().parents[1]
    result_dir = root / "result" / "result1"
    output_dir = result_dir / "paper_figures"
    
    # 加载数据
    wide_df = pd.read_csv(result_dir / "feature_summary_wide_100.csv")
    manifest_df = pd.read_csv(result_dir / "attachment1_manifest.csv")
    features = pickle.load((result_dir / "features_aligned_50.pkl").open("rb"))
    
    print("Generating Q1 paper figures...")
    
    fig_q1_pipeline(output_dir)
    fig_q1_modality_coverage(wide_df, output_dir)
    fig_q1_length_distribution(wide_df, output_dir)
    fig_q1_alignment_example(features, output_dir)
    fig_q1_duration_vs_length(wide_df, manifest_df, output_dir)
    fig_q1_vision_quality(wide_df, output_dir)
    
    print(f"\nAll figures saved to: {output_dir}")
    print("Formats: PNG (300 DPI), PDF, SVG")


if __name__ == "__main__":
    main()
