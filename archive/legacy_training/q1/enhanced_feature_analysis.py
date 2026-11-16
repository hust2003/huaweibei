#!/usr/bin/env python
"""问题1：特征空间深度分析与可视化增强"""
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.size'] = 11

COLORS = {'negative': '#D62728', 'neutral': '#7F7F7F', 'positive': '#2CA02C'}

def load_data(data_path):
    with open(data_path, 'rb') as f:
        return pickle.load(f)

def extract_features_and_labels(data, split='train'):
    split_data = data[split]
    text_feat = split_data['text'].mean(axis=1)  # [N, 768]
    audio_feat = split_data['audio'].mean(axis=1)  # [N, 74]
    vision_feat = split_data['vision'].mean(axis=1)  # [N, 35]
    labels_cont = split_data['regression_labels']
    labels_cat = split_data['classification_labels']
    
    return {
        'text': text_feat,
        'audio': audio_feat,
        'vision': vision_feat,
        'labels_cont': labels_cont,
        'labels_cat': labels_cat
    }

def plot_tsne(features_dict, output_dir):
    print("\n生成 t-SNE 可视化...")
    fig, axes = plt.subplots(2, 2, figsize=(16, 14))
    modalities = ['text', 'audio', 'vision']
    labels_cat = features_dict['labels_cat']
    label_names = ['Negative', 'Neutral', 'Positive']
    
    for idx, modality in enumerate(modalities):
        ax = axes[idx // 2, idx % 2]
        feat = features_dict[modality]
        print(f"  t-SNE for {modality}...")
        tsne = TSNE(n_components=2, random_state=42, perplexity=30, max_iter=1000)
        feat_2d = tsne.fit_transform(feat)
        
        for label_idx, label_name in enumerate(label_names):
            mask = labels_cat == label_idx
            ax.scatter(feat_2d[mask, 0], feat_2d[mask, 1],
                      c=[COLORS[label_name.lower()]], label=label_name, 
                      alpha=0.6, s=15, edgecolors='none')
        
        ax.set_title(f'{modality.capitalize()} Feature Space (t-SNE)', fontweight='bold')
        ax.set_xlabel('t-SNE Dimension 1')
        ax.set_ylabel('t-SNE Dimension 2')
        ax.legend(loc='best', framealpha=0.9)
        ax.grid(True, alpha=0.3)
    
    ax = axes[1, 1]
    all_feat = np.concatenate([features_dict['text'], features_dict['audio'], 
                                features_dict['vision']], axis=1)
    print(f"  t-SNE for multimodal...")
    tsne = TSNE(n_components=2, random_state=42, perplexity=30, max_iter=1000)
    feat_2d = tsne.fit_transform(all_feat)
    
    for label_idx, label_name in enumerate(label_names):
        mask = labels_cat == label_idx
        ax.scatter(feat_2d[mask, 0], feat_2d[mask, 1],
                  c=[COLORS[label_name.lower()]], label=label_name, 
                  alpha=0.6, s=15)
    
    ax.set_title('Multimodal Concatenated Features (t-SNE)', fontweight='bold')
    ax.set_xlabel('t-SNE Dimension 1')
    ax.set_ylabel('t-SNE Dimension 2')
    ax.legend(loc='best', framealpha=0.9)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'feature_space_tsne.png', dpi=300, bbox_inches='tight')
    print(f"  ✓ 保存: feature_space_tsne.png")
    plt.close()

def plot_pca(features_dict, output_dir):
    print("\n生成 PCA 分析...")
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    modalities = ['text', 'audio', 'vision']
    
    for idx, modality in enumerate(modalities):
        feat = features_dict[modality]
        pca = PCA(n_components=min(50, feat.shape[1]))
        pca.fit(feat)
        
        ax = axes[idx // 2, idx % 2]
        cumsum_var = np.cumsum(pca.explained_variance_ratio_)
        ax.plot(range(1, len(cumsum_var) + 1), cumsum_var, marker='o', linewidth=2)
        ax.axhline(y=0.9, color='red', linestyle='--', linewidth=1.5, label='90%', alpha=0.7)
        ax.axhline(y=0.95, color='orange', linestyle='--', linewidth=1.5, label='95%', alpha=0.7)
        ax.set_xlabel('Number of Components')
        ax.set_ylabel('Cumulative Variance')
        ax.set_title(f'{modality.capitalize()}: PCA Variance', fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        n_90 = np.argmax(cumsum_var >= 0.9) + 1
        n_95 = np.argmax(cumsum_var >= 0.95) + 1
        ax.text(0.05, 0.95, f'90%: {n_90}\n95%: {n_95}',
               transform=ax.transAxes, fontsize=10, verticalalignment='top',
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    ax = axes[1, 1]
    all_feat = np.concatenate([features_dict['text'], features_dict['audio'], 
                                features_dict['vision']], axis=1)
    labels_cat = features_dict['labels_cat']
    pca = PCA(n_components=2)
    feat_2d = pca.fit_transform(all_feat)
    
    label_names = ['Negative', 'Neutral', 'Positive']
    for label_idx, label_name in enumerate(label_names):
        mask = labels_cat == label_idx
        ax.scatter(feat_2d[mask, 0], feat_2d[mask, 1],
                  c=[COLORS[label_name.lower()]], label=label_name, alpha=0.6, s=15)
    
    ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%})')
    ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%})')
    ax.set_title('PCA: Multimodal Features', fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'pca_analysis.png', dpi=300, bbox_inches='tight')
    print(f"  ✓ 保存: pca_analysis.png")
    plt.close()

def plot_correlation(features_dict, output_dir):
    print("\n生成模态间相关性...")
    text_mean = features_dict['text'].mean(axis=1, keepdims=True)
    audio_mean = features_dict['audio'].mean(axis=1, keepdims=True)
    vision_mean = features_dict['vision'].mean(axis=1, keepdims=True)
    combined = np.concatenate([text_mean, audio_mean, vision_mean], axis=1)
    corr_matrix = np.corrcoef(combined.T)
    
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(corr_matrix, cmap='RdBu_r', vmin=-1, vmax=1)
    
    modalities = ['Text', 'Audio', 'Vision']
    ax.set_xticks(range(3))
    ax.set_yticks(range(3))
    ax.set_xticklabels(modalities, fontsize=12)
    ax.set_yticklabels(modalities, fontsize=12)
    
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f'{corr_matrix[i, j]:.3f}', ha="center", va="center", 
                   color="black", fontsize=13, fontweight='bold')
    
    ax.set_title('Inter-Modality Correlation', fontsize=14, fontweight='bold', pad=15)
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Pearson Correlation', fontsize=11)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'inter_modality_correlation.png', dpi=300, bbox_inches='tight')
    print(f"  ✓ 保存: inter_modality_correlation.png")
    plt.close()

def generate_stats(features_dict, output_dir):
    print("\n生成统计表格...")
    modalities = ['text', 'audio', 'vision']
    stats_list = []
    for modality in modalities:
        feat = features_dict[modality]
        stats_list.append({
            'Modality': modality.capitalize(),
            'Dimension': feat.shape[1],
            'Mean': f"{feat.mean():.4f}",
            'Std': f"{feat.std():.4f}",
            'Min': f"{feat.min():.4f}",
            'Max': f"{feat.max():.4f}"
        })
    
    df_stats = pd.DataFrame(stats_list)
    df_stats.to_csv(output_dir / 'feature_statistics.csv', index=False)
    print(f"  ✓ 保存: feature_statistics.csv")

def main():
    print("=" * 80)
    print("问题1：特征空间深度分析与顶会级别可视化")
    print("=" * 80)
    
    data_path = '/root/huaweibei/data/附件2-数据集特征文件/aligned_50.pkl'
    output_dir = Path('/root/huaweibei/huawei_e_msa_final_v3/result/result1/figures_enhanced')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    data = load_data(data_path)
    features_dict = extract_features_and_labels(data, 'train')
    
    plot_tsne(features_dict, output_dir)
    plot_pca(features_dict, output_dir)
    plot_correlation(features_dict, output_dir)
    generate_stats(features_dict, output_dir)
    
    print("\n" + "=" * 80)
    print("✅ 问题1增强分析完成！")
    print("=" * 80)

if __name__ == '__main__':
    main()
