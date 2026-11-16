#!/usr/bin/env python3
"""
P0-4: 问题2新增seed stability可视化
绘制5次seed实验的稳定性分析图
"""
import os
import sys
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def plot_seed_metrics_comparison(df, output_dir):
    """多指标对比箱线图"""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    metrics = [
        ('best_valid_acc', 'Validation Accuracy', axes[0], 'steelblue'),
        ('best_valid_f1', 'Validation F1-Score', axes[1], 'coral'),
        ('best_valid_mae', 'Validation MAE', axes[2], 'mediumseagreen'),
    ]
    
    for col, title, ax, color in metrics:
        data = df[col].values
        
        # Boxplot
        bp = ax.boxplot([data], widths=0.5, patch_artist=True,
                        boxprops=dict(facecolor=color, alpha=0.6),
                        medianprops=dict(color='red', linewidth=2),
                        whiskerprops=dict(linewidth=1.5),
                        capprops=dict(linewidth=1.5))
        
        # Scatter individual points
        x = np.random.normal(1, 0.04, size=len(data))
        ax.scatter(x, data, alpha=0.6, color='black', s=50, zorder=3)
        
        ax.set_ylabel('Value')
        ax.set_title(title)
        ax.set_xticks([1])
        ax.set_xticklabels(['5 Seeds'])
        ax.grid(axis='y', alpha=0.3)
        
        # Add statistics
        mean_val = data.mean()
        std_val = data.std()
        ax.text(0.95, 0.05, f'Mean: {mean_val:.4f}\nStd: {std_val:.4f}',
                transform=ax.transAxes, ha='right', va='bottom',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig(output_dir / 'seed_metrics_comparison_boxplot.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("✓ Generated seed_metrics_comparison_boxplot.png")

def plot_seed_metrics_bar(df, output_dir):
    """各个seed的柱状图对比"""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    seeds = df['seed'].values
    
    metrics = [
        ('best_valid_acc', 'Validation Accuracy', axes[0], 'steelblue'),
        ('best_valid_f1', 'Validation F1-Score', axes[1], 'coral'),
        ('best_valid_mae', 'Validation MAE', axes[2], 'mediumseagreen'),
    ]
    
    for col, title, ax, color in metrics:
        values = df[col].values
        
        bars = ax.bar(range(len(seeds)), values, color=color, alpha=0.7, edgecolor='black')
        
        # Add value labels on bars
        for i, (bar, val) in enumerate(zip(bars, values)):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{val:.4f}', ha='center', va='bottom', fontsize=9)
        
        ax.set_xlabel('Seed')
        ax.set_ylabel('Value')
        ax.set_title(title)
        ax.set_xticks(range(len(seeds)))
        ax.set_xticklabels(seeds)
        ax.grid(axis='y', alpha=0.3)
        
        # Add mean line
        mean_val = values.mean()
        ax.axhline(mean_val, color='red', linestyle='--', linewidth=2, 
                  label=f'Mean: {mean_val:.4f}')
        ax.legend()
    
    plt.tight_layout()
    plt.savefig(output_dir / 'seed_metrics_bar_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("✓ Generated seed_metrics_bar_comparison.png")

def plot_seed_stability_heatmap(df, output_dir):
    """Seed稳定性热力图"""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # 准备数据矩阵
    metrics = ['best_valid_acc', 'best_valid_f1', 'best_valid_mae']
    seeds = df['seed'].values
    
    data_matrix = df[metrics].values.T
    
    # 归一化到0-1（用于可视化）
    from sklearn.preprocessing import MinMaxScaler
    scaler = MinMaxScaler()
    data_normalized = scaler.fit_transform(data_matrix.T).T
    
    # 绘制热力图
    im = ax.imshow(data_normalized, aspect='auto', cmap='RdYlGn', vmin=0, vmax=1)
    
    ax.set_xticks(range(len(seeds)))
    ax.set_xticklabels(seeds)
    ax.set_yticks(range(len(metrics)))
    ax.set_yticklabels(['Accuracy', 'F1-Score', 'MAE'])
    
    ax.set_xlabel('Seed')
    ax.set_ylabel('Metric')
    ax.set_title('Seed Stability Heatmap (Normalized)')
    
    # Add text annotations
    for i in range(len(metrics)):
        for j in range(len(seeds)):
            text = ax.text(j, i, f'{data_matrix[i, j]:.3f}',
                          ha="center", va="center", color="black", fontsize=9)
    
    plt.colorbar(im, ax=ax, label='Normalized Value')
    plt.tight_layout()
    plt.savefig(output_dir / 'seed_stability_heatmap.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("✓ Generated seed_stability_heatmap.png")

def plot_seed_coefficient_of_variation(df, output_dir):
    """变异系数图"""
    metrics = ['best_valid_acc', 'best_valid_f1', 'best_valid_mae']
    
    cv_values = []
    for metric in metrics:
        values = df[metric].values
        mean_val = values.mean()
        std_val = values.std()
        cv = (std_val / mean_val) * 100 if mean_val != 0 else 0
        cv_values.append(cv)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    colors = ['steelblue', 'coral', 'mediumseagreen']
    bars = ax.bar(range(len(metrics)), cv_values, color=colors, alpha=0.7, edgecolor='black')
    
    # Add value labels
    for bar, val in zip(bars, cv_values):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
               f'{val:.2f}%', ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    ax.set_xlabel('Metric')
    ax.set_ylabel('Coefficient of Variation (%)')
    ax.set_title('Seed Stability: Coefficient of Variation')
    ax.set_xticks(range(len(metrics)))
    ax.set_xticklabels(['Accuracy', 'F1-Score', 'MAE'])
    ax.grid(axis='y', alpha=0.3)
    
    # Add reference line for 5% CV
    ax.axhline(5, color='red', linestyle='--', linewidth=2, alpha=0.5, label='5% threshold')
    ax.legend()
    
    plt.tight_layout()
    plt.savefig(output_dir / 'seed_coefficient_of_variation.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("✓ Generated seed_coefficient_of_variation.png")

def plot_seed_violin_comparison(df, output_dir):
    """Violin plot对比"""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # 准备长格式数据
    metrics = ['best_valid_acc', 'best_valid_f1', 'best_valid_mae']
    metric_names = ['Accuracy', 'F1-Score', 'MAE']
    
    data_list = []
    for metric, name in zip(metrics, metric_names):
        for val in df[metric].values:
            data_list.append({'Metric': name, 'Value': val})
    
    df_long = pd.DataFrame(data_list)
    
    # Violin plot
    parts = ax.violinplot([df[m].values for m in metrics],
                          positions=range(len(metrics)),
                          showmeans=True, showmedians=True, widths=0.7)
    
    # Overlay scatter
    for i, metric in enumerate(metrics):
        x = np.random.normal(i, 0.04, size=len(df))
        ax.scatter(x, df[metric].values, alpha=0.6, color='black', s=40, zorder=3)
    
    ax.set_xlabel('Metric')
    ax.set_ylabel('Value')
    ax.set_title('Seed Experiments: Distribution Comparison')
    ax.set_xticks(range(len(metrics)))
    ax.set_xticklabels(metric_names)
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'seed_violin_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("✓ Generated seed_violin_comparison.png")

def main():
    project_root = Path(__file__).parent.parent
    result_dir = project_root / 'result' / 'result2' / 'seed_experiments'
    figures_dir = result_dir / 'figures'
    figures_dir.mkdir(parents=True, exist_ok=True)
    
    # 读取数据
    csv_path = result_dir / 'seed_experiments_detail.csv'
    if not csv_path.exists():
        print(f"Error: {csv_path} not found")
        return 1
    
    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df)} seed experiments")
    
    print("\n=== Generating P0-4 Plots ===")
    
    # 1. Boxplot对比
    plot_seed_metrics_comparison(df, figures_dir)
    
    # 2. Bar chart对比
    plot_seed_metrics_bar(df, figures_dir)
    
    # 3. Stability heatmap
    plot_seed_stability_heatmap(df, figures_dir)
    
    # 4. 变异系数
    plot_seed_coefficient_of_variation(df, figures_dir)
    
    # 5. Violin plot
    plot_seed_violin_comparison(df, figures_dir)
    
    print("\n✓ P0-4 completed successfully")
    return 0

if __name__ == '__main__':
    sys.exit(main())
