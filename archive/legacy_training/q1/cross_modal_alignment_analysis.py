#!/usr/bin/env python
"""跨模态时序对齐可视化分析"""
import pickle
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.size'] = 10

def load_data(data_path):
    with open(data_path, 'rb') as f:
        return pickle.load(f)

def plot_temporal_alignment(data, output_dir):
    """绘制跨模态时序对齐分析"""
    print("\n生成跨模态时序对齐可视化...")
    
    # 选择几个典型样本
    train_data = data['train']
    sample_indices = [0, 100, 500, 1000]  # 选择4个样本
    
    fig, axes = plt.subplots(4, 4, figsize=(20, 16))
    
    for row_idx, sample_idx in enumerate(sample_indices):
        # 获取三模态数据
        text_seq = train_data['text'][sample_idx]  # [50, 768]
        audio_seq = train_data['audio'][sample_idx]  # [50, 74]
        vision_seq = train_data['vision'][sample_idx]  # [50, 35]
        label = int(train_data['classification_labels'][sample_idx])
        label_name = ['Negative', 'Neutral', 'Positive'][label]
        
        # 计算每个时间步的特征强度（L2范数）
        text_intensity = np.linalg.norm(text_seq, axis=1)
        audio_intensity = np.linalg.norm(audio_seq, axis=1)
        vision_intensity = np.linalg.norm(vision_seq, axis=1)
        
        # 检测有效时间步（非零）
        text_valid = text_intensity > 1e-5
        audio_valid = audio_intensity > 1e-5
        vision_valid = vision_intensity > 1e-5
        
        # 1. 时序强度曲线
        ax = axes[row_idx, 0]
        timesteps = np.arange(50)
        ax.plot(timesteps, text_intensity, label='Text', linewidth=2, color='#1F77B4')
        ax.plot(timesteps, audio_intensity, label='Audio', linewidth=2, color='#FF7F0E')
        ax.plot(timesteps, vision_intensity, label='Vision', linewidth=2, color='#9467BD')
        ax.set_xlabel('Time Step')
        ax.set_ylabel('Feature Intensity (L2 Norm)')
        ax.set_title(f'Sample {sample_idx} - {label_name}\nTemporal Intensity', 
                    fontweight='bold')
        ax.legend(loc='upper right', fontsize=8)
        ax.grid(True, alpha=0.3)
        
        # 2. 有效时间步热力图
        ax = axes[row_idx, 1]
        valid_matrix = np.stack([text_valid, audio_valid, vision_valid]).astype(float)
        im = ax.imshow(valid_matrix, aspect='auto', cmap='RdYlGn', 
                      extent=[0, 50, 0, 3], interpolation='nearest')
        ax.set_yticks([0.5, 1.5, 2.5])
        ax.set_yticklabels(['Text', 'Audio', 'Vision'])
        ax.set_xlabel('Time Step')
        ax.set_title('Valid Time Steps\n(Green=Valid, Red=Missing)', fontweight='bold')
        
        # 3. 跨模态相关性（滑动窗口）
        ax = axes[row_idx, 2]
        window_size = 5
        correlations = []
        for i in range(50 - window_size + 1):
            # 提取窗口
            text_win = text_intensity[i:i+window_size].mean()
            audio_win = audio_intensity[i:i+window_size].mean()
            vision_win = vision_intensity[i:i+window_size].mean()
            # 计算简单的协同度（归一化乘积）
            sync = (text_win * audio_win * vision_win) / (text_intensity.max() * 
                   audio_intensity.max() * vision_intensity.max() + 1e-8)
            correlations.append(sync)
        
        ax.plot(range(len(correlations)), correlations, linewidth=2, color='#2CA02C')
        ax.set_xlabel('Window Position')
        ax.set_ylabel('Cross-Modal Synchrony')
        ax.set_title('Temporal Synchronization\n(Sliding Window)', fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        # 4. 特征活跃度统计
        ax = axes[row_idx, 3]
        text_active = text_valid.sum()
        audio_active = audio_valid.sum()
        vision_active = vision_valid.sum()
        
        modalities = ['Text', 'Audio', 'Vision']
        active_counts = [text_active, audio_active, vision_active]
        colors = ['#1F77B4', '#FF7F0E', '#9467BD']
        
        bars = ax.bar(modalities, active_counts, color=colors, alpha=0.7)
        ax.axhline(y=50, color='gray', linestyle='--', linewidth=1, label='Max (50)')
        ax.set_ylabel('Active Time Steps')
        ax.set_title('Modality Coverage\n(Non-zero Steps)', fontweight='bold')
        ax.set_ylim([0, 55])
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3, axis='y')
        
        # 添加数值标注
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{int(height)}', ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'cross_modal_temporal_alignment.png', 
                dpi=300, bbox_inches='tight')
    print(f"  ✓ 保存: cross_modal_temporal_alignment.png")
    plt.close()

def plot_alignment_statistics(data, output_dir):
    """绘制对齐统计分析"""
    print("\n生成对齐统计分析...")
    
    train_data = data['train']
    n_samples = len(train_data['text'])
    
    # 统计所有样本的有效时间步
    text_coverage = []
    audio_coverage = []
    vision_coverage = []
    
    for i in range(n_samples):
        text_intensity = np.linalg.norm(train_data['text'][i], axis=1)
        audio_intensity = np.linalg.norm(train_data['audio'][i], axis=1)
        vision_intensity = np.linalg.norm(train_data['vision'][i], axis=1)
        
        text_coverage.append((text_intensity > 1e-5).sum())
        audio_coverage.append((audio_intensity > 1e-5).sum())
        vision_coverage.append((vision_intensity > 1e-5).sum())
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. 有效时间步分布
    ax = axes[0, 0]
    ax.hist(text_coverage, bins=30, alpha=0.6, label='Text', color='#1F77B4')
    ax.hist(audio_coverage, bins=30, alpha=0.6, label='Audio', color='#FF7F0E')
    ax.hist(vision_coverage, bins=30, alpha=0.6, label='Vision', color='#9467BD')
    ax.set_xlabel('Number of Active Time Steps')
    ax.set_ylabel('Sample Count')
    ax.set_title('Distribution of Active Time Steps Across Dataset', fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    # 2. 平均覆盖率
    ax = axes[0, 1]
    modalities = ['Text', 'Audio', 'Vision']
    avg_coverage = [np.mean(text_coverage), np.mean(audio_coverage), np.mean(vision_coverage)]
    std_coverage = [np.std(text_coverage), np.std(audio_coverage), np.std(vision_coverage)]
    colors = ['#1F77B4', '#FF7F0E', '#9467BD']
    
    bars = ax.bar(modalities, avg_coverage, yerr=std_coverage, capsize=5,
                  color=colors, alpha=0.7)
    ax.axhline(y=50, color='gray', linestyle='--', linewidth=1.5, label='Maximum (50)')
    ax.set_ylabel('Average Active Time Steps')
    ax.set_title('Average Temporal Coverage by Modality', fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    for i, (bar, avg) in enumerate(zip(bars, avg_coverage)):
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height(),
               f'{avg:.1f}±{std_coverage[i]:.1f}',
               ha='center', va='bottom', fontsize=9)
    
    # 3. 模态间同步性
    ax = axes[1, 0]
    # 计算每个样本的模态一致性（最小覆盖率 / 最大覆盖率）
    sync_scores = []
    for i in range(n_samples):
        coverages = [text_coverage[i], audio_coverage[i], vision_coverage[i]]
        if max(coverages) > 0:
            sync_scores.append(min(coverages) / max(coverages))
        else:
            sync_scores.append(0)
    
    ax.hist(sync_scores, bins=30, color='#2CA02C', alpha=0.7)
    ax.set_xlabel('Synchronization Score (min/max coverage)')
    ax.set_ylabel('Sample Count')
    ax.set_title('Cross-Modal Temporal Synchronization', fontweight='bold')
    ax.axvline(x=np.mean(sync_scores), color='red', linestyle='--', 
              linewidth=2, label=f'Mean: {np.mean(sync_scores):.3f}')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    # 4. 对齐质量总结
    ax = axes[1, 1]
    ax.axis('off')
    
    summary_text = f"""
Temporal Alignment Summary (Training Set)

Total Samples: {n_samples}

Average Active Time Steps:
  • Text:   {np.mean(text_coverage):.1f} / 50  ({np.mean(text_coverage)/50*100:.1f}%)
  • Audio:  {np.mean(audio_coverage):.1f} / 50  ({np.mean(audio_coverage)/50*100:.1f}%)
  • Vision: {np.mean(vision_coverage):.1f} / 50  ({np.mean(vision_coverage)/50*100:.1f}%)

Temporal Coverage Statistics:
  • Min Coverage:  {min(min(text_coverage), min(audio_coverage), min(vision_coverage))} steps
  • Max Coverage:  {max(max(text_coverage), max(audio_coverage), max(vision_coverage))} steps

Cross-Modal Synchronization:
  • Mean Sync Score: {np.mean(sync_scores):.3f}
  • High Sync (>0.8): {sum(s > 0.8 for s in sync_scores)} samples
  • Low Sync (<0.5):  {sum(s < 0.5 for s in sync_scores)} samples

Alignment Quality: {"Excellent" if np.mean(sync_scores) > 0.7 else "Good"}
"""
    
    ax.text(0.05, 0.95, summary_text, transform=ax.transAxes,
           fontsize=10, verticalalignment='top', family='monospace',
           bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig(output_dir / 'alignment_statistics.png', dpi=300, bbox_inches='tight')
    print(f"  ✓ 保存: alignment_statistics.png")
    plt.close()

def main():
    print("=" * 80)
    print("跨模态时序对齐分析")
    print("=" * 80)
    
    data_path = '/root/huaweibei/data/附件2-数据集特征文件/aligned_50.pkl'
    output_dir = Path('/root/huaweibei/huawei_e_msa_final_v3/result/result1/figures_enhanced')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    data = load_data(data_path)
    
    plot_temporal_alignment(data, output_dir)
    plot_alignment_statistics(data, output_dir)
    
    print("\n✅ 跨模态对齐分析完成！")

if __name__ == '__main__':
    main()
