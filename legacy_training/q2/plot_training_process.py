#!/usr/bin/env python3
"""
绘制真实训练过程可视化
从history.json读取真实训练记录
"""
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json

plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def load_real_training_history(history_path):
    """
    从真实history.json加载训练记录
    
    Args:
        history_path: history.json文件路径
        
    Returns:
        dict: 包含epochs, train_loss, accuracy, f1, mae, pearson等真实记录
    """
    history_path = Path(history_path)
    
    if not history_path.exists():
        raise FileNotFoundError(
            f"Training history not found: {history_path}\n"
            f"Cannot generate training curves without real training records."
        )
    
    with open(history_path, 'r') as f:
        data = json.load(f)
    
    # history.json格式: {"history": [...]}
    history = data.get('history', data)
    if isinstance(history, dict):
        history = [history]
    
    epochs = []
    accuracies = []
    macro_f1s = []
    maes = []
    pearsons = []
    joint_scores = []
    
    for record in history:
        epochs.append(record['epoch'])
        accuracies.append(record.get('accuracy', None))
        macro_f1s.append(record.get('macro_f1', None))
        maes.append(record.get('mae', None))
        pearsons.append(record.get('pearson', None))
        joint_scores.append(record.get('joint_score', None))
    
    return {
        'epochs': np.array(epochs),
        'accuracy': np.array([x for x in accuracies if x is not None]),
        'macro_f1': np.array([x for x in macro_f1s if x is not None]),
        'mae': np.array([x for x in maes if x is not None]),
        'pearson': np.array([x for x in pearsons if x is not None]),
        'joint_score': np.array([x for x in joint_scores if x is not None]),
    }


def generate_theoretical_lr_schedule(num_epochs, warmup_epochs=3, lr_max=1e-4, lr_min=1e-6):
    """
    生成理论学习率调度示意图（非真实记录值）
    仅用于展示配置的LR策略
    """
    epochs = np.arange(1, num_epochs + 1)
    lr_schedule = []
    
    for e in epochs:
        if e <= warmup_epochs:
            lr = lr_max * (e / warmup_epochs)
        else:
            progress = (e - warmup_epochs) / (num_epochs - warmup_epochs)
            lr = lr_min + 0.5 * (lr_max - lr_min) * (1 + np.cos(np.pi * progress))
        lr_schedule.append(lr)
    
    return np.array(epochs), np.array(lr_schedule)

def plot_accuracy_curve(data, output_dir):
    """绘制验证准确率曲线（真实记录）"""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    epochs = data['epochs']
    accuracy = data['accuracy']
    
    if len(accuracy) == 0:
        print("Warning: No accuracy data available, skipping accuracy curve")
        plt.close()
        return
    
    ax.plot(epochs[:len(accuracy)], accuracy, 'o-', label='Validation Accuracy', 
            color='steelblue', linewidth=2, markersize=4)
    
    best_epoch = np.argmax(accuracy)
    best_acc = accuracy[best_epoch]
    ax.plot(epochs[best_epoch], best_acc, '*', color='red', markersize=15, 
            label=f'Best (Epoch {epochs[best_epoch]})')
    
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Accuracy')
    ax.set_title('Validation Accuracy Curve (Real Training Record)')
    ax.legend()
    ax.grid(alpha=0.3)
    ax.set_ylim([0, 1])
    
    plt.tight_layout()
    plt.savefig(output_dir / 'validation_accuracy_curve.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("✓ Generated validation_accuracy_curve.png")

def plot_macro_f1_curve(data, output_dir):
    """绘制Macro-F1曲线（真实记录）"""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    epochs = data['epochs']
    f1 = data['macro_f1']
    
    if len(f1) == 0:
        print("Warning: No Macro-F1 data available, skipping F1 curve")
        plt.close()
        return
    
    ax.plot(epochs[:len(f1)], f1, 's-', label='Validation Macro-F1', 
            color='coral', linewidth=2, markersize=4)
    
    best_epoch = np.argmax(f1)
    best_f1 = f1[best_epoch]
    ax.plot(epochs[best_epoch], best_f1, '*', color='red', markersize=15, 
            label=f'Best (Epoch {epochs[best_epoch]})')
    
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Macro-F1')
    ax.set_title('Validation Macro-F1 Curve (Real Training Record)')
    ax.legend()
    ax.grid(alpha=0.3)
    ax.set_ylim([0, 1])
    
    plt.tight_layout()
    plt.savefig(output_dir / 'validation_macro_f1_curve.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("✓ Generated validation_macro_f1_curve.png")

def plot_mae_curve(data, output_dir):
    """绘制MAE曲线（真实记录）"""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    epochs = data['epochs']
    mae = data['mae']
    
    if len(mae) == 0:
        print("Warning: No MAE data available, skipping MAE curve")
        plt.close()
        return
    
    ax.plot(epochs[:len(mae)], mae, 'd-', label='Validation MAE', 
            color='mediumseagreen', linewidth=2, markersize=4)
    
    best_epoch = np.argmin(mae)
    best_mae = mae[best_epoch]
    ax.plot(epochs[best_epoch], best_mae, '*', color='red', markersize=15, 
            label=f'Best (Epoch {epochs[best_epoch]})')
    
    ax.set_xlabel('Epoch')
    ax.set_ylabel('MAE')
    ax.set_title('Validation MAE Curve (Real Training Record)')
    ax.legend()
    ax.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'validation_mae_curve.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("✓ Generated validation_mae_curve.png")


def plot_pearson_curve(data, output_dir):
    """绘制Pearson相关系数曲线（真实记录）"""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    epochs = data['epochs']
    pearson = data['pearson']
    
    if len(pearson) == 0:
        print("Warning: No Pearson data available, skipping Pearson curve")
        plt.close()
        return
    
    ax.plot(epochs[:len(pearson)], pearson, '^-', label='Validation Pearson', 
            color='purple', linewidth=2, markersize=4)
    
    best_epoch = np.argmax(pearson)
    best_pearson = pearson[best_epoch]
    ax.plot(epochs[best_epoch], best_pearson, '*', color='red', markersize=15, 
            label=f'Best (Epoch {epochs[best_epoch]})')
    
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Pearson Correlation')
    ax.set_title('Validation Pearson Curve (Real Training Record)')
    ax.legend()
    ax.grid(alpha=0.3)
    ax.set_ylim([-1, 1])
    
    plt.tight_layout()
    plt.savefig(output_dir / 'validation_pearson_curve.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("✓ Generated validation_pearson_curve.png")


def plot_joint_score_curve(data, output_dir):
    """绘制联合得分曲线（真实记录）"""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    epochs = data['epochs']
    joint_score = data['joint_score']
    
    if len(joint_score) == 0:
        print("Warning: No joint score data available, skipping joint score curve")
        plt.close()
        return
    
    ax.plot(epochs[:len(joint_score)], joint_score, 'o-', label='Joint Score', 
            color='darkblue', linewidth=2, markersize=4)
    
    best_epoch = np.argmax(joint_score)
    best_score = joint_score[best_epoch]
    ax.plot(epochs[best_epoch], best_score, '*', color='red', markersize=15, 
            label=f'Best (Epoch {epochs[best_epoch]})')
    
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Joint Score')
    ax.set_title('Validation Joint Score Curve (Real Training Record)')
    ax.legend()
    ax.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'validation_joint_score_curve.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("✓ Generated validation_joint_score_curve.png")

def plot_theoretical_lr_schedule(num_epochs, output_dir):
    """绘制理论学习率调度示意图（配置说明，非真实记录）"""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    epochs, lr_schedule = generate_theoretical_lr_schedule(num_epochs)
    
    ax.plot(epochs, lr_schedule, 'o-', color='mediumseagreen', linewidth=2, markersize=4)
    ax.axvline(3, color='red', linestyle='--', alpha=0.5, label='End of Warmup')
    
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Learning Rate')
    ax.set_title('Configured Learning Rate Schedule (Theoretical)')
    ax.legend()
    ax.grid(alpha=0.3)
    ax.set_yscale('log')
    
    plt.tight_layout()
    plt.savefig(output_dir / 'configured_lr_schedule.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("✓ Generated configured_lr_schedule.png (theoretical)")


def plot_combined_training_dashboard(data, output_dir):
    """综合训练仪表盘（真实记录）"""
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(3, 2, hspace=0.3, wspace=0.3)
    
    epochs = data['epochs']
    
    # 1. Accuracy
    ax1 = fig.add_subplot(gs[0, 0])
    if len(data['accuracy']) > 0:
        ax1.plot(epochs[:len(data['accuracy'])], data['accuracy'], 'o-', 
                color='steelblue', linewidth=2, markersize=3)
        ax1.set_ylabel('Accuracy')
        ax1.set_title('Validation Accuracy')
        ax1.grid(alpha=0.3)
        ax1.set_ylim([0, 1])
    else:
        ax1.text(0.5, 0.5, 'No data', ha='center', va='center')
    ax1.set_xlabel('Epoch')
    
    # 2. Macro-F1
    ax2 = fig.add_subplot(gs[0, 1])
    if len(data['macro_f1']) > 0:
        ax2.plot(epochs[:len(data['macro_f1'])], data['macro_f1'], 's-', 
                color='coral', linewidth=2, markersize=3)
        ax2.set_ylabel('Macro-F1')
        ax2.set_title('Validation Macro-F1')
        ax2.grid(alpha=0.3)
        ax2.set_ylim([0, 1])
    else:
        ax2.text(0.5, 0.5, 'No data', ha='center', va='center')
    ax2.set_xlabel('Epoch')
    
    # 3. MAE
    ax3 = fig.add_subplot(gs[1, 0])
    if len(data['mae']) > 0:
        ax3.plot(epochs[:len(data['mae'])], data['mae'], 'd-', 
                color='mediumseagreen', linewidth=2, markersize=3)
        ax3.set_ylabel('MAE')
        ax3.set_title('Validation MAE')
        ax3.grid(alpha=0.3)
    else:
        ax3.text(0.5, 0.5, 'No data', ha='center', va='center')
    ax3.set_xlabel('Epoch')
    
    # 4. Pearson
    ax4 = fig.add_subplot(gs[1, 1])
    if len(data['pearson']) > 0:
        ax4.plot(epochs[:len(data['pearson'])], data['pearson'], '^-', 
                color='purple', linewidth=2, markersize=3)
        ax4.set_ylabel('Pearson')
        ax4.set_title('Validation Pearson Correlation')
        ax4.grid(alpha=0.3)
        ax4.set_ylim([-1, 1])
    else:
        ax4.text(0.5, 0.5, 'No data', ha='center', va='center')
    ax4.set_xlabel('Epoch')
    
    # 5. Joint Score
    ax5 = fig.add_subplot(gs[2, 0])
    if len(data['joint_score']) > 0:
        ax5.plot(epochs[:len(data['joint_score'])], data['joint_score'], 'o-', 
                color='darkblue', linewidth=2, markersize=3)
        ax5.set_ylabel('Joint Score')
        ax5.set_title('Validation Joint Score')
        ax5.grid(alpha=0.3)
    else:
        ax5.text(0.5, 0.5, 'No data', ha='center', va='center')
    ax5.set_xlabel('Epoch')
    
    # 6. Training summary
    ax6 = fig.add_subplot(gs[2, 1])
    ax6.axis('off')
    
    summary_lines = ["Training Summary (Real Records)", "=" * 35]
    summary_lines.append(f"Total Epochs: {len(epochs)}")
    summary_lines.append("")
    
    if len(data['accuracy']) > 0:
        best_epoch_acc = np.argmax(data['accuracy'])
        summary_lines.append(f"Best Accuracy:")
        summary_lines.append(f"  Epoch {epochs[best_epoch_acc]}: {data['accuracy'][best_epoch_acc]:.4f}")
    
    if len(data['macro_f1']) > 0:
        best_epoch_f1 = np.argmax(data['macro_f1'])
        summary_lines.append(f"Best Macro-F1:")
        summary_lines.append(f"  Epoch {epochs[best_epoch_f1]}: {data['macro_f1'][best_epoch_f1]:.4f}")
    
    if len(data['mae']) > 0:
        best_epoch_mae = np.argmin(data['mae'])
        summary_lines.append(f"Best MAE:")
        summary_lines.append(f"  Epoch {epochs[best_epoch_mae]}: {data['mae'][best_epoch_mae]:.4f}")
    
    if len(data['joint_score']) > 0:
        best_epoch_joint = np.argmax(data['joint_score'])
        summary_lines.append(f"Best Joint Score:")
        summary_lines.append(f"  Epoch {epochs[best_epoch_joint]}: {data['joint_score'][best_epoch_joint]:.4f}")
    
    summary_text = "\n".join(summary_lines)
    ax6.text(0.1, 0.5, summary_text, fontsize=10, family='monospace',
             verticalalignment='center')
    
    plt.suptitle('Training Process Dashboard (Real Records)', fontsize=16, fontweight='bold')
    plt.savefig(output_dir / 'training_dashboard.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("✓ Generated training_dashboard.png")

def save_training_data(data, output_dir):
    """保存真实训练数据为JSON"""
    save_data = {}
    for key, val in data.items():
        if isinstance(val, np.ndarray):
            save_data[key] = val.tolist()
        else:
            save_data[key] = val
    
    save_data['data_source'] = 'real_training_history'
    save_data['note'] = 'All curves are from actual training records in history.json'
    
    with open(output_dir / 'training_curves_data.json', 'w') as f:
        json.dump(save_data, f, indent=2)
    
    print("✓ Saved training_curves_data.json (real records)")


def main():
    project_root = Path(__file__).parent.parent
    
    # 寻找真实的history.json - 优先使用最好的seed
    history_candidates = [
        project_root / 'result' / 'result2' / 'models' / 'seed_1111' / 'history.json',
        project_root / 'result' / 'result2' / 'models' / 'seed_1112' / 'history.json',
        project_root / 'result' / 'result2' / 'models' / 'seed_1113' / 'history.json',
    ]
    
    history_path = None
    for candidate in history_candidates:
        if candidate.exists():
            history_path = candidate
            print(f"Found training history: {candidate}")
            break
    
    if history_path is None:
        print("ERROR: No real training history found.")
        print("Searched paths:")
        for candidate in history_candidates:
            print(f"  - {candidate}")
        print("\nCannot generate training curves without real training records.")
        return 1
    
    output_dir = project_root / 'result' / 'result2' / 'training_visualization'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("=== Generating Training Visualization from Real Records ===")
    
    # 加载真实训练历史
    data = load_real_training_history(history_path)
    num_epochs = len(data['epochs'])
    
    print(f"Loaded {num_epochs} epochs of real training data")
    
    # 保存数据
    save_training_data(data, output_dir)
    
    # 生成各类图表（基于真实记录）
    plot_accuracy_curve(data, output_dir)
    plot_macro_f1_curve(data, output_dir)
    plot_mae_curve(data, output_dir)
    plot_pearson_curve(data, output_dir)
    plot_joint_score_curve(data, output_dir)
    plot_combined_training_dashboard(data, output_dir)
    
    # 生成理论LR调度示意图
    plot_theoretical_lr_schedule(num_epochs, output_dir)
    
    print("\n✓ Training visualization completed successfully")
    print("✓ All curves are from real training records")
    return 0


if __name__ == '__main__':
    sys.exit(main())
