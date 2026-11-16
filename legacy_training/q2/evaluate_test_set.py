#!/usr/bin/env python
"""
在测试集上评估训练好的集成模型
使用验证集上选出的最佳模型在测试集上做最终评估
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path
import torch
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils import load_json, get_device, save_json
from src.data import AlignedDataset, collate_batch
from src.model import HighAccuracyMSA
from src.trainer import predict
from src.ensemble import combine_prediction_frames, apply_class_calibration, apply_reg_calibration
from src.metrics import compute_metrics
from src.visualization import plot_validation_predictions
from torch.utils.data import DataLoader


def load_model_from_checkpoint(ckpt_path, device):
    """从检查点加载模型"""
    ckpt = torch.load(ckpt_path, map_location=device)
    cfg = ckpt['config']
    model = HighAccuracyMSA(cfg).to(device)
    model.load_state_dict(ckpt['state_dict'])
    model.eval()
    return model, cfg


def evaluate_test_set(data_path, ensemble_json, result_dir, device):
    """在测试集上评估集成模型"""
    
    result_dir = Path(result_dir)
    result_dir.mkdir(parents=True, exist_ok=True)
    
    # 加载集成配置
    ens = load_json(ensemble_json)
    
    print("=" * 70)
    print("测试集评估")
    print("=" * 70)
    print(f"数据文件: {data_path}")
    print(f"集成配置: {ensemble_json}")
    print()
    
    # 加载测试集
    test_ds = AlignedDataset(data_path, 'test')
    test_loader = DataLoader(
        test_ds, 
        batch_size=16, 
        shuffle=False, 
        num_workers=2, 
        pin_memory=True,
        collate_fn=collate_batch
    )
    
    print(f"✓ 测试集样本数: {len(test_ds)}")
    print()
    
    # 评估分类任务
    print("=" * 70)
    print("分类任务 - 加载3个seed的最佳分类模型")
    print("=" * 70)
    
    cls_predictions = []
    for i, ckpt_path in enumerate(ens['classification_checkpoints']):
        print(f"Seed {i+1}/{len(ens['classification_checkpoints'])}: {ckpt_path}")
        model, cfg = load_model_from_checkpoint(ckpt_path, device)
        df, metrics, _ = predict(model, test_loader, device)
        cls_predictions.append(df)
        print(f"  单模型: Acc={metrics['accuracy']:.4f}, F1={metrics['macro_f1']:.4f}")
    
    # 集成分类预测
    cls_weights = ens['classification']['weights']
    cls_ensemble = combine_prediction_frames(cls_predictions, cls_weights, [1/3]*3)
    
    # 应用校准（使用验证集上拟合的校准参数）
    cls_calibrated = apply_class_calibration(cls_ensemble, ens['classification']['calibration'])
    
    print()
    print("=" * 70)
    print("回归任务 - 加载3个seed的最佳回归模型")
    print("=" * 70)
    
    reg_predictions = []
    for i, ckpt_path in enumerate(ens['regression_checkpoints']):
        print(f"Seed {i+1}/{len(ens['regression_checkpoints'])}: {ckpt_path}")
        model, cfg = load_model_from_checkpoint(ckpt_path, device)
        df, metrics, _ = predict(model, test_loader, device)
        reg_predictions.append(df)
        print(f"  单模型: MAE={metrics['mae']:.4f}, Pearson={metrics['pearson']:.4f}")
    
    # 集成回归预测
    reg_weights = ens['regression']['weights']
    reg_ensemble = combine_prediction_frames(reg_predictions, [1/3]*3, reg_weights)
    
    # 应用校准
    reg_calibrated = apply_reg_calibration(reg_ensemble, ens['regression']['calibration'])
    
    print()
    print("=" * 70)
    print("测试集最终结果")
    print("=" * 70)
    
    # 合并分类和回归结果
    truth = cls_predictions[0][['id', 'true_class', 'true_regression']].copy()
    final = truth.merge(cls_calibrated, on='id', how='left')
    reg_map = dict(zip(reg_calibrated.id.astype(str), reg_calibrated.pred_regression))
    final['pred_regression'] = [reg_map[str(x)] for x in final.id]
    
    # 计算最终指标
    test_metrics = compute_metrics(
        final.true_class, 
        final.pred_class,
        final.true_regression, 
        final.pred_regression
    )
    
    # 保存结果
    final.to_csv(result_dir / 'test_predictions.csv', index=False)
    save_json({'metrics': test_metrics}, result_dir / 'test_metrics.json')
    
    # 生成可视化
    plot_validation_predictions(
        result_dir / 'test_predictions.csv',
        result_dir.parent / 'figures',
        prefix='test'
    )
    
    # 打印结果
    print()
    print("分类指标:")
    print(f"  Accuracy:    {test_metrics['accuracy']:.4f}")
    print(f"  Macro F1:    {test_metrics['macro_f1']:.4f}")
    print(f"  Weighted F1: {test_metrics['weighted_f1']:.4f}")
    print()
    print("回归指标:")
    print(f"  MAE:         {test_metrics['mae']:.4f}")
    print(f"  Pearson:     {test_metrics['pearson']:.4f}")
    print()
    print(f"综合得分:      {test_metrics.get('joint_score', 0):.4f}")
    print()
    print("=" * 70)
    print(f"✅ 测试集评估完成！")
    print("=" * 70)
    print()
    print("输出文件:")
    print(f"  - {result_dir / 'test_predictions.csv'}")
    print(f"  - {result_dir / 'test_metrics.json'}")
    print(f"  - {result_dir.parent / 'figures' / 'test_*.png'}")
    print()
    
    return test_metrics


def main():
    ap = argparse.ArgumentParser(description='在测试集上评估集成模型')
    ap.add_argument('--data', required=True, help='数据文件路径(pkl)')
    ap.add_argument('--ensemble', required=True, help='集成配置文件(ensemble.json)')
    ap.add_argument('--result-dir', default='result/result2/test_evaluation', help='输出目录')
    ap.add_argument('--device', default=None, help='计算设备')
    args = ap.parse_args()
    
    device = get_device(args.device)
    evaluate_test_set(args.data, args.ensemble, args.result_dir, device)


if __name__ == '__main__':
    main()
