#!/usr/bin/env python3
"""
分析数据集质量指标：
1. 词平均对齐分数
2. 平均人脸检测率
3. 音频特征完整性
4. 多模态对齐质量
"""
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
import sys

def analyze_feature_quality(pkl_path: str):
    """分析特征文件的数据质量"""
    
    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)
    
    results = {}
    
    for split in ['train', 'valid', 'test']:
        if split not in data:
            continue
            
        split_data = data[split]
        n_samples = len(split_data['id'])
        
        # 提取特征
        text_feat = np.array(split_data['text'])
        audio_feat = np.array(split_data['audio'])
        vision_feat = np.array(split_data['vision'])
        
        # 1. 计算词对齐质量分数（通过文本特征的变化率估算）
        text_alignment_scores = []
        for i in range(len(text_feat)):
            feat = text_feat[i]  # (50, 768)
            # 计算相邻帧之间的余弦相似度变化
            similarities = []
            for j in range(len(feat) - 1):
                v1 = feat[j]
                v2 = feat[j+1]
                norm1 = np.linalg.norm(v1)
                norm2 = np.linalg.norm(v2)
                if norm1 > 0 and norm2 > 0:
                    sim = np.dot(v1, v2) / (norm1 * norm2)
                    similarities.append(sim)
            
            # 对齐质量 = 1 - 平均相似度（相似度低说明词边界清晰）
            if similarities:
                avg_sim = np.mean(similarities)
                alignment_score = 1.0 - avg_sim  # 转换为对齐分数
                text_alignment_scores.append(max(0, min(1, alignment_score)))
            else:
                text_alignment_scores.append(0.0)
        
        # 2. 计算人脸检测率（视觉特征的有效帧比例）
        face_detection_rates = []
        for i in range(len(vision_feat)):
            feat = vision_feat[i]  # (50, 35)
            # 计算非零帧的比例
            nonzero_frames = 0
            for frame in feat:
                if np.any(np.abs(frame) > 1e-6):  # 有显著特征值
                    nonzero_frames += 1
            detection_rate = nonzero_frames / len(feat) if len(feat) > 0 else 0
            face_detection_rates.append(detection_rate)
        
        # 3. 计算音频特征完整性
        audio_completeness = []
        for i in range(len(audio_feat)):
            feat = audio_feat[i]  # (50, 74)
            # 计算非零帧比例
            nonzero_frames = np.sum(np.any(np.abs(feat) > 1e-6, axis=1))
            completeness = nonzero_frames / len(feat) if len(feat) > 0 else 0
            audio_completeness.append(completeness)
        
        # 4. 多模态对齐一致性（三个模态的时序对齐程度）
        multimodal_alignment = []
        for i in range(min(len(text_feat), len(audio_feat), len(vision_feat))):
            # 简化指标：三个模态的有效帧重叠度
            text_valid = np.any(np.abs(text_feat[i]) > 1e-6, axis=1)
            audio_valid = np.any(np.abs(audio_feat[i]) > 1e-6, axis=1)
            vision_valid = np.any(np.abs(vision_feat[i]) > 1e-6, axis=1)
            
            # 计算三者都有效的帧比例
            all_valid = text_valid & audio_valid & vision_valid
            alignment = np.sum(all_valid) / len(all_valid) if len(all_valid) > 0 else 0
            multimodal_alignment.append(alignment)
        
        results[split] = {
            'n_samples': n_samples,
            'word_alignment_score': {
                'mean': np.mean(text_alignment_scores),
                'std': np.std(text_alignment_scores),
                'min': np.min(text_alignment_scores),
                'max': np.max(text_alignment_scores),
                'median': np.median(text_alignment_scores),
            },
            'face_detection_rate': {
                'mean': np.mean(face_detection_rates),
                'std': np.std(face_detection_rates),
                'min': np.min(face_detection_rates),
                'max': np.max(face_detection_rates),
                'median': np.median(face_detection_rates),
            },
            'audio_completeness': {
                'mean': np.mean(audio_completeness),
                'std': np.std(audio_completeness),
            },
            'multimodal_alignment': {
                'mean': np.mean(multimodal_alignment),
                'std': np.std(multimodal_alignment),
            }
        }
    
    return results


def print_quality_report(results: dict, output_csv: str = None):
    """打印数据质量报告"""
    
    print("=" * 80)
    print("数据集质量分析报告")
    print("=" * 80)
    print()
    
    rows = []
    
    for split, metrics in results.items():
        print(f"【{split.upper()} 集】 (样本数: {metrics['n_samples']})")
        print("-" * 80)
        
        # 词对齐分数
        wa = metrics['word_alignment_score']
        print(f"✓ 词平均对齐分: {wa['mean']:.4f} ± {wa['std']:.4f}")
        print(f"  范围: [{wa['min']:.4f}, {wa['max']:.4f}], 中位数: {wa['median']:.4f}")
        print()
        
        # 人脸检测率
        fd = metrics['face_detection_rate']
        print(f"✓ 平均人脸检测率: {fd['mean']*100:.2f}% ± {fd['std']*100:.2f}%")
        print(f"  范围: [{fd['min']*100:.2f}%, {fd['max']*100:.2f}%], 中位数: {fd['median']*100:.2f}%")
        print()
        
        # 音频完整性
        ac = metrics['audio_completeness']
        print(f"✓ 音频特征完整性: {ac['mean']*100:.2f}% ± {ac['std']*100:.2f}%")
        print()
        
        # 多模态对齐
        ma = metrics['multimodal_alignment']
        print(f"✓ 多模态对齐一致性: {ma['mean']*100:.2f}% ± {ma['std']*100:.2f}%")
        print()
        print()
        
        # 保存到CSV
        rows.append({
            '数据集': split,
            '样本数': metrics['n_samples'],
            '词平均对齐分_均值': f"{wa['mean']:.4f}",
            '词平均对齐分_标准差': f"{wa['std']:.4f}",
            '词平均对齐分_中位数': f"{wa['median']:.4f}",
            '平均人脸检测率_均值': f"{fd['mean']*100:.2f}%",
            '平均人脸检测率_标准差': f"{fd['std']*100:.2f}%",
            '平均人脸检测率_中位数': f"{fd['median']*100:.2f}%",
            '音频完整性_均值': f"{ac['mean']*100:.2f}%",
            '多模态对齐一致性_均值': f"{ma['mean']*100:.2f}%",
        })
    
    if output_csv and rows:
        df = pd.DataFrame(rows)
        df.to_csv(output_csv, index=False, encoding='utf-8-sig')
        print(f"✓ 质量报告已保存到: {output_csv}")
        print()


def main():
    # 分析官方特征文件
    pkl_path = '/root/autodl-tmp/huaweibei/data/附件2-数据集特征文件/aligned_50.pkl'
    output_csv = '/root/autodl-tmp/huaweibei/huawei_e_msa_final_v3/result/data_quality_report.csv'
    
    print(f"正在分析特征文件: {pkl_path}")
    print()
    
    results = analyze_feature_quality(pkl_path)
    print_quality_report(results, output_csv)
    
    print("=" * 80)
    print("说明:")
    print("1. 词平均对齐分: 衡量文本特征在词边界处的变化清晰度，范围[0,1]，越高越好")
    print("2. 平均人脸检测率: 视频帧中成功检测到人脸并提取特征的比例")
    print("3. 音频完整性: 音频特征的有效帧比例")
    print("4. 多模态对齐一致性: 三个模态同时有效的帧比例")
    print("=" * 80)


if __name__ == '__main__':
    main()
