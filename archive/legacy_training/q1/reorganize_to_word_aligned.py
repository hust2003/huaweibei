#!/usr/bin/env python3
"""
基于真实CTC word boundaries重组已有特征
从 features_raw.pkl 的序列级特征重组为word-aligned特征
"""
import warnings
warnings.filterwarnings('ignore')
import numpy as np
import pickle
import json
from pathlib import Path
from tqdm import tqdm


def load_existing_features():
    """加载已有的原始特征"""
    with open('result/result1/features_raw.pkl', 'rb') as f:
        data = pickle.load(f)
    
    # 附件1的100个样本在test split
    test_data = data['test']
    
    return {
        'sample_ids': test_data['id'],  # (100,)
        'text': test_data['text'],  # (100, 64, 768)
        'audio': test_data['audio'],  # (100, 2156, 25)
        'vision': test_data['vision'],  # (100, 651, 171)
        'audio_lengths': test_data['audio_lengths'],  # (100,)
        'vision_lengths': test_data['vision_lengths'],  # (100,)
        'labels': test_data['regression_labels'],  # (100,)
        'raw_text': test_data['raw_text']  # (100,)
    }


def reorganize_to_word_aligned(existing_feats, alignments_dir, max_words=50):
    """
    将序列级特征重组为word-aligned特征
    """
    n_samples = len(existing_feats['sample_ids'])
    
    # 初始化输出
    text_word_aligned = np.zeros((n_samples, max_words, 768), dtype=np.float32)
    audio_word_aligned = np.zeros((n_samples, max_words, 25), dtype=np.float32)
    vision_word_aligned = np.zeros((n_samples, max_words, 171), dtype=np.float32)
    
    word_masks = np.zeros((n_samples, max_words), dtype=np.float32)
    audio_masks = np.zeros((n_samples, max_words), dtype=np.float32)
    vision_masks = np.zeros((n_samples, max_words), dtype=np.float32)
    
    metadata = []
    
    print("重组特征到word-aligned格式...")
    
    for i in tqdm(range(n_samples)):
        sample_id = existing_feats['sample_ids'][i]
        
        # 加载CTC alignment
        align_file = Path(alignments_dir) / f"{sample_id}.json"
        
        if not align_file.exists():
            metadata.append({
                'sample_id': sample_id,
                'status': 'missing_alignment',
                'n_words': 0
            })
            continue
        
        with open(align_file) as f:
            alignment = json.load(f)
        
        if alignment['status'] != 'success' or alignment['n_words'] == 0:
            metadata.append({
                'sample_id': sample_id,
                'status': 'failed_alignment',
                'n_words': 0
            })
            continue
        
        words = alignment['words']
        n_words = min(len(words), max_words)
        duration = alignment['duration_sec']
        
        # 获取该样本的原始特征
        text_seq = existing_feats['text'][i]  # (64, 768)
        audio_seq = existing_feats['audio'][i]  # (2156, 25)
        vision_seq = existing_feats['vision'][i]  # (651, 171)
        
        audio_len = existing_feats['audio_lengths'][i]
        vision_len = existing_feats['vision_lengths'][i]
        
        # 对每个word，从序列中提取对应时间区间的特征
        for w_idx in range(n_words):
            word = words[w_idx]
            start_sec = word['start']
            end_sec = word['end']
            
            # 1. Text: 简化方法 - 均匀映射BERT tokens到words
            # 更准确的方法需要word_ids()，这里先用简化版
            text_start_idx = int(w_idx * len(text_seq) / alignment['n_words'])
            text_end_idx = int((w_idx + 1) * len(text_seq) / alignment['n_words'])
            text_end_idx = max(text_start_idx + 1, text_end_idx)
            text_end_idx = min(text_end_idx, len(text_seq))
            
            if text_end_idx > text_start_idx:
                text_word_aligned[i, w_idx] = text_seq[text_start_idx:text_end_idx].mean(axis=0)
                word_masks[i, w_idx] = 1
            
            # 2. Audio: 基于真实时间映射
            if duration > 0 and audio_len > 0:
                audio_start_frame = int(start_sec / duration * audio_len)
                audio_end_frame = int(end_sec / duration * audio_len)
                audio_start_frame = max(0, min(audio_start_frame, audio_len - 1))
                audio_end_frame = max(audio_start_frame + 1, min(audio_end_frame, audio_len))
                
                if audio_end_frame > audio_start_frame:
                    audio_word_aligned[i, w_idx] = audio_seq[audio_start_frame:audio_end_frame].mean(axis=0)
                    audio_masks[i, w_idx] = 1
            
            # 3. Vision: 基于真实时间映射
            if duration > 0 and vision_len > 0:
                vision_start_frame = int(start_sec / duration * vision_len)
                vision_end_frame = int(end_sec / duration * vision_len)
                vision_start_frame = max(0, min(vision_start_frame, vision_len - 1))
                vision_end_frame = max(vision_start_frame + 1, min(vision_end_frame, vision_len))
                
                if vision_end_frame > vision_start_frame:
                    vision_word_aligned[i, w_idx] = vision_seq[vision_start_frame:vision_end_frame].mean(axis=0)
                    vision_masks[i, w_idx] = 1
        
        metadata.append({
            'sample_id': sample_id,
            'status': 'success',
            'n_words': n_words,
            'n_words_original': alignment['n_words'],
            'truncated': alignment['n_words'] > max_words
        })
    
    return {
        'text': text_word_aligned,
        'audio': audio_word_aligned,
        'vision': vision_word_aligned,
        'word_mask': word_masks,
        'audio_mask': audio_masks,
        'vision_mask': vision_masks,
        'labels': existing_feats['labels'],
        'sample_ids': existing_feats['sample_ids'],
        'metadata': metadata
    }


def main():
    print("="*80)
    print("Q1特征重组: 基于真实CTC word boundaries")
    print("="*80)
    
    # 1. 加载已有特征
    print("\n加载已有特征...")
    existing_feats = load_existing_features()
    print(f"✓ 加载 {len(existing_feats['sample_ids'])} 个样本")
    print(f"  Text shape: {existing_feats['text'].shape}")
    print(f"  Audio shape: {existing_feats['audio'].shape}")
    print(f"  Vision shape: {existing_feats['vision'].shape}")
    
    # 2. 重组为word-aligned
    print("\n重组特征...")
    word_aligned = reorganize_to_word_aligned(
        existing_feats,
        alignments_dir='result/result1_final/alignments',
        max_words=50
    )
    
    # 3. 统计
    print(f"\n{'='*80}")
    print("特征重组完成")
    print(f"{'='*80}")
    print(f"Text:   {word_aligned['text'].shape}")
    print(f"Audio:  {word_aligned['audio'].shape}")
    print(f"Vision: {word_aligned['vision'].shape}")
    print(f"Labels: {word_aligned['labels'].shape}")
    
    print(f"\n平均有效词数: {word_aligned['word_mask'].sum(axis=1).mean():.1f}")
    print(f"平均audio有效: {word_aligned['audio_mask'].sum(axis=1).mean():.1f}")
    print(f"平均vision有效: {word_aligned['vision_mask'].sum(axis=1).mean():.1f}")
    
    # 4. 保存
    output_dir = Path('result/result1_final')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    output_file = output_dir / 'features_word_aligned_50.pkl'
    with open(output_file, 'wb') as f:
        pickle.dump(word_aligned, f)
    
    print(f"\n✓ 保存: {output_file}")
    
    # 保存统计
    stats = {
        'n_samples': int(len(word_aligned['sample_ids'])),
        'text_shape': list(word_aligned['text'].shape),
        'audio_shape': list(word_aligned['audio'].shape),
        'vision_shape': list(word_aligned['vision'].shape),
        'max_words': 50,
        'avg_words_per_sample': float(word_aligned['word_mask'].sum(axis=1).mean()),
        'avg_audio_valid': float(word_aligned['audio_mask'].sum(axis=1).mean()),
        'avg_vision_valid': float(word_aligned['vision_mask'].sum(axis=1).mean()),
        'method': 'CTC_word_boundary_based_reorganization',
        'source': 'features_raw.pkl (test split)'
    }
    
    stats_file = output_dir / 'feature_stats.json'
    with open(stats_file, 'w') as f:
        json.dump(stats, f, indent=2)
    
    print(f"✓ 统计: {stats_file}")
    print(f"{'='*80}\n")
    
    return word_aligned


if __name__ == '__main__':
    main()
