#!/usr/bin/env python3
"""
Q1 with forced alignment: Extract features with word-level temporal alignment.
This replaces the simple truncate-and-pad approach with semantic alignment.
"""
from __future__ import annotations
import argparse
import pickle
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from q1.word_level_aligner import align_video_to_words
from q1.temporal_resampler import align_text_audio_vision, pad_or_truncate_to_fixed_length
from q1.full_timestamp_extractor import FullTimestampExtractor, WordTimestamp, save_timestamp_audit
from q1.load_label_xlsx import load_label_xlsx


def extract_with_alignment(
    video_path: str,
    text: str,
    sample_id: str,
    work_dir: Path,
    config: str
) -> dict:
    """
    Extract features with forced alignment.
    
    Steps:
    1. Run MSA-FET to get raw features (text, audio, vision)
    2. Run Wav2Vec2 aligner to get word timestamps
    3. Resample audio/vision to word boundaries
    4. Align text tokens to words
    5. Pad/truncate to fixed length (50)
    
    Returns:
        {
            'sample_id': str,
            'text': (50, 768),
            'audio': (50, 25),
            'vision': (50, 171),
            'text_lengths': (50,),
            'audio_lengths': (50,),
            'vision_lengths': (50,),
            'words': List[str],
            'alignment_method': 'word-level-forced-alignment',
            'status': 'success' | 'failed',
            'error': str | None
        }
    """
    try:
        # 1. Extract raw features using MSA-FET
        from MSA_FET import FeatureExtractionTool
        
        tool = FeatureExtractionTool(config=config)
        raw_features = tool.run_single(
            in_file=video_path,
            text=text
        )
        
        # Get features (variable length)
        text_feat = np.asarray(raw_features['text'])  # (N_tokens, 768)
        audio_feat = np.asarray(raw_features['audio'])  # (T_audio, 25)
        vision_feat = np.asarray(raw_features['vision'])  # (T_vision, 171)
        
        # 2. Get word-level timestamps
        alignment_json = work_dir / 'alignments' / f'{sample_id}.json'
        alignment_json.parent.mkdir(parents=True, exist_ok=True)
        
        word_segments = align_video_to_words(
            video_path=video_path,
            text=text,
            output_json=str(alignment_json)
        )
        
        # 3. Align all modalities to word boundaries
        aligned = align_text_audio_vision(
            text_features=text_feat,
            audio_features=audio_feat,
            vision_features=vision_feat,
            alignment_json=str(alignment_json),
            audio_fps=raw_features.get('audio_fps', 50.0),
            vision_fps=raw_features.get('vision_fps', 30.0)
        )
        
        # 4. Pad/truncate to fixed length
        final = pad_or_truncate_to_fixed_length(aligned, target_length=50)
        
        # 5. 提取完整时间戳信息
        extractor = FullTimestampExtractor()
        
        # 将word_segments转换为WordTimestamp对象
        word_timestamps = [
            WordTimestamp(
                word=seg.word,
                start_sec=seg.start_sec,
                end_sec=seg.end_sec,
                confidence=seg.confidence,
                word_index=i
            )
            for i, seg in enumerate(word_segments)
        ]
        
        # 获取视频时长
        video_duration = word_segments[-1].end_sec if word_segments else 0.0
        
        # 提取完整时间戳
        timestamp_data = extractor.extract_full_timestamps(
            sample_id=sample_id,
            video_duration_sec=video_duration,
            words=word_timestamps,
            audio_features=audio_feat,
            vision_features=vision_feat,
            audio_fps=raw_features.get('audio_fps', 50.0),
            vision_fps=raw_features.get('vision_fps', 30.0),
            n_unified_windows=50
        )
        
        # 保存时间戳审计文件
        timestamp_json = work_dir / 'timestamp_audits' / f'{sample_id}.json'
        save_timestamp_audit(timestamp_data, str(timestamp_json))
        
        return {
            'sample_id': sample_id,
            'text': final['text'],
            'audio': final['audio'],
            'vision': final['vision'],
            'text_lengths': final['text_lengths'],
            'audio_lengths': final['audio_lengths'],
            'vision_lengths': final['vision_lengths'],
            'words': final['words'],
            'alignment_method': 'word-level-forced-alignment',
            'has_timestamp_mapping': True,
            'n_words': len(word_segments),
            'timestamp_audit_file': str(timestamp_json),
            'status': 'success',
            'error': None
        }
        
    except Exception as e:
        return {
            'sample_id': sample_id,
            'text': np.zeros((50, 768)),
            'audio': np.zeros((50, 25)),
            'vision': np.zeros((50, 171)),
            'text_lengths': np.zeros(50, dtype=int),
            'audio_lengths': np.zeros(50, dtype=int),
            'vision_lengths': np.zeros(50, dtype=int),
            'words': ['<ERROR>'] * 50,
            'alignment_method': 'word-level-forced-alignment',
            'has_timestamp_mapping': False,
            'n_words': 0,
            'status': 'failed',
            'error': str(e)
        }


def run_q1_with_forced_alignment(
    video_root: str,
    label_xlsx: str,
    result_dir: str,
    workers: int = 4,
    config: str = 'aligned'
):
    """Main Q1 pipeline with forced alignment."""
    
    out = Path(result_dir)
    out.mkdir(parents=True, exist_ok=True)
    work_dir = out / 'forced_alignment_work'
    work_dir.mkdir(exist_ok=True)
    
    # Load manifest (使用自定义加载器避免pandas/pyarrow bug)
    data = load_label_xlsx(label_xlsx)
    
    # 兼容字典格式和DataFrame格式
    if isinstance(data, list):
        print("⚠ Using dict list format due to pandas 3.0 bug")
        # 直接使用字典列表，不构造DataFrame
        records = data
    else:
        # 如果是DataFrame，转换为字典列表
        records = data.to_dict('records')
    
    tasks = []
    label_map = {}
    
    for row in records:
        video_id = str(row['video_id'])
        clip_id = str(row['clip_id'])
        sample_id = f"{video_id}$_${clip_id}"
        video_path = Path(video_root) / video_id / f"{clip_id}.mp4"
        
        if not video_path.exists():
            print(f"⚠ Video not found: {video_path}")
            continue
        
        tasks.append({
            'video_path': str(video_path),
            'text': str(row['text']),
            'sample_id': sample_id,
            'work_dir': work_dir,
            'config': config
        })
        
        label_map[sample_id] = row['label']
    
    print(f"Processing {len(tasks)} videos with forced alignment...")
    
    # Process in parallel
    results = []
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(
                extract_with_alignment,
                task['video_path'],
                task['text'],
                task['sample_id'],
                task['work_dir'],
                task['config']
            ): task
            for task in tasks
        }
        
        for future in tqdm(as_completed(futures), total=len(futures)):
            result = future.result()
            results.append(result)
    
    # Organize into dataset format
    dataset = {
        'test': {
            'id': [],
            'text': [],
            'audio': [],
            'vision': [],
            'text_lengths': [],
            'audio_lengths': [],
            'vision_lengths': [],
            'words': [],
            'label': []  # Will be filled from manifest
        }
    }
    
    success_count = 0
    for res in results:
        if res['status'] == 'success':
            success_count += 1
        
        dataset['test']['id'].append(res['sample_id'])
        dataset['test']['text'].append(res['text'])
        dataset['test']['audio'].append(res['audio'])
        dataset['test']['vision'].append(res['vision'])
        dataset['test']['text_lengths'].append(res['text_lengths'])
        dataset['test']['audio_lengths'].append(res['audio_lengths'])
        dataset['test']['vision_lengths'].append(res['vision_lengths'])
        dataset['test']['words'].append(res['words'])
        dataset['test']['label'].append(label_map.get(res['sample_id'], 0.0))
    
    # Convert lists to arrays
    for key in ['text', 'audio', 'vision', 'text_lengths', 'audio_lengths', 'vision_lengths']:
        dataset['test'][key] = np.array(dataset['test'][key])
    
    # Save
    output_pkl = out / 'features_aligned_forced.pkl'
    with open(output_pkl, 'wb') as f:
        pickle.dump(dataset, f)
    
    print(f"\n✓ Forced alignment complete!")
    print(f"  Success: {success_count}/{len(results)}")
    print(f"  Output: {output_pkl}")
    
    # Generate audit report
    audit_records = []
    for res in results:
        audit_records.append({
            'sample_id': res['sample_id'],
            'alignment_method': res['alignment_method'],
            'has_timestamp_mapping': res['has_timestamp_mapping'],
            'n_words': res.get('n_words', 0),
            'status': res['status'],
            'error': res['error']
        })
    
    # Save audit report (绕过pandas DataFrame构造bug)
    audit_csv = out / 'forced_alignment_audit.csv'
    if audit_records:
        import csv
        with open(audit_csv, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=audit_records[0].keys())
            writer.writeheader()
            writer.writerows(audit_records)
        print(f"  Audit: {audit_csv}")
    else:
        print("  No audit records to save")
    
    return output_pkl


def main():
    ap = argparse.ArgumentParser(
        description="Q1 with word-level forced alignment"
    )
    ap.add_argument('--video-root', required=True)
    ap.add_argument('--label-xlsx', required=True)
    ap.add_argument('--result-dir', default=str(ROOT / 'result/result1'))
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--config', default='aligned')
    args = ap.parse_args()
    
    run_q1_with_forced_alignment(
        video_root=args.video_root,
        label_xlsx=args.label_xlsx,
        result_dir=args.result_dir,
        workers=args.workers,
        config=args.config
    )


if __name__ == '__main__':
    main()
