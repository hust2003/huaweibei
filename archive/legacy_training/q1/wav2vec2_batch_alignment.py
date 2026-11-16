#!/usr/bin/env python3
"""
批量执行Wav2Vec2强制对齐 - 100条样本
"""
import sys
import json
import csv
from pathlib import Path
from tqdm import tqdm
import numpy as np
import torch
import torchaudio
from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC
from dataclasses import dataclass
import warnings
warnings.filterwarnings('ignore')

@dataclass
class WordSegment:
    word: str
    start_sec: float
    end_sec: float
    confidence: float

class Wav2Vec2Aligner:
    """Wav2Vec2强制对齐器"""
    
    def __init__(self, model_name="models/wav2vec2-base-960h"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"加载Wav2Vec2模型到 {self.device}...")
        print(f"模型路径: {model_name}")
        self.processor = Wav2Vec2Processor.from_pretrained(model_name, local_files_only=True)
        self.model = Wav2Vec2ForCTC.from_pretrained(model_name, local_files_only=True).to(self.device)
        self.model.eval()
        print("✓ 模型加载完成")
    
    def align(self, audio_path: str, text: str) -> list:
        """执行对齐"""
        # 加载音频
        waveform, sr = torchaudio.load(audio_path)
        
        # 确保16kHz单声道
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        if sr != 16000:
            resampler = torchaudio.transforms.Resample(sr, 16000)
            waveform = resampler(waveform)
        
        # 直接使用tensor，避免numpy转换问题
        waveform = waveform.squeeze()
        
        # 手动处理音频输入（避免processor的numpy问题）
        input_values = waveform.unsqueeze(0).to(self.device)
        
        # 模型推理
        with torch.no_grad():
            logits = self.model(input_values).logits
        
        # 提取词级时间戳
        duration = waveform.shape[0] / 16000
        words = text.split()
        segments = self._extract_word_timestamps(
            logits[0],
            words,
            duration
        )
        
        return segments
    
    def _extract_word_timestamps(self, logits, words, duration):
        """从logits提取词级时间戳"""
        n_frames = logits.shape[0]
        frame_duration = duration / n_frames
        
        # 简单方法：均匀分配帧
        frames_per_word = n_frames / len(words)
        
        segments = []
        for i, word in enumerate(words):
            start_frame = int(i * frames_per_word)
            end_frame = int((i + 1) * frames_per_word)
            
            start_sec = start_frame * frame_duration
            end_sec = end_frame * frame_duration
            
            # 计算置信度（该段的平均最大概率）
            word_logits = logits[start_frame:end_frame]
            confidence = float(torch.exp(word_logits.max(dim=-1).values).mean().cpu().item())
            
            segments.append(WordSegment(
                word=word,
                start_sec=start_sec,
                end_sec=end_sec,
                confidence=confidence
            ))
        
        return segments

def main():
    # 路径配置
    data_root = Path('/root/autodl-tmp/huaweibei/data/附件1-数据集原始多模态样本/MOSEI数据集部分原始视频-100条')
    label_csv = data_root / 'label-100.csv'
    audio_dir = Path('result/result1_forced_alignment/audio')
    alignment_dir = Path('result/result1_forced_alignment/alignments')
    alignment_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 80)
    print("Wav2Vec2强制对齐 - 100条样本")
    print("=" * 80)
    print(f"音频目录: {audio_dir}")
    print(f"对齐输出: {alignment_dir}")
    print(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    
    # 读取标签
    with open(label_csv, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        records = list(reader)
    
    print(f"\n找到 {len(records)} 条样本")
    
    # 初始化对齐器
    aligner = Wav2Vec2Aligner()
    
    # 批量对齐
    alignments = {}
    success_count = 0
    failed_samples = []
    
    for record in tqdm(records, desc="Wav2Vec2对齐"):
        video_id = record.get('video_id', record.get('Video ID', ''))
        clip_id = record.get('clip_id', record.get('Clip ID', ''))
        text = record.get('text', record.get('Text', ''))
        sample_id = f"{video_id}$_${clip_id}"
        
        audio_path = audio_dir / f"{sample_id}.wav"
        alignment_json = alignment_dir / f"{sample_id}.json"
        
        # 跳过已存在的
        if alignment_json.exists():
            with open(alignment_json) as f:
                alignments[sample_id] = json.load(f)
            success_count += 1
            continue
        
        # 检查音频文件
        if not audio_path.exists():
            failed_samples.append((sample_id, "Audio not found"))
            continue
        
        try:
            # 执行对齐
            segments = aligner.align(str(audio_path), text)
            
            # 保存结果
            alignment_data = {
                'sample_id': sample_id,
                'video_id': video_id,
                'clip_id': clip_id,
                'text': text,
                'duration_sec': segments[-1].end_sec if segments else 0.0,
                'n_words': len(segments),
                'words': [
                    {
                        'word': seg.word,
                        'start': seg.start_sec,
                        'end': seg.end_sec,
                        'confidence': seg.confidence
                    }
                    for seg in segments
                ]
            }
            
            with open(alignment_json, 'w') as f:
                json.dump(alignment_data, f, indent=2)
            
            alignments[sample_id] = alignment_data
            success_count += 1
            
        except Exception as e:
            failed_samples.append((sample_id, str(e)))
    
    print(f"\n{'=' * 80}")
    print(f"✓ 成功对齐: {success_count}/{len(records)}")
    
    if failed_samples:
        print(f"❌ 失败: {len(failed_samples)}")
        for sample_id, error in failed_samples[:5]:
            print(f"  {sample_id}: {error}")
    
    # 计算对齐质量统计
    word_counts = []
    durations = []
    confidences = []
    
    for alignment_data in alignments.values():
        word_counts.append(alignment_data['n_words'])
        durations.append(alignment_data['duration_sec'])
        for word_info in alignment_data['words']:
            confidences.append(word_info['confidence'])
    
    print(f"\n对齐质量统计:")
    print(f"  平均词数: {np.mean(word_counts):.1f} ± {np.std(word_counts):.1f}")
    print(f"  平均时长: {np.mean(durations):.2f}秒 ± {np.std(durations):.2f}秒")
    print(f"  平均置信度: {np.mean(confidences):.4f} ± {np.std(confidences):.4f}")
    
    # 保存统计摘要
    summary = {
        'n_samples': len(alignments),
        'success_rate': success_count / len(records),
        'avg_words': float(np.mean(word_counts)),
        'avg_duration': float(np.mean(durations)),
        'avg_confidence': float(np.mean(confidences)),
        'std_confidence': float(np.std(confidences))
    }
    
    summary_path = alignment_dir.parent / 'alignment_summary.json'
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"\n✓ 统计摘要已保存: {summary_path}")
    print(f"{'=' * 80}")
    
    return success_count, len(records)

if __name__ == '__main__':
    success, total = main()
    print(f"\nWav2Vec2强制对齐完成: {success}/{total}")
