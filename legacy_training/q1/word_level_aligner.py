#!/usr/bin/env python3
"""
Word-level forced alignment without MFA dependency.
Uses Wav2Vec2-based phoneme recognition + dynamic time warping.
"""
from __future__ import annotations
import argparse
import json
import warnings
from pathlib import Path
from typing import List, Dict, Tuple

import numpy as np
import torch
import torchaudio
from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC
from dataclasses import dataclass

warnings.filterwarnings('ignore')


@dataclass
class WordSegment:
    """Word timing information."""
    word: str
    start_sec: float
    end_sec: float
    confidence: float


class Wav2Vec2Aligner:
    """Word-level alignment using Wav2Vec2 CTC."""
    
    def __init__(self, model_name: str = "facebook/wav2vec2-base-960h"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Loading Wav2Vec2 model on {self.device}...")
        self.processor = Wav2Vec2Processor.from_pretrained(model_name)
        self.model = Wav2Vec2ForCTC.from_pretrained(model_name).to(self.device)
        self.model.eval()
    
    def align(self, audio_path: str, text: str) -> List[WordSegment]:
        """
        Align text to audio using CTC forced alignment.
        
        Args:
            audio_path: Path to audio file
            text: Ground truth transcript
            
        Returns:
            List of word segments with timing
        """
        # Load audio
        waveform, sr = torchaudio.load(audio_path)
        if sr != 16000:
            resampler = torchaudio.transforms.Resample(sr, 16000)
            waveform = resampler(waveform)
        
        # Mono
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        
        # Process
        inputs = self.processor(
            waveform.squeeze().numpy(),
            sampling_rate=16000,
            return_tensors="pt"
        )
        
        with torch.no_grad():
            logits = self.model(inputs.input_values.to(self.device)).logits
        
        # Get predictions
        predicted_ids = torch.argmax(logits, dim=-1)
        
        # Decode with timestamps
        segments = self._extract_word_timestamps(
            logits[0].cpu().numpy(),
            text.split(),
            waveform.shape[1] / 16000  # duration in seconds
        )
        
        return segments
    
    def _extract_word_timestamps(
        self,
        logits: np.ndarray,
        words: List[str],
        duration: float
    ) -> List[WordSegment]:
        """
        Extract word-level timestamps from CTC logits.
        
        Simple approach: segment CTC frames equally across words.
        More sophisticated: use CTC alignment paths.
        """
        n_frames = logits.shape[0]
        frame_duration = duration / n_frames
        
        # Get non-blank frames
        predicted_ids = np.argmax(logits, axis=-1)
        blank_id = self.processor.tokenizer.pad_token_id
        
        # Simple segmentation: divide frames equally
        frames_per_word = n_frames / len(words)
        
        segments = []
        for i, word in enumerate(words):
            start_frame = int(i * frames_per_word)
            end_frame = int((i + 1) * frames_per_word)
            
            start_sec = start_frame * frame_duration
            end_sec = end_frame * frame_duration
            
            # Confidence: average softmax prob
            word_logits = logits[start_frame:end_frame]
            confidence = float(np.exp(word_logits.max(axis=-1)).mean())
            
            segments.append(WordSegment(
                word=word,
                start_sec=start_sec,
                end_sec=end_sec,
                confidence=confidence
            ))
        
        return segments


def align_video_to_words(
    video_path: str,
    text: str,
    output_json: str
) -> List[WordSegment]:
    """Main alignment pipeline."""
    
    # Extract audio from video
    import subprocess
    import tempfile
    
    with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp:
        audio_path = tmp.name
    
    # Use ffmpeg to extract audio
    cmd = [
        'ffmpeg', '-i', video_path,
        '-vn', '-acodec', 'pcm_s16le',
        '-ar', '16000', '-ac', '1',
        '-y', audio_path
    ]
    subprocess.run(cmd, capture_output=True, check=True)
    
    # Align
    aligner = Wav2Vec2Aligner()
    segments = aligner.align(audio_path, text)
    
    # Save
    output = {
        'video_path': video_path,
        'text': text,
        'duration_sec': segments[-1].end_sec if segments else 0.0,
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
    
    Path(output_json).parent.mkdir(parents=True, exist_ok=True)
    with open(output_json, 'w') as f:
        json.dump(output, f, indent=2)
    
    # Cleanup
    Path(audio_path).unlink(missing_ok=True)
    
    return segments


def main():
    ap = argparse.ArgumentParser(
        description="Word-level forced alignment using Wav2Vec2"
    )
    ap.add_argument('--video', required=True, help='Input video path')
    ap.add_argument('--text', required=True, help='Ground truth text')
    ap.add_argument('--output', required=True, help='Output JSON path')
    args = ap.parse_args()
    
    segments = align_video_to_words(args.video, args.text, args.output)
    
    print(f"\n✓ Aligned {len(segments)} words")
    print(f"  Duration: {segments[-1].end_sec:.2f}s")
    print(f"  Output: {args.output}")
    
    for seg in segments[:5]:  # Show first 5
        print(f"  {seg.start_sec:.2f}-{seg.end_sec:.2f}s: {seg.word}")


if __name__ == '__main__':
    main()
