#!/usr/bin/env python3
"""
Resample Audio/Vision features to align with word boundaries.
This is the core module for temporal alignment.
"""
from __future__ import annotations
import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple
from scipy import interpolate


def load_word_timestamps(alignment_json: str) -> List[Dict]:
    """Load word-level timestamps from alignment JSON."""
    with open(alignment_json) as f:
        data = json.load(f)
    return data['words']


def resample_to_word_boundaries(
    features: np.ndarray,
    original_fps: float,
    word_timestamps: List[Dict],
    aggregation: str = 'mean'
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Resample features to align with word boundaries.
    
    Args:
        features: (T, D) array of temporal features
        original_fps: Original frame rate (fps for vision, samples/sec for audio)
        word_timestamps: List of {'word', 'start', 'end', 'confidence'}
        aggregation: How to aggregate frames within word span ('mean', 'max', 'first', 'last')
        
    Returns:
        resampled_features: (N_words, D) array
        word_lengths: (N_words,) array of original frame counts per word
    """
    T, D = features.shape
    N_words = len(word_timestamps)
    
    resampled = np.zeros((N_words, D), dtype=features.dtype)
    word_lengths = np.zeros(N_words, dtype=int)
    
    for i, word_info in enumerate(word_timestamps):
        start_sec = word_info['start']
        end_sec = word_info['end']
        
        # Convert time to frame indices
        start_frame = int(start_sec * original_fps)
        end_frame = int(end_sec * original_fps)
        
        # Clip to valid range
        start_frame = max(0, min(start_frame, T - 1))
        end_frame = max(start_frame + 1, min(end_frame, T))
        
        # Extract segment
        segment = features[start_frame:end_frame]
        
        if len(segment) == 0:
            # Edge case: use nearest frame
            resampled[i] = features[min(start_frame, T - 1)]
            word_lengths[i] = 1
        else:
            # Aggregate
            if aggregation == 'mean':
                resampled[i] = segment.mean(axis=0)
            elif aggregation == 'max':
                resampled[i] = segment.max(axis=0)
            elif aggregation == 'first':
                resampled[i] = segment[0]
            elif aggregation == 'last':
                resampled[i] = segment[-1]
            else:
                raise ValueError(f"Unknown aggregation: {aggregation}")
            
            word_lengths[i] = len(segment)
    
    return resampled, word_lengths


def align_text_audio_vision(
    text_features: np.ndarray,  # (N_tokens, 768)
    audio_features: np.ndarray,  # (T_audio, 25)
    vision_features: np.ndarray,  # (T_vision, 171)
    alignment_json: str,
    audio_fps: float = 50.0,  # openSMILE typically 50 fps
    vision_fps: float = 30.0,  # Video frame rate
) -> Dict[str, np.ndarray]:
    """
    Align all three modalities to word boundaries.
    
    Returns:
        {
            'text': (N_words, 768),
            'audio': (N_words, 25),
            'vision': (N_words, 171),
            'text_lengths': (N_words,),
            'audio_lengths': (N_words,),
            'vision_lengths': (N_words,),
            'words': List[str]
        }
    """
    word_timestamps = load_word_timestamps(alignment_json)
    N_words = len(word_timestamps)
    
    # 1. Resample audio/vision to word boundaries
    audio_aligned, audio_lens = resample_to_word_boundaries(
        audio_features, audio_fps, word_timestamps, aggregation='mean'
    )
    
    vision_aligned, vision_lens = resample_to_word_boundaries(
        vision_features, vision_fps, word_timestamps, aggregation='mean'
    )
    
    # 2. Align text features to words
    # Simple approach: if N_tokens != N_words, interpolate
    N_tokens = text_features.shape[0]
    
    if N_tokens == N_words:
        # Perfect match: one-to-one mapping
        text_aligned = text_features
        text_lens = np.ones(N_words, dtype=int)
    elif N_tokens < N_words:
        # Fewer tokens than words: interpolate
        text_aligned = interpolate_features(text_features, N_words)
        text_lens = np.ones(N_words, dtype=int)
    else:
        # More tokens than words: segment and aggregate
        text_aligned = segment_and_aggregate(text_features, N_words)
        text_lens = np.full(N_words, N_tokens // N_words, dtype=int)
    
    return {
        'text': text_aligned,
        'audio': audio_aligned,
        'vision': vision_aligned,
        'text_lengths': text_lens,
        'audio_lengths': audio_lens,
        'vision_lengths': vision_lens,
        'words': [w['word'] for w in word_timestamps]
    }


def interpolate_features(features: np.ndarray, target_length: int) -> np.ndarray:
    """Interpolate features to target length."""
    T, D = features.shape
    
    if T == target_length:
        return features
    
    # Linear interpolation along time axis
    x_old = np.linspace(0, 1, T)
    x_new = np.linspace(0, 1, target_length)
    
    interpolated = np.zeros((target_length, D), dtype=features.dtype)
    for d in range(D):
        f = interpolate.interp1d(x_old, features[:, d], kind='linear')
        interpolated[:, d] = f(x_new)
    
    return interpolated


def segment_and_aggregate(features: np.ndarray, n_segments: int) -> np.ndarray:
    """Segment features into n_segments and aggregate each segment."""
    T, D = features.shape
    segment_size = T / n_segments
    
    aggregated = np.zeros((n_segments, D), dtype=features.dtype)
    for i in range(n_segments):
        start = int(i * segment_size)
        end = int((i + 1) * segment_size)
        aggregated[i] = features[start:end].mean(axis=0)
    
    return aggregated


def pad_or_truncate_to_fixed_length(
    aligned_dict: Dict[str, np.ndarray],
    target_length: int = 50
) -> Dict[str, np.ndarray]:
    """
    After word-level alignment, still pad/truncate to fixed length for modeling.
    
    This allows handling variable-length sequences while maintaining 
    word-level temporal correspondence.
    """
    result = {}
    
    for key in ['text', 'audio', 'vision']:
        features = aligned_dict[key]
        N, D = features.shape
        
        if N >= target_length:
            # Truncate
            result[key] = features[:target_length]
            result[f'{key}_lengths'] = np.minimum(
                aligned_dict[f'{key}_lengths'][:target_length],
                target_length
            )
        else:
            # Pad with zeros
            padded = np.zeros((target_length, D), dtype=features.dtype)
            padded[:N] = features
            result[key] = padded
            
            padded_lens = np.zeros(target_length, dtype=int)
            padded_lens[:N] = aligned_dict[f'{key}_lengths']
            result[f'{key}_lengths'] = padded_lens
    
    # Truncate or pad words list
    words = aligned_dict['words']
    if len(words) >= target_length:
        result['words'] = words[:target_length]
    else:
        result['words'] = words + ['<PAD>'] * (target_length - len(words))
    
    return result


# Example usage
if __name__ == '__main__':
    # Mock data
    text_feat = np.random.randn(20, 768)
    audio_feat = np.random.randn(500, 25)
    vision_feat = np.random.randn(300, 171)
    
    # Mock alignment (would come from word_level_aligner.py)
    mock_alignment = {
        'words': [
            {'word': 'hello', 'start': 0.0, 'end': 0.5, 'confidence': 0.95},
            {'word': 'world', 'start': 0.5, 'end': 1.0, 'confidence': 0.92},
            {'word': 'test', 'start': 1.0, 'end': 1.4, 'confidence': 0.88},
        ]
    }
    
    import tempfile
    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
        json.dump(mock_alignment, f)
        align_file = f.name
    
    # Align
    aligned = align_text_audio_vision(
        text_feat, audio_feat, vision_feat,
        align_file,
        audio_fps=50.0,
        vision_fps=30.0
    )
    
    print("Aligned shapes:")
    print(f"  Text: {aligned['text'].shape}")
    print(f"  Audio: {aligned['audio'].shape}")
    print(f"  Vision: {aligned['vision'].shape}")
    print(f"  Words: {len(aligned['words'])}")
    
    # Pad to 50
    padded = pad_or_truncate_to_fixed_length(aligned, target_length=50)
    print("\nAfter padding to 50:")
    print(f"  Text: {padded['text'].shape}")
    print(f"  Audio: {padded['audio'].shape}")
    print(f"  Vision: {padded['vision'].shape}")
    
    Path(align_file).unlink()
