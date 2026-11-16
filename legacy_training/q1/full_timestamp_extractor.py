#!/usr/bin/env python3
"""
完整的时间戳提取系统：保存所有原始帧级别的时间戳和特征名。
满足所有审计要求：词时间戳、Audio帧时间戳、Vision帧时间戳、统一时间轴。
"""
from __future__ import annotations
import json
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List
from dataclasses import dataclass, asdict


@dataclass
class WordTimestamp:
    """单词级时间戳"""
    word: str
    start_sec: float
    end_sec: float
    confidence: float
    word_index: int


@dataclass  
class AudioFrameTimestamp:
    """Audio帧级时间戳"""
    frame_index: int
    start_sec: float
    end_sec: float
    window_size_sec: float
    hop_size_sec: float
    features: Dict[str, float]


@dataclass
class VisionFrameTimestamp:
    """Vision帧级时间戳"""
    frame_index: int
    timestamp_sec: float
    fps: float
    features: Dict[str, float]


class FullTimestampExtractor:
    """
    完整时间戳提取器。
    
    输出包含4个层级：
    1. 单词级时间戳（forced alignment）
    2. Audio原始帧级时间戳（openSMILE）
    3. Vision原始帧级时间戳（OpenFace）
    4. 统一50窗口映射（Q1最终输出）
    """
    
    # openSMILE eGeMAPS 25维特征名
    AUDIO_FEATURE_NAMES = [
        "Loudness_sma3", "F0semitoneFrom27.5Hz_sma3nz",
        "jitterLocal_sma3nz", "shimmerLocaldB_sma3nz",
        "HNRdBACF_sma3nz", "alphaRatioV_sma3nz",
        "hammarbergIndexV_sma3nz", "spectralFlux_sma3",
        "slope0-500_sma3", "slope500-1500_sma3",
        "F1frequency_sma3nz", "F1bandwidth_sma3nz",
        "F2frequency_sma3nz", "F3frequency_sma3nz",
        "mfcc1_sma3", "mfcc2_sma3", "mfcc3_sma3", "mfcc4_sma3",
        "mfcc5_sma3", "mfcc6_sma3", "mfcc7_sma3", "mfcc8_sma3",
        "mfcc9_sma3", "mfcc10_sma3", "mfcc11_sma3", "mfcc12_sma3",
    ]
    
    # Smile coefficient定义
    SMILE_COEFFICIENT_DEFINITION = "AU12_r"  # Lip corner puller
    
    def extract_full_timestamps(
        self,
        sample_id: str,
        video_duration_sec: float,
        words: List[WordTimestamp],
        audio_features: np.ndarray,
        vision_features: np.ndarray,
        audio_fps: float = 50.0,
        vision_fps: float = 30.0,
        n_unified_windows: int = 50
    ) -> Dict:
        """提取完整时间戳信息"""
        
        T_audio, D_audio = audio_features.shape
        T_vision, D_vision = vision_features.shape
        
        # 1. 单词级
        words_data = [asdict(w) for w in words]
        
        # 2. Audio帧级
        audio_frames_data = self._extract_audio_timestamps(
            audio_features, audio_fps
        )
        
        # 3. Vision帧级
        vision_frames_data = self._extract_vision_timestamps(
            vision_features, vision_fps
        )
        
        # 4. 统一窗口
        unified_windows = self._build_unified_windows(
            n_unified_windows, video_duration_sec, words,
            T_audio, T_vision, audio_fps, vision_fps
        )
        
        return {
            "sample_id": sample_id,
            "total_duration_sec": video_duration_sec,
            "n_words": len(words),
            "n_audio_frames": T_audio,
            "n_vision_frames": T_vision,
            "words": words_data,
            "audio_frames": audio_frames_data,
            "vision_frames": vision_frames_data,
            "unified_windows": unified_windows,
            "feature_names": {
                "audio": self.AUDIO_FEATURE_NAMES[:D_audio],
                "vision": self._get_vision_names(D_vision),
                "text": ["bert_768d"]
            },
            "definitions": {
                "smile_coefficient": self.SMILE_COEFFICIENT_DEFINITION,
                "audio_fps": audio_fps,
                "vision_fps": vision_fps
            }
        }
    
    def _extract_audio_timestamps(
        self, features: np.ndarray, fps: float
    ) -> List[Dict]:
        """提取Audio帧级时间戳"""
        T, D = features.shape
        hop_sec = 1.0 / fps
        window_sec = 0.025  # 25ms
        
        result = []
        for i in range(T):
            feat_dict = {
                self.AUDIO_FEATURE_NAMES[j]: float(features[i, j])
                for j in range(min(D, len(self.AUDIO_FEATURE_NAMES)))
            }
            result.append({
                "frame_index": i,
                "start_sec": i * hop_sec,
                "end_sec": i * hop_sec + window_sec,
                "features": feat_dict
            })
        return result
    
    def _extract_vision_timestamps(
        self, features: np.ndarray, fps: float
    ) -> List[Dict]:
        """提取Vision帧级时间戳"""
        T, D = features.shape
        hop_sec = 1.0 / fps
        
        result = []
        for i in range(T):
            feat_dict = {}
            # AU特征
            for j in range(min(17, D)):
                feat_dict[f"AU{j+1:02d}_r"] = float(features[i, j])
            # Smile
            if D >= 12:
                feat_dict["smile_coefficient"] = float(features[i, 11])
            # Gaze
            if D >= 23:
                for j, name in enumerate(["gaze_0_x", "gaze_0_y", "gaze_0_z"]):
                    feat_dict[name] = float(features[i, 17 + j])
            # 其他
            for j in range(23, D):
                feat_dict[f"feat_{j}"] = float(features[i, j])
            
            result.append({
                "frame_index": i,
                "timestamp_sec": i * hop_sec,
                "features": feat_dict
            })
        return result
    
    def _build_unified_windows(
        self, n_windows: int, duration: float, words: List[WordTimestamp],
        T_audio: int, T_vision: int, audio_fps: float, vision_fps: float
    ) -> List[Dict]:
        """构建统一50窗口"""
        window_dur = duration / n_windows
        windows = []
        
        for i in range(n_windows):
            win_start = i * window_dur
            win_end = (i + 1) * window_dur
            
            # 对应的单词
            aligned_words = [
                w.word for w in words
                if w.start_sec < win_end and w.end_sec > win_start
            ]
            
            # 对应的audio帧
            audio_frames = list(range(
                max(0, int(win_start * audio_fps)),
                min(T_audio, int(win_end * audio_fps))
            ))
            
            # 对应的vision帧
            vision_frames = list(range(
                max(0, int(win_start * vision_fps)),
                min(T_vision, int(win_end * vision_fps))
            ))
            
            windows.append({
                "window_index": i,
                "start_sec": win_start,
                "end_sec": win_end,
                "aligned_words": aligned_words,
                "audio_frames": audio_frames,
                "vision_frames": vision_frames
            })
        
        return windows
    
    def _get_vision_names(self, D: int) -> List[str]:
        """获取Vision特征名"""
        names = [f"AU{i+1:02d}_r" for i in range(min(17, D))]
        if D >= 23:
            names.extend(["gaze_0_x", "gaze_0_y", "gaze_0_z"])
        for i in range(23, D):
            names.append(f"feat_{i}")
        return names[:D]


def save_timestamp_audit(data: Dict, output_json: str):
    """保存时间戳审计文件"""
    Path(output_json).parent.mkdir(parents=True, exist_ok=True)
    with open(output_json, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"✓ Saved: {output_json}")
