#!/usr/bin/env python3
from __future__ import annotations

import io
import json
import math
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image


@dataclass
class VideoTimeline:
    frame_pts_sec: np.ndarray
    duration_sec: float
    source: str


def _run(cmd: Sequence[str], check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(list(cmd), stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=check)


def _float_or_none(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except Exception:
        return None


def probe_video_timeline(video_path: str | Path) -> VideoTimeline:
    """Return decoded-frame presentation timestamps on a clip-local timeline.

    We prefer ffprobe best_effort_timestamp_time. If timestamps start before zero
    because of edit lists / negative PTS, non-negative decoded frames are preferred.
    The returned timeline is always shifted so the first retained decoded frame is 0.
    """
    video_path = str(video_path)
    fmt = _run([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "json", video_path,
    ])
    fmt_json = json.loads(fmt.stdout.decode("utf-8", errors="replace") or "{}")
    format_duration = _float_or_none((fmt_json.get("format") or {}).get("duration")) or 0.0

    fr = _run([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_frames",
        "-show_entries", "frame=best_effort_timestamp_time,pkt_pts_time,pkt_dts_time",
        "-of", "json", video_path,
    ])
    data = json.loads(fr.stdout.decode("utf-8", errors="replace") or "{}")
    pts = []
    for frame in data.get("frames", []):
        val = None
        for key in ("best_effort_timestamp_time", "pkt_pts_time", "pkt_dts_time"):
            val = _float_or_none(frame.get(key))
            if val is not None:
                break
        if val is not None:
            pts.append(val)

    if not pts:
        raise RuntimeError(f"ffprobe did not return decoded-frame timestamps: {video_path}")

    pts = np.asarray(pts, dtype=float)
    pts = pts[np.isfinite(pts)]
    if pts.size == 0:
        raise RuntimeError(f"No finite decoded-frame timestamps: {video_path}")

    # Prefer the playable non-negative portion when edit lists leave negative PTS.
    nonneg = pts[pts >= -1e-6]
    if nonneg.size >= max(2, int(0.25 * pts.size)):
        pts = nonneg

    pts = np.sort(pts)
    pts = pts - pts[0]

    # Remove obviously stale tail timestamps when format duration is much shorter.
    if format_duration > 0 and pts[-1] > format_duration * 1.25:
        keep = pts <= format_duration + 0.1
        if keep.sum() >= 2:
            pts = pts[keep]

    if pts.size > 1:
        d = np.diff(pts)
        d = d[d > 1e-6]
        frame_step = float(np.median(d)) if d.size else 0.0
    else:
        frame_step = 0.0
    decoded_duration = float(pts[-1] + frame_step)
    duration = decoded_duration if decoded_duration > 0 else format_duration
    if format_duration > 0 and 0.5 * format_duration <= decoded_duration <= 1.5 * format_duration:
        duration = min(decoded_duration, format_duration + max(frame_step, 0.0))

    return VideoTimeline(pts.astype(np.float64), float(duration), "ffprobe decoded-frame PTS")


def nearest_frame_indices(frame_pts_sec: np.ndarray, target_times: Sequence[float]) -> List[int]:
    frame_pts_sec = np.asarray(frame_pts_sec, dtype=float)
    out = []
    for t in target_times:
        j = int(np.searchsorted(frame_pts_sec, float(t), side="left"))
        if j <= 0:
            out.append(0)
        elif j >= len(frame_pts_sec):
            out.append(len(frame_pts_sec) - 1)
        else:
            a, b = frame_pts_sec[j - 1], frame_pts_sec[j]
            out.append(j - 1 if abs(t - a) <= abs(b - t) else j)
    return out


def extract_video_frame(video_path: str | Path, frame_index: int) -> Image.Image:
    """Decode one real frame by decoded-frame index using ffmpeg."""
    vf = f"select=eq(n\\,{int(frame_index)})"
    cp = _run([
        "ffmpeg", "-v", "error", "-i", str(video_path),
        "-vf", vf, "-vsync", "0", "-frames:v", "1",
        "-f", "image2pipe", "-vcodec", "png", "pipe:1",
    ])
    if not cp.stdout:
        raise RuntimeError(f"Failed to decode frame {frame_index} from {video_path}")
    return Image.open(io.BytesIO(cp.stdout)).convert("RGB")


def decode_audio_mono(video_path: str | Path, sample_rate: int = 16000) -> Tuple[np.ndarray, int]:
    cp = _run([
        "ffmpeg", "-v", "error", "-i", str(video_path), "-vn",
        "-ac", "1", "-ar", str(sample_rate), "-f", "f32le", "pipe:1",
    ])
    x = np.frombuffer(cp.stdout, dtype=np.float32).astype(np.float64)
    if x.size == 0:
        raise RuntimeError(f"No decodable audio in {video_path}")
    m = float(np.max(np.abs(x)))
    if m > 0:
        x = x / m
    return x, sample_rate


def robust_minmax(x: np.ndarray, lo: float = 2.0, hi: float = 98.0) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    good = np.isfinite(x)
    if not good.any():
        return np.zeros_like(x, dtype=float)
    a, b = np.nanpercentile(x[good], [lo, hi])
    if not np.isfinite(a) or not np.isfinite(b) or b <= a:
        return np.zeros_like(x, dtype=float)
    y = (x - a) / (b - a)
    return np.clip(y, 0.0, 1.0)


def compute_audio_descriptors(
    audio: np.ndarray,
    sr: int,
    frame_ms: float = 40.0,
    hop_ms: float = 10.0,
    fmin: float = 70.0,
    fmax: float = 400.0,
):
    """Compute real waveform-derived loudness proxy and F0 estimate.

    This deliberately avoids claiming openSMILE field identity. Loudness is based on
    frame RMS in dB; F0 is autocorrelation-based and only reported on voiced frames.
    """
    audio = np.asarray(audio, dtype=float)
    frame = max(32, int(round(sr * frame_ms / 1000.0)))
    hop = max(1, int(round(sr * hop_ms / 1000.0)))
    if audio.size < frame:
        pad = np.zeros(frame, dtype=float)
        pad[:audio.size] = audio
        audio = pad
    starts = np.arange(0, audio.size - frame + 1, hop, dtype=int)
    n = len(starts)
    times = (starts + frame / 2.0) / sr
    rms_db = np.empty(n, dtype=float)
    f0 = np.full(n, np.nan, dtype=float)
    win = np.hanning(frame)
    nfft = 1 << int(np.ceil(np.log2(2 * frame - 1)))
    lag_min = max(1, int(sr / fmax))
    lag_max = min(frame - 2, int(sr / fmin))

    for ii, s in enumerate(starts):
        seg = audio[s:s + frame]
        rms = float(np.sqrt(np.mean(seg * seg) + 1e-12))
        rms_db[ii] = 20.0 * np.log10(rms + 1e-12)
        if rms < 0.015:
            continue
        z = (seg - seg.mean()) * win
        spec = np.fft.rfft(z, n=nfft)
        ac = np.fft.irfft(spec * np.conj(spec), n=nfft)[:frame]
        if ac[0] <= 1e-12:
            continue
        ac = ac / ac[0]
        region = ac[lag_min:lag_max + 1]
        if region.size == 0:
            continue
        k = int(np.argmax(region)) + lag_min
        if ac[k] >= 0.30:
            f0[ii] = sr / float(k)

    return {
        "time_sec": times,
        "loudness_db": rms_db,
        "loudness_norm": robust_minmax(rms_db),
        "f0_hz": f0,
        "f0_norm": robust_minmax(f0),
    }


def map_ordered_feature_rows_to_pts(n_rows: int, frame_pts_sec: np.ndarray) -> Tuple[np.ndarray, str]:
    """Map an ordered per-frame feature sequence onto real decoded frame PTS.

    Exact when row count equals decoded-frame count; otherwise preserves order and
    maps rows to nearest evenly distributed decoded-frame indices. The mode string
    must be surfaced in figure notes so the approximation is explicit.
    """
    frame_pts_sec = np.asarray(frame_pts_sec, dtype=float)
    if n_rows <= 0:
        return np.array([], dtype=float), "no rows"
    if len(frame_pts_sec) == n_rows:
        return frame_pts_sec.copy(), "exact row↔decoded-frame index"
    idx = np.rint(np.linspace(0, len(frame_pts_sec) - 1, n_rows)).astype(int)
    idx = np.clip(idx, 0, len(frame_pts_sec) - 1)
    return frame_pts_sec[idx], "ordered rows mapped to decoded-frame PTS grid"


def pca_visual_signals(vision: np.ndarray):
    v = np.asarray(vision, dtype=float)
    if v.ndim != 2 or v.shape[0] < 2:
        return {"PC1": np.zeros(v.shape[0]), "PC2": np.zeros(v.shape[0]), "frame_change": np.zeros(v.shape[0])}
    x = v.copy()
    col_mean = np.nanmean(x, axis=0)
    inds = np.where(~np.isfinite(x))
    if inds[0].size:
        x[inds] = np.take(col_mean, inds[1])
    x = x - x.mean(axis=0, keepdims=True)
    scale = x.std(axis=0, keepdims=True)
    scale[scale < 1e-8] = 1.0
    x = x / scale
    try:
        u, s, _ = np.linalg.svd(x, full_matrices=False)
        pc1 = u[:, 0] * s[0]
        pc2 = u[:, 1] * s[1] if min(u.shape[1], len(s)) > 1 else np.zeros(len(v))
    except Exception:
        pc1 = x[:, 0]
        pc2 = x[:, 1] if x.shape[1] > 1 else np.zeros(len(v))
    diff = np.zeros(len(v), dtype=float)
    if len(v) > 1:
        diff[1:] = np.linalg.norm(np.diff(x, axis=0), axis=1)
    return {
        "OpenFace嵌入PC1": robust_minmax(pc1),
        "OpenFace嵌入PC2": robust_minmax(pc2),
        "帧间视觉变化": robust_minmax(diff),
    }
