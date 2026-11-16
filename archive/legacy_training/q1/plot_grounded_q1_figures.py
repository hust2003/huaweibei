#!/usr/bin/env python3
"""
Generate evidence-grounded Q1 figures from ONE real Attachment-1 sample.

Nothing in this script invents a person, transcript, timestamp, waveform or feature.
- Video frames are decoded from the exact MP4 and labelled with decoded-frame PTS.
- Audio waveform and acoustic curves are computed from that MP4's decoded audio.
- Transcript comes from label-100.xlsx when supplied; otherwise from features_raw.pkl.
- Word boundaries come from the repository alignment JSON and are explicitly labelled
  as the CURRENT Wav2Vec2 acoustic-boundary estimate, not ground-truth timing.
- Heatmaps come from the actual aligned feature pickle.

The result is intended for paper figures and audit, not for changing Q2/Q3.
"""
from __future__ import annotations

import argparse
import json
import pickle
import re
import tarfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

from true_timeline_utils import (
    compute_audio_descriptors,
    decode_audio_mono,
    extract_video_frame,
    map_ordered_feature_rows_to_pts,
    nearest_frame_indices,
    pca_visual_signals,
    probe_video_timeline,
    robust_minmax,
)


def setup_fonts():
    candidates = [
        "Noto Sans CJK SC", "Noto Sans CJK JP", "Source Han Sans SC",
        "Microsoft YaHei", "SimHei", "WenQuanYi Zen Hei", "Arial Unicode MS",
    ]
    installed = {f.name for f in font_manager.fontManager.ttflist}
    chosen = next((x for x in candidates if x in installed), None)
    if chosen:
        matplotlib.rcParams["font.sans-serif"] = [chosen]
    matplotlib.rcParams["axes.unicode_minus"] = False
    matplotlib.rcParams["font.size"] = 10
    matplotlib.rcParams["axes.titlesize"] = 12
    matplotlib.rcParams["axes.labelsize"] = 10
    matplotlib.rcParams["legend.fontsize"] = 9


def normalize_clip_id(x) -> str:
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    if isinstance(x, (float, np.floating)) and float(x).is_integer():
        return str(int(x))
    s = str(x).strip()
    if re.fullmatch(r"[-+]?\d+\.0+", s):
        return str(int(float(s)))
    return s


def split_sample_id(sample_id: str) -> Tuple[str, str]:
    if "$_$" not in sample_id:
        raise ValueError("sample-id must look like VIDEO_ID$_$CLIP_ID; quote it in the shell")
    a, b = sample_id.split("$_$", 1)
    return a, b


def locate_video(video_root: Path, sample_id: str) -> Path:
    video_id, clip_id = split_sample_id(sample_id)
    direct = video_root / video_id / f"{clip_id}.mp4"
    if direct.exists():
        return direct
    candidates = list(video_root.rglob(f"{clip_id}.mp4"))
    for p in candidates:
        if video_id in str(p.parent) or video_id in str(p):
            return p
    # Sometimes file names themselves contain composite IDs.
    candidates = list(video_root.rglob("*.mp4"))
    for p in candidates:
        stem = p.stem
        if video_id in stem and clip_id in stem:
            return p
    raise FileNotFoundError(f"Cannot locate MP4 for {sample_id} below {video_root}")


def read_label_row(label_xlsx: Optional[Path], sample_id: str) -> Dict:
    if label_xlsx is None or not label_xlsx.exists():
        return {}
    df = pd.read_excel(label_xlsx)
    cols = {str(c).strip().lower(): c for c in df.columns}
    vid_col = next((cols[k] for k in cols if k in {"video_id", "videoid", "video"}), None)
    clip_col = next((cols[k] for k in cols if k in {"clip_id", "clipid", "clip"}), None)
    if vid_col is None or clip_col is None:
        return {}
    sid = df[vid_col].astype(str).str.strip() + "$_$" + df[clip_col].map(normalize_clip_id)
    rows = df.loc[sid == sample_id]
    if rows.empty:
        return {}
    row = rows.iloc[0]
    out = {str(c): row[c] for c in df.columns}
    text_col = next((cols[k] for k in cols if k in {"text", "transcript", "raw_text"}), None)
    label_col = next((cols[k] for k in cols if k in {"label", "regression_label", "sentiment"}), None)
    anno_col = next((cols[k] for k in cols if k in {"annotation", "class", "polarity"}), None)
    if text_col is not None:
        out["_text"] = str(row[text_col])
    if label_col is not None:
        try:
            out["_label"] = float(row[label_col])
        except Exception:
            pass
    if anno_col is not None:
        out["_annotation"] = str(row[anno_col])
    return out


def _sample_index(ids, sample_id: str) -> int:
    vals = [str(x) for x in ids]
    if sample_id not in vals:
        raise KeyError(f"{sample_id} not found in feature IDs")
    return vals.index(sample_id)


def load_sample_from_pickle(path: Path, sample_id: str) -> Dict:
    with path.open("rb") as f:
        d = pickle.load(f)
    # final word-aligned format
    if isinstance(d, dict) and "sample_ids" in d:
        i = _sample_index(d["sample_ids"], sample_id)
        out = {"source": str(path)}
        for key in ("text", "audio", "vision", "word_mask", "audio_mask", "vision_mask"):
            if key in d:
                out[key] = np.asarray(d[key][i])
        return out
    # legacy MMSA-style format
    if isinstance(d, dict):
        for split in ("test", "valid", "train"):
            s = d.get(split)
            if isinstance(s, dict) and "id" in s:
                vals = [str(x) for x in s["id"]]
                if sample_id in vals:
                    i = vals.index(sample_id)
                    out = {"source": str(path), "split": split}
                    for key in ("text", "audio", "vision"):
                        if key in s:
                            out[key] = np.asarray(s[key][i])
                    for key in ("text_lengths", "audio_lengths", "vision_lengths"):
                        if key in s:
                            out[key] = int(np.asarray(s[key])[i])
                    if "raw_text" in s:
                        out["raw_text"] = str(np.asarray(s["raw_text"], dtype=object)[i])
                    return out
    raise KeyError(f"{sample_id} not found in {path}")


def load_alignment(result_final: Path, sample_id: str) -> Optional[Dict]:
    direct = result_final / "alignments" / f"{sample_id}.json"
    if direct.exists():
        return json.loads(direct.read_text(encoding="utf-8"))
    tar_path = result_final / "alignments.tar.gz"
    if tar_path.exists():
        with tarfile.open(tar_path, "r:gz") as tf:
            members = [m for m in tf.getmembers() if m.isfile() and Path(m.name).name == f"{sample_id}.json"]
            if members:
                fh = tf.extractfile(members[0])
                if fh:
                    return json.loads(fh.read().decode("utf-8"))
    # older directory
    old = result_final.parent / "result1_forced_alignment" / "alignments" / f"{sample_id}.json"
    if old.exists():
        return json.loads(old.read_text(encoding="utf-8"))
    return None


def normalize_words(alignment: Optional[Dict], media_duration: float) -> List[Dict]:
    if not alignment:
        return []
    out = []
    for idx, w in enumerate(alignment.get("words", [])):
        s = w.get("start", w.get("start_sec"))
        e = w.get("end", w.get("end_sec"))
        try:
            s, e = float(s), float(e)
        except Exception:
            continue
        if not np.isfinite(s) or not np.isfinite(e) or e <= s:
            continue
        # Do not rescale: only clip for plotting on the real media timeline.
        s2 = max(0.0, min(s, media_duration))
        e2 = max(s2, min(e, media_duration))
        if e2 <= s2:
            continue
        out.append({
            "index": idx,
            "word": str(w.get("word", f"w{idx+1}")),
            "start": s2,
            "end": e2,
            "confidence": w.get("confidence"),
        })
    return out


def zscore_heatmap(x: np.ndarray) -> np.ndarray:
    a = np.asarray(x, dtype=float)
    if a.ndim != 2:
        raise ValueError(f"heatmap feature must be 2D, got {a.shape}")
    # Expected T x D. Standardise each feature across temporal positions.
    mu = np.nanmean(a, axis=0, keepdims=True)
    sd = np.nanstd(a, axis=0, keepdims=True)
    sd[sd < 1e-8] = 1.0
    z = (a - mu) / sd
    z[~np.isfinite(z)] = 0
    return np.clip(z, -2.5, 2.5)


def draw_frame_strip(fig, gs_cell, video_path: Path, pts: np.ndarray, duration: float, n_frames: int, title: str):
    sub = gs_cell.subgridspec(1, n_frames, wspace=0.04)
    targets = np.linspace(max(0.02, 0.04 * duration), max(0.03, 0.96 * duration), n_frames)
    indices = nearest_frame_indices(pts, targets)
    actual_times = [float(pts[i]) for i in indices]
    for j, (idx, t) in enumerate(zip(indices, actual_times)):
        ax = fig.add_subplot(sub[0, j])
        img = extract_video_frame(video_path, idx)
        ax.imshow(img)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(f"{t:.2f} s", fontsize=8, pad=2)
        if j == 0:
            ax.text(-0.02, 1.16, title, transform=ax.transAxes, ha="left", va="bottom", fontsize=12, fontweight="bold")


def draw_waveform_with_words(ax, audio, sr, duration, words, show_words=True):
    t = np.arange(len(audio), dtype=float) / sr
    ax.plot(t, audio, linewidth=0.65)
    ax.set_xlim(0, duration)
    ax.set_ylabel("幅度")
    ax.set_xlabel("时间 / s")
    ax.grid(alpha=0.18)
    if words:
        for j, w in enumerate(words):
            ax.axvline(w["start"], linewidth=0.65, linestyle="--", alpha=0.55)
            if show_words:
                x = (w["start"] + w["end"]) / 2
                ax.text(x, 1.02, w["word"], transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                        fontsize=max(5.2, 8.5 - 0.10 * len(words)), clip_on=False)
        ax.axvline(words[-1]["end"], linewidth=0.65, linestyle="--", alpha=0.55)


def draw_word_timeline(ax, words, duration):
    ax.set_xlim(0, duration)
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    ax.set_xlabel("时间 / s")
    if not words:
        ax.text(0.5, 0.5, "无可用词边界", transform=ax.transAxes, ha="center", va="center")
        return
    cmap = plt.get_cmap("Pastel1")
    for i, w in enumerate(words):
        width = w["end"] - w["start"]
        ax.add_patch(Rectangle((w["start"], 0.12), width, 0.76,
                               facecolor=cmap(i % cmap.N), edgecolor="white", linewidth=0.8))
        ax.text(w["start"] + width/2, 0.50, w["word"], ha="center", va="center",
                fontsize=max(5.0, 8.0 - 0.08 * len(words)))
    ax.set_title("词时间窗（来自当前 Wav2Vec2 声学边界估计）", loc="left", fontsize=11, fontweight="bold")


def load_openface_curves(openface_csv: Optional[Path], frame_pts: np.ndarray):
    if openface_csv is None or not openface_csv.exists():
        return None
    df = pd.read_csv(openface_csv)
    df.columns = [str(c).strip() for c in df.columns]
    if "timestamp" in df.columns:
        time = pd.to_numeric(df["timestamp"], errors="coerce").to_numpy(float)
        good = np.isfinite(time)
        if good.any():
            time = time - np.nanmin(time[good])
        else:
            time, _ = map_ordered_feature_rows_to_pts(len(df), frame_pts)
    else:
        time, _ = map_ordered_feature_rows_to_pts(len(df), frame_pts)
    preferred = ["AU12_r", "AU25_r", "AU45_r", "pose_Ry", "gaze_angle_x", "confidence", "success"]
    cols = [c for c in preferred if c in df.columns][:4]
    if not cols:
        return None
    curves = {c: robust_minmax(pd.to_numeric(df[c], errors="coerce").to_numpy(float)) for c in cols}
    return time, curves, "OpenFace CSV真实字段"


def draw_visual_curves(ax, raw_sample: Dict, frame_pts: np.ndarray, openface_csv: Optional[Path]):
    direct = load_openface_curves(openface_csv, frame_pts)
    if direct is not None:
        t, curves, note = direct
    else:
        if "vision" not in raw_sample:
            ax.text(0.5, 0.5, "无可用视觉特征", transform=ax.transAxes, ha="center", va="center")
            return "no vision"
        v = np.asarray(raw_sample["vision"], dtype=float)
        n = int(raw_sample.get("vision_lengths", len(v)))
        v = v[:max(0, min(n, len(v)))]
        t, mapping_mode = map_ordered_feature_rows_to_pts(len(v), frame_pts)
        curves = pca_visual_signals(v)
        note = mapping_mode
    for name, y in curves.items():
        ax.plot(t[:len(y)], y, linewidth=1.3, label=name)
    ax.set_ylabel("归一化值")
    ax.set_xlabel("时间 / s")
    ax.set_ylim(-0.05, 1.05)
    ax.grid(alpha=0.18)
    ax.legend(ncol=min(4, len(curves)), loc="upper center", frameon=False)
    return note


def draw_position_bar(ax, words, max_words=50):
    ax.set_xlim(0, max_words)
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    ax.set_xlabel(f"词位置（最多{max_words}）")
    n = min(len(words), max_words)
    cmap = plt.get_cmap("Pastel1")
    for i in range(max_words):
        if i < n:
            fc = cmap(i % cmap.N)
        else:
            fc = (0.88, 0.88, 0.88, 1.0)
        ax.add_patch(Rectangle((i, 0.18), 1, 0.64, facecolor=fc, edgecolor="white", linewidth=0.5))
        if i < n and (n <= 22 or i % 2 == 0):
            ax.text(i + 0.5, 0.92, words[i]["word"], ha="center", va="bottom",
                    fontsize=max(4.8, 7.5 - 0.08*n), rotation=0, clip_on=False)
    ax.set_title("词级50位组织：前 n 位为真实词，右侧为 padding", loc="left", fontsize=11, fontweight="bold")


def fig_source_data(outdir: Path, sample_id: str, video_path: Path, frame_pts, duration, audio, sr, words, transcript):
    fig = plt.figure(figsize=(14, 8.5), constrained_layout=False)
    gs = fig.add_gridspec(4, 1, height_ratios=[1.65, 2.0, 1.1, 0.30], hspace=0.62)
    draw_frame_strip(fig, gs[0], video_path, frame_pts, duration, 6,
                     "(a) 原始视频画面（同一真实样本、按真实媒体时间轴抽取）")
    axw = fig.add_subplot(gs[1])
    axw.set_title("(b) 原始音频波形与词边界", loc="left", fontweight="bold")
    draw_waveform_with_words(axw, audio, sr, min(duration, len(audio)/sr), words, True)
    axt = fig.add_subplot(gs[2])
    draw_word_timeline(axt, words, min(duration, len(audio)/sr))
    axnote = fig.add_subplot(gs[3]); axnote.axis("off")
    axnote.text(0, 0.60,
                f"样本：{sample_id}    原始转写：{transcript}", fontsize=9.5, va="center")
    axnote.text(0, 0.05,
                "注：视频帧时间来自 ffprobe 解码帧 PTS，音频时间来自真实采样点；词边界使用当前仓库 Wav2Vec2 声学边界估计，不标称人工真值。",
                fontsize=8.5, va="bottom")
    fig.suptitle(f"附件1真实样本 {sample_id} 的三模态原始时序证据", y=0.99, fontsize=14, fontweight="bold")
    outdir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(outdir / f"Q1_图1_真实原始三模态_{sanitize(sample_id)}.{ext}", dpi=300 if ext=="png" else None,
                    bbox_inches="tight")
    plt.close(fig)


def sanitize(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", s)


def fig_full_alignment(outdir: Path, sample_id: str, video_path: Path, frame_pts, duration, audio, sr,
                       words, aligned_sample: Dict, raw_sample: Dict, openface_csv: Optional[Path], heatmap_positions: int):
    fig = plt.figure(figsize=(15.5, 12.0), constrained_layout=False)
    gs = fig.add_gridspec(6, 1, height_ratios=[1.25, 1.55, 1.15, 1.15, 0.95, 2.0], hspace=0.65)
    draw_frame_strip(fig, gs[0], video_path, frame_pts, duration, 9,
                     "视频画面（同一样本；标签为实际解码帧时间）")

    ax1 = fig.add_subplot(gs[1])
    ax1.set_title("(a) 音频波形与词边界", loc="left", fontweight="bold")
    draw_waveform_with_words(ax1, audio, sr, min(duration, len(audio)/sr), words, True)

    desc = compute_audio_descriptors(audio, sr)
    ax2 = fig.add_subplot(gs[2])
    ax2.set_title("(b) 由原始音频直接计算的声学曲线", loc="left", fontweight="bold")
    ax2.plot(desc["time_sec"], desc["loudness_norm"], label="响度代理（RMS dB）", linewidth=1.3)
    ax2.plot(desc["time_sec"], desc["f0_norm"], label="F0（自相关估计）", linewidth=1.3)
    ax2.set_xlim(0, min(duration, len(audio)/sr)); ax2.set_ylim(-0.05, 1.05)
    ax2.set_ylabel("归一化值"); ax2.set_xlabel("时间 / s"); ax2.grid(alpha=0.18); ax2.legend(frameon=False, ncol=2)

    ax3 = fig.add_subplot(gs[3])
    ax3.set_title("(c) 视觉特征随真实视频时间轴的变化", loc="left", fontweight="bold")
    visual_note = draw_visual_curves(ax3, raw_sample, frame_pts, openface_csv)
    ax3.set_xlim(0, duration)

    ax4 = fig.add_subplot(gs[4])
    draw_position_bar(ax4, words, 50)

    sub = gs[5].subgridspec(1, 3, wspace=0.22)
    mods = [("text", "aligned BERT / 768维"), ("audio", "aligned audio / 25维"), ("vision", "aligned vision / 171维")]
    for j, (key, title) in enumerate(mods):
        ax = fig.add_subplot(sub[0, j])
        if key not in aligned_sample:
            ax.text(0.5, 0.5, f"缺少 {key}", transform=ax.transAxes, ha="center")
            ax.axis("off")
            continue
        x = np.asarray(aligned_sample[key], dtype=float)
        if x.ndim != 2:
            ax.text(0.5, 0.5, f"{key} shape={x.shape}", transform=ax.transAxes, ha="center")
            ax.axis("off"); continue
        k = min(heatmap_positions, x.shape[0])
        z = zscore_heatmap(x[:k]).T
        ax.imshow(z, aspect="auto", cmap="RdBu_r", vmin=-2.5, vmax=2.5, interpolation="nearest", origin="upper")
        ax.set_title(f"{title}\n前{k}/50位")
        ax.set_xlabel("词/存储位置")
        ax.set_ylabel("特征维度")

    source_kind = Path(aligned_sample.get("source", "")).name
    if "word_aligned" in source_kind:
        align_note = "热图来自 features_word_aligned_50.pkl；其词边界为当前 Wav2Vec2 声学边界估计。"
    else:
        align_note = "热图来自旧版 features_aligned_50.pkl；其50位为统一存储位置，不应解释为精确词级同步。"
    fig.text(0.012, 0.012,
             "注：所有视频帧、波形、声学曲线和特征矩阵均来自同一 sample。"
             + align_note + f" 视觉时间映射：{visual_note}。",
             fontsize=8.6)
    fig.suptitle(f"典型样本 {sample_id}：真实媒体时间轴与三模态特征回查", y=0.995, fontsize=14, fontweight="bold")
    outdir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(outdir / f"Q1_图2_真实时序组织与特征回查_{sanitize(sample_id)}.{ext}",
                    dpi=300 if ext=="png" else None, bbox_inches="tight")
    plt.close(fig)


def write_audit(outdir: Path, sample_id: str, video_path: Path, frame_pts, duration, audio, sr, words,
                raw_sample: Dict, aligned_sample: Dict, label_row: Dict):
    audit = {
        "sample_id": sample_id,
        "video_path": str(video_path),
        "decoded_video_frames": int(len(frame_pts)),
        "decoded_video_duration_sec": float(duration),
        "decoded_audio_samples": int(len(audio)),
        "audio_sample_rate": int(sr),
        "decoded_audio_duration_sec": float(len(audio)/sr),
        "word_boundary_source": "repository alignment JSON (current Wav2Vec2 acoustic-boundary estimate)",
        "n_plot_words": int(len(words)),
        "transcript": label_row.get("_text", raw_sample.get("raw_text", "")),
        "raw_feature_source": raw_sample.get("source"),
        "aligned_feature_source": aligned_sample.get("source"),
        "raw_shapes": {k: list(np.asarray(raw_sample[k]).shape) for k in ("text", "audio", "vision") if k in raw_sample},
        "aligned_shapes": {k: list(np.asarray(aligned_sample[k]).shape) for k in ("text", "audio", "vision") if k in aligned_sample},
        "words": words,
    }
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / f"audit_{sanitize(sample_id)}.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    setup_fonts()
    ap = argparse.ArgumentParser()
    ap.add_argument("--video-root", required=True, type=Path)
    ap.add_argument("--label-xlsx", type=Path, default=None)
    ap.add_argument("--features-raw", type=Path, default=Path("result/result1/features_raw.pkl"))
    ap.add_argument("--features-aligned", type=Path, default=Path("result/result1_final/features_word_aligned_50.pkl"))
    ap.add_argument("--result-final", type=Path, default=Path("result/result1_final"))
    ap.add_argument("--sample-id", required=True)
    ap.add_argument("--openface-csv", type=Path, default=None,
                    help="Optional raw OpenFace CSV for this exact sample. If supplied, real named AU fields are plotted.")
    ap.add_argument("--output-dir", type=Path, default=Path("result/result1_final/grounded_figures"))
    ap.add_argument("--heatmap-positions", type=int, default=20)
    args = ap.parse_args()

    sample_id = args.sample_id
    video_path = locate_video(args.video_root, sample_id)
    label_row = read_label_row(args.label_xlsx, sample_id)
    raw_sample = load_sample_from_pickle(args.features_raw, sample_id)

    aligned_path = args.features_aligned
    if not aligned_path.exists():
        legacy = Path("result/result1/features_aligned_50.pkl")
        if legacy.exists():
            aligned_path = legacy
        else:
            raise FileNotFoundError(f"Neither {args.features_aligned} nor {legacy} exists")
    aligned_sample = load_sample_from_pickle(aligned_path, sample_id)

    timeline = probe_video_timeline(video_path)
    audio, sr = decode_audio_mono(video_path, 16000)
    media_duration = min(timeline.duration_sec, len(audio)/sr) if len(audio) else timeline.duration_sec
    alignment = load_alignment(args.result_final, sample_id)
    words = normalize_words(alignment, media_duration)
    transcript = label_row.get("_text", raw_sample.get("raw_text", ""))

    print(f"sample: {sample_id}")
    print(f"video: {video_path}")
    print(f"decoded video frames: {len(timeline.frame_pts_sec)}")
    print(f"video duration: {timeline.duration_sec:.3f}s")
    print(f"audio duration: {len(audio)/sr:.3f}s")
    print(f"word spans available: {len(words)}")
    print(f"aligned source: {aligned_path}")

    fig_source_data(args.output_dir, sample_id, video_path, timeline.frame_pts_sec, media_duration,
                    audio, sr, words, transcript)
    fig_full_alignment(args.output_dir, sample_id, video_path, timeline.frame_pts_sec, media_duration,
                       audio, sr, words, aligned_sample, raw_sample, args.openface_csv, args.heatmap_positions)
    write_audit(args.output_dir, sample_id, video_path, timeline.frame_pts_sec, media_duration,
                audio, sr, words, raw_sample, aligned_sample, label_row)
    print(f"Saved grounded figures to: {args.output_dir}")


if __name__ == "__main__":
    main()
