"""
视频处理工具函数
"""
import subprocess
import json
from pathlib import Path


def video_duration(video_path):
    """
    使用ffprobe获取视频时长（秒）
    
    Args:
        video_path: 视频文件路径
        
    Returns:
        float: 视频时长（秒），如果失败返回0.0
    """
    video_path = Path(video_path)
    
    if not video_path.exists():
        return 0.0
    
    try:
        cmd = [
            'ffprobe',
            '-v', 'quiet',
            '-print_format', 'json',
            '-show_format',
            '-show_streams',
            str(video_path)
        ]
        
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        
        if result.returncode != 0:
            return 0.0
        
        info = json.loads(result.stdout)
        
        # 尝试从format获取时长
        if 'format' in info and 'duration' in info['format']:
            return float(info['format']['duration'])
        
        # 尝试从streams获取时长
        if 'streams' in info:
            for stream in info['streams']:
                if stream.get('codec_type') == 'video' and 'duration' in stream:
                    return float(stream['duration'])
        
        return 0.0
        
    except Exception as e:
        print(f"Warning: Failed to get duration for {video_path}: {e}")
        return 0.0


def position_to_approx_time(position, valid_length, video_duration_sec):
    """
    将标准化序列位置近似映射回原视频时间（秒）
    
    这是一个近似映射，假设特征序列位置与视频时间成正比。
    结果会被裁剪到 [0, video_duration_sec] 范围内。
    
    Args:
        position: 标准化序列中的位置索引 (0-based)
        valid_length: 有效序列长度
        video_duration_sec: 原视频时长（秒）
        
    Returns:
        float: 近似时间（秒），裁剪到 [0, video_duration_sec]
    """
    if video_duration_sec is None or video_duration_sec <= 0:
        return 0.0
    
    if valid_length <= 0:
        return 0.0
    
    # 计算位置比例
    ratio = position / max(valid_length - 1, 1)
    
    # 映射到视频时长
    time_sec = ratio * video_duration_sec
    
    # 裁剪到有效范围
    time_sec = max(0.0, min(time_sec, video_duration_sec))
    
    return time_sec


def find_video_for_id(video_dir, sample_id):
    """
    根据样本ID查找对应的视频文件
    
    Args:
        video_dir: 视频目录路径
        sample_id: 样本ID（如 "01", "02"等）
        
    Returns:
        Path or None: 找到的视频路径，或None
    """
    if video_dir is None:
        return None
    
    video_dir = Path(video_dir)
    if not video_dir.exists():
        return None
    
    # 常见视频扩展名
    extensions = ['.mp4', '.avi', '.mov', '.mkv', '.webm']
    
    for ext in extensions:
        video_path = video_dir / f"{sample_id}{ext}"
        if video_path.exists():
            return video_path
    
    return None


def extract_frame(video_path, time_sec, output_path):
    """
    从视频中提取指定时间的帧
    
    Args:
        video_path: 视频文件路径
        time_sec: 时间点（秒）
        output_path: 输出图片路径
        
    Returns:
        Path or None: 成功返回输出路径，失败返回None
    """
    video_path = Path(video_path)
    output_path = Path(output_path)
    
    if not video_path.exists():
        return None
    
    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        cmd = [
            'ffmpeg',
            '-y',  # 覆盖已存在文件
            '-i', str(video_path),
            '-ss', str(time_sec),
            '-vframes', '1',
            '-q:v', '2',  # 高质量
            str(output_path)
        ]
        
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=30
        )
        
        if result.returncode == 0 and output_path.exists():
            return output_path
        else:
            return None
            
    except Exception as e:
        print(f"Warning: Failed to extract frame from {video_path} at {time_sec}s: {e}")
        return None
