# -*- coding: utf-8 -*-

import json
import argparse
from pathlib import Path
import subprocess
from typing import Any, Dict, List, Optional

from tqdm import tqdm

#用于根据时间戳裁剪视频，产出clips，用于SAT分段方法

VIDEO_EXTENSIONS = ['.mp4', '.mkv', '.mov', '.avi', '.wmv', '.flv']

def find_video_file(video_root: Path, base_name: str) -> Optional[Path]:
    """Recursively search for a video file with the given base name."""
    for ext in VIDEO_EXTENSIONS:
        # Search for files matching base_name + ext
        # This is more efficient than globbing everything
        for video_path in video_root.rglob(f"*{base_name}{ext}"):
            if video_path.stem == base_name:
                return video_path
    return None

def run_ffmpeg(input_path: Path, output_path: Path, start_time: float, end_time: float):
    """Run ffmpeg to cut a clip from the input file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    command = [
        'ffmpeg',
        '-i', str(input_path),
        '-ss', str(start_time),
        '-to', str(end_time),
        '-c', 'copy',  # Use stream copy for speed, avoids re-encoding
        '-y',          # Overwrite output file if it exists
        '-loglevel', 'error', # Only show errors
        str(output_path)
    ]

    try:
        result = subprocess.run(command, check=True, capture_output=True, text=True, encoding='utf-8')
    except FileNotFoundError:
        raise RuntimeError("ffmpeg command not found. Please ensure ffmpeg is installed and in your PATH.")
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"ffmpeg failed for {input_path} with error:\n{e.stderr}")

def main():
    parser = argparse.ArgumentParser(description="从 final_output.filtered.json 生成视频片段，并更新 JSON。")
    parser.add_argument(
        "--input-json",
        type=Path,
        default=Path("asr_out/final_output.filtered.json"),
        help="输入的 filtered JSON 文件路径"
    )
    parser.add_argument(
        "--video-root",
        type=Path,
        required=True,
        help="包含原始视频文件的根目录"
    )
    parser.add_argument(
        "--clips-dir",
        type=Path,
        default=Path("clips"),
        help="保存剪辑片段的输出目录"
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("asr_out/final_output.with_clips.json"),
        help="包含剪辑信息的新 JSON 文件路径"
    )
    args = parser.parse_args()

    if not args.input_json.exists():
        raise FileNotFoundError(f"输入文件不存在: {args.input_json}")
    if not args.video_root.exists() or not args.video_root.is_dir():
        raise FileNotFoundError(f"视频根目录不存在或不是一个目录: {args.video_root}")

    with open(args.input_json, 'r', encoding='utf-8') as f:
        data = json.load(f)

    print("开始为每个 chunk 创建视频片段...")
    for video_entry in tqdm(data, desc="处理视频"):
        audio_id = video_entry["video_id"]
        audio_base_name = Path(audio_id).stem
        
        # Find the corresponding original video file
        original_video_path = find_video_file(args.video_root, audio_base_name)

        if not original_video_path:
            print(f"\n[警告] 找不到与 '{audio_base_name}' 匹配的原始视频文件，已跳过此条目。")
            continue

        # Create a sanitized directory name from the video_id
        video_clips_dir = args.clips_dir / audio_base_name

        for chunk in tqdm(video_entry.get("chunks", []), desc=f"剪辑 {audio_base_name[:20]}...", leave=False):
            clip_start = max(0, chunk["start"] - chunk["pad_before"])
            clip_end = chunk["end"] + chunk["pad_after"]
            chunk_id = chunk["chunk_id"]

            output_clip_name = f"chunk_{chunk_id:04d}{original_video_path.suffix}"
            output_clip_path = video_clips_dir / output_clip_name

            try:
                run_ffmpeg(original_video_path, output_clip_path, clip_start, clip_end)
                
                # Add clip information to the chunk
                chunk["clip"] = {
                    "start": clip_start,
                    "end": clip_end,
                    "path": str(output_clip_path.as_posix()) # Use posix path for consistency
                }

            except RuntimeError as e:
                print(f"\n[错误] 创建 {output_clip_path} 失败: {e}")
                chunk["clip"] = None # Mark as failed

    # 写入更新后的 JSON 文件
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_json, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    print(f"\n处理完成！包含剪辑信息的新 JSON 文件已保存到: {args.output_json}")
    print(f"所有视频片段已保存到目录: {args.clips_dir}")

if __name__ == "__main__":
    main()
