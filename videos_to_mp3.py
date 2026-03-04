#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import subprocess
import time
from pathlib import Path

from tqdm import tqdm

#用于将视频转成语音

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".flv", ".wmv", ".m4v"}


def iter_videos(root: Path):
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in VIDEO_EXTS:
            yield p


def run_ffmpeg(in_path: Path, out_path: Path, sample_rate: int, channels: int, bitrate: str, verbose: bool = False):
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        "ffmpeg",
        "-y",  # 覆盖由上层控制；如果不想覆盖，上层会提前跳过
        "-i",
        str(in_path),
        "-vn",
        "-acodec",
        "libmp3lame",
        "-ar",
        str(sample_rate),
        "-ac",
        str(channels),
        "-b:a",
        bitrate,
        str(out_path),
    ]

    # 关闭交互输入，避免 ffmpeg 等待 stdin
    # 失败时需要拿到 stderr 才知道原因
    stdout = None if verbose else subprocess.DEVNULL
    stderr = None if verbose else subprocess.PIPE
    try:
        subprocess.run(cmd, check=True, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr, text=True)
    except subprocess.CalledProcessError as e:
        msg = e.stderr if hasattr(e, "stderr") and e.stderr else ""
        raise RuntimeError(f"ffmpeg 转码失败: {in_path} -> {out_path}\n{msg}") from e


def main():
    parser = argparse.ArgumentParser(description="递归将 video-dataset 下的视频转为 mp3，并输出到 audio-dataset（保持目录结构）")
    parser.add_argument("--video_dir", type=str, default="../video_understand/video_data", help="输入视频目录（递归扫描），默认 video-dataset")
    parser.add_argument("--audio_dir", type=str, default="../video_understand/audio_data", help="输出音频目录（保持结构），默认 audio-dataset")
    parser.add_argument("--sample_rate", type=int, default=16000, help="输出采样率，默认 16000")
    parser.add_argument("--channels", type=int, default=1, help="输出声道数，默认 1（单声道，适合 ASR）")
    parser.add_argument("--bitrate", type=str, default="64k", help="输出码率，默认 64k")
    parser.add_argument("--overwrite", action="store_true", help="若输出 mp3 已存在，是否覆盖（默认跳过）")
    parser.add_argument("--verbose", action="store_true", help="显示 ffmpeg 输出（用于排错）")

    args = parser.parse_args()

    video_root = Path(args.video_dir)
    audio_root = Path(args.audio_dir)

    if not video_root.exists():
        raise SystemExit(f"输入目录不存在: {video_root.resolve()}")

    videos = sorted(list(iter_videos(video_root)))
    if not videos:
        print(f"未找到视频文件：{video_root.resolve()}")
        return

    print(f"找到 {len(videos)} 个视频，开始转码 -> {audio_root.resolve()}")

    converted = 0
    skipped = 0
    failed = 0

    for v in tqdm(videos, desc="转码进度", unit="video"):
        rel = v.relative_to(video_root)
        out_path = (audio_root / rel).with_suffix(".mp3")

        if out_path.exists() and not args.overwrite:
            skipped += 1
            continue

        start = time.time()
        try:
            run_ffmpeg(v, out_path, sample_rate=args.sample_rate, channels=args.channels, bitrate=args.bitrate, verbose=args.verbose)
            converted += 1
            _ = time.time() - start
        except Exception as e:
            failed += 1
            print(f"[ERROR] {e}")

    print("\n完成")
    print(f"converted: {converted}")
    print(f"skipped:   {skipped}")
    print(f"failed:    {failed}")


if __name__ == "__main__":
    main()
