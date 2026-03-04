import json
import subprocess
import argparse
from pathlib import Path
from tqdm import tqdm

# 3
#用于实际执行时间窗分块的视频切片操作


def cut_video_clips(input_json, video_dir, output_root, dry_run=False):
    if not input_json.exists():
        print(f"错误: 找不到输入文件 {input_json}")
        return

    with open(input_json, "r", encoding="utf-8") as f:
        data = json.load(f)

    video_dir = Path(video_dir)
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    for video_item in data:
        video_id = video_item.get("video_id", "")
        # 将 .mp3 替换为 .mp4 寻找原始视频
        video_stem = Path(video_id).stem
        original_video = video_dir / f"{video_stem}.mp4"
        
        if not original_video.exists():
            # 尝试递归搜索（以防格式不同或路径不直接对齐）
            found = list(video_dir.rglob(f"{video_stem}.*"))
            # 过滤掉 mp3 这种音频文件，优先找视频格式
            video_files = [f for f in found if f.suffix.lower() in [".mp4", ".mov", ".mkv", ".avi"]]
            if video_files:
                original_video = video_files[0]
            else:
                print(f"警告: 找不到原始视频 {video_stem}, 跳过该视频的所有片段。")
                continue

        print(f"正在处理视频: {original_video.name}")
        
        # 为该视频创建独立的切片子目录
        video_clip_dir = output_root / video_stem
        video_clip_dir.mkdir(parents=True, exist_ok=True)

        segments = video_item.get("segments", [])
        for idx, seg in enumerate(tqdm(segments, desc="切片进度"), 1):
            clip_info = seg.get("clip", {})
            start = clip_info.get("start", 0)
            end = clip_info.get("end", 0)
            duration = max(0, end - start)

            # 生成新的文件名和路径：
            # - 若上游已有 clip.path，则沿用其文件名
            # - 若上游 path 缺失/为空，则按序号自动生成
            existing_path = clip_info.get("path", "")
            output_filename = Path(existing_path).name if existing_path else f"segment_{idx:04d}.mp4"

            output_path = video_clip_dir / output_filename
            
            # FFmpeg 切片命令
            # -ss 在 -i 之前表示快速定位，但可能不够精确；
            # 这里采用先 -i 再 -ss 的方式保证精确度，或者组合使用
            cmd = [
                "ffmpeg",
                "-y",
                "-ss", str(start),
                "-t", str(duration),
                "-i", str(original_video),
                "-c", "copy",  # 使用流拷贝，速度极快且无损
                "-avoid_negative_ts", "make_zero",
                str(output_path)
            ]

            if dry_run:
                # 仅更新路径，不实际运行
                pass
            else:
                try:
                    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                except subprocess.CalledProcessError as e:
                    print(f"\n切片失败: {output_filename}, 错误: {e}")

            # 更新 JSON 中的路径为相对于工作目录的路径
            # 统一使用 time_clip 作为根
            rel_path = output_path.relative_to(output_root.parent)
            seg["clip"]["path"] = str(rel_path).replace("\\", "/")

    # 写回更新后的 JSON
    updated_json_path = input_json.with_name("time_window_segmented.final.json")
    with open(updated_json_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    print(f"\n处理完成！切片保存在: {output_root}")
    print(f"更新后的 JSON 已保存至: {updated_json_path}")

def main():
    parser = argparse.ArgumentParser(description="根据 JSON 时间戳物理切割视频片段。")
    parser.add_argument("--input", default="asr_out/time_window_segmented.with_clips.json", type=Path)
    parser.add_argument("--video-dir", default="video_data", type=Path)
    parser.add_argument("--output-dir", default="time_clip", type=Path)
    parser.add_argument("--dry-run", action="store_true", help="只更新 JSON 路径，不执行物理切片")
    
    args = parser.parse_args()

    # 处理相对路径
    base_dir = Path("video_understand")
    input_path = args.input if not args.input.is_absolute() else args.input
    video_dir = args.video_dir if not args.video_dir.is_absolute() else args.video_dir
    output_dir = args.output_dir if not args.output_dir.is_absolute() else args.output_dir

    cut_video_clips(input_path, video_dir, output_dir, args.dry_run)

if __name__ == "__main__":
    main()

