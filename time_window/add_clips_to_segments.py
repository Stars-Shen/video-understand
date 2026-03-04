import json
import argparse
from pathlib import Path
# 2

#用于对时间窗json的二次处理，产出带有clips的json

def add_clips_to_segments(input_file, output_file, pad_before=1.0, pad_after=1.0):
    if not input_file.exists():
        print(f"错误: 找不到输入文件 {input_file}")
        return

    with open(input_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    for video_item in data:
        video_id = video_item.get("video_id", "")
        # 去掉扩展名作为文件夹名 (例如 .mp3 -> "")
        video_name_stem = Path(video_id).stem
        segments = video_item.get("segments", [])

        for i, seg in enumerate(segments, 1):
            start = seg["start"]
            end = seg["end"]

            # 计算带 Padding 的 clip 时间
            # 起点不小于 0
            clip_start = max(0, round(start - pad_before, 3))
            clip_end = round(end + pad_after, 3)

            # 生成路径格式: clips/视频名/segment_0001.mp4
            # clip_path = f"clips/{video_name_stem}/segment_{i:04d}.mp4"

            seg["clip"] = {
                "start": clip_start,
                "end": clip_end,
                # "path": clip_path
            }

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    print(f"处理完成！结果已保存至: {output_file}")

def main():
    parser = argparse.ArgumentParser(description="为时间窗分块后的 JSON 添加视频片段 (clip) 记录。")
    parser.add_argument("--input", default="asr_out/time_window_segmented.json", type=Path, help="输入的分块 JSON 文件")
    parser.add_argument("--output", default="asr_out/time_window_segmented.with_clips.json", type=Path, help="输出带 clip 的 JSON 文件")
    parser.add_argument("--pad-before", type=float, default=3.0, help="片段前留白秒数")
    parser.add_argument("--pad-after", type=float, default=3.0, help="片段后留白秒数")
    
    args = parser.parse_args()

    # 处理路径
    base_dir = Path("video_understand")
    input_path = args.input if not args.input.is_absolute() else args.input
    output_path = args.output if not args.output.is_absolute() else args.output

    add_clips_to_segments(input_path, output_path, args.pad_before, args.pad_after)

if __name__ == "__main__":
    main()

