import argparse
import json
from pathlib import Path

import torch

from videollama3_multiframe_demo import (
    build_prompt,
    load_frames_from_segment_topk,
    run_infer,
)


def load_video_items(visual_json: Path) -> list[dict]:
    data = json.loads(visual_json.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("visual_json 顶层必须是 list")
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description="遍历 JSON 中每个视频的每个 segment，逐段单独理解并输出")
    parser.add_argument("--model", type=str, default="DAMO-NLP-SG/VideoLLaMA3-7B", help="VideoLLaMA3 模型名或本地路径")
    parser.add_argument("--visual-json", type=Path, default="../asr_out/time_window_segmented.sub_ts.visual_fused.json", help="time_window_segmented.sub_ts.visual_fused.json 路径")
    parser.add_argument("--base-dir", type=Path, default=Path("/home/wqshen/video_understand"), help="clip.path 的基准目录")
    parser.add_argument("--question", type=str, default="根据帧画面和文本内容，请用你自己的话理解视频内容（2-4句），不要逐字复述关键句，不要只输出一句原文。")
    parser.add_argument("--topk-limit", type=int, default=2, help="每个 segment 使用前 k 个 topk_key_sub_sentences")
    parser.add_argument("--max-frames", type=int, default=20, help="每个 segment 最多送入模型多少帧")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--use-device-map-auto", action="store_true")
    parser.add_argument("--output-json", type=Path, default=Path("./videollama3_per_segment_output.json"), help="输出结果 JSON")
    parser.add_argument("--limit-videos", type=int, default=None, help="仅处理前 N 个视频，调试用")
    parser.add_argument("--limit-segments", type=int, default=None, help="每个视频仅处理前 N 个 segment，调试用")

    args = parser.parse_args()

    if not args.visual_json.exists():
        raise SystemExit(f"JSON 不存在: {args.visual_json}")

    video_items = load_video_items(args.visual_json)
    if args.limit_videos is not None and args.limit_videos > 0:
        video_items = video_items[:args.limit_videos]

    all_results: list[dict] = []

    for vid_idx, item in enumerate(video_items, start=1):
        video_id = item.get("video_id")
        segments = item.get("segments", [])

        if not isinstance(video_id, str) or not video_id.strip():
            continue
        if not isinstance(segments, list) or not segments:
            continue

        if args.limit_segments is not None and args.limit_segments > 0:
            segments = segments[:args.limit_segments]

        print(f"\n[Video] ({vid_idx}/{len(video_items)}) video_id={video_id} segment_count={len(segments)}")

        video_result = {
            "video_id": video_id,
            "ok": True,
            "segment_results": [],
        }

        for seg_idx in range(len(segments)):
            print(f"  [Segment] seg_idx={seg_idx}")
            try:
                frames, meta = load_frames_from_segment_topk(
                    json_path=args.visual_json,
                    base_dir=args.base_dir,
                    video_id=video_id,
                    seg_idx=seg_idx,
                    topk_limit=args.topk_limit,
                )

                if args.max_frames > 0 and len(frames) > args.max_frames:
                    frames = frames[:args.max_frames]

                prompt = build_prompt(
                    question=args.question,
                    sub_texts=meta.get("contextual_sub_texts", []),
                    key_sub_texts=meta.get("key_sub_texts", []),
                    frame_plan=meta.get("frame_plan", []),
                )

                answer = run_infer(
                    model_name_or_path=args.model,
                    frames=frames,
                    prompt=prompt,
                    max_new_tokens=args.max_new_tokens,
                    device=args.device,
                    use_device_map_auto=args.use_device_map_auto,
                )

                video_result["segment_results"].append(
                    {
                        "seg_idx": seg_idx,
                        "ok": True,
                        "used_frame_count": len(frames),
                        "topk_count": meta.get("topk_count", 0),
                        "answer": answer,
                    }
                )
            except Exception as e:
                video_result["ok"] = False
                video_result["segment_results"].append(
                    {
                        "seg_idx": seg_idx,
                        "ok": False,
                        "error": str(e),
                    }
                )
                print(f"  [Warn] seg_idx={seg_idx} 失败: {e}")

        all_results.append(video_result)

        args.output_json.write_text(json.dumps(all_results, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[Info] 已写入中间结果: {args.output_json}")

    print(f"\n[Done] 全部完成，结果保存在: {args.output_json}")


if __name__ == "__main__":
    main()
