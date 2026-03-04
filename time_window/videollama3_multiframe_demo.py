import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForCausalLM, AutoProcessor


def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def sample_frames_uniform(video_path: Path, num_frames: int = 8) -> list[Image.Image]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频: {video_path}")

    try:
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if frame_count <= 0:
            raise RuntimeError(f"视频帧数异常: {video_path}")

        indices = np.linspace(0, frame_count - 1, num=num_frames, dtype=int)
        frames: list[Image.Image] = []
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame = cap.read()
            if ok and frame is not None:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(Image.fromarray(frame))

        if not frames:
            raise RuntimeError("均匀采样未得到可用帧")
        return frames
    finally:
        cap.release()


def read_frame_at_abs_time(clip_path: Path, abs_time: float, clip_abs_start: float, clip_abs_end: float) -> Image.Image | None:
    if not clip_path.exists():
        return None

    cap = cv2.VideoCapture(str(clip_path))
    if not cap.isOpened():
        return None

    try:
        local_t = clamp(abs_time - clip_abs_start, 0.0, max(0.0, clip_abs_end - clip_abs_start))
        cap.set(cv2.CAP_PROP_POS_MSEC, local_t * 1000.0)
        ok, frame = cap.read()
        if not ok or frame is None:
            return None
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return Image.fromarray(frame)
    finally:
        cap.release()


def _find_video_and_segment(data: list, video_id: str, seg_idx: int) -> dict:
    target_video = None
    for item in data:
        if item.get("video_id") == video_id:
            target_video = item
            break
    if target_video is None:
        raise ValueError(f"未找到 video_id: {video_id}")

    segments = target_video.get("segments", [])
    if seg_idx < 0 or seg_idx >= len(segments):
        raise ValueError(f"seg_idx 越界: {seg_idx}")

    return segments[seg_idx]


def load_frames_from_segment_topk(
    json_path: Path,
    base_dir: Path,
    video_id: str,
    seg_idx: int,
    topk_limit: int | None = None,
) -> tuple[list[Image.Image], dict]:
    """
    直接使用 segment['topk_key_sub_sentences'] 对应的 frame_plan 取帧。
    不需要手动传 sub_idx。
    """
    data = json.loads(json_path.read_text(encoding="utf-8"))
    seg = _find_video_and_segment(data, video_id, seg_idx)

    topk_items = seg.get("topk_key_sub_sentences", [])
    if not topk_items:
        raise ValueError("该 segment 没有 topk_key_sub_sentences")

    if topk_limit is not None and topk_limit > 0:
        topk_items = topk_items[:topk_limit]

    clip = seg.get("clip", {})
    clip_path = base_dir / Path(clip.get("path", ""))
    clip_abs_start = float(clip.get("start", seg.get("start", 0.0)))
    clip_abs_end = float(clip.get("end", seg.get("end", clip_abs_start)))

    merged_plan: list[dict] = []
    key_sub_texts: list[str] = []
    contextual_sub_texts: list[str] = []
    seen_pad_keys: set[tuple[int, int, str]] = set()
    allowed_sources = {"left_pad_mid", "right_pad_mid", "key_start", "key_mid", "key_end"}

    for item in topk_items:
        key_text = str(item.get("text", "")).strip()
        key_sub_texts.append(key_text)

        left_pads: list[str] = []
        right_pads: list[str] = []

        context_sentences = item.get("context_sentences", [])
        if context_sentences:
            for ctx in context_sentences:
                if not isinstance(ctx, dict):
                    continue
                role = str(ctx.get("role", ""))
                if role not in {"left_pad", "right_pad"}:
                    continue
                ctx_sub_idx = int(ctx.get("sub_idx", -1))
                key_rank = int(item.get("rank", -1))
                dedup_key = (key_rank, ctx_sub_idx, role)
                if dedup_key in seen_pad_keys:
                    continue
                seen_pad_keys.add(dedup_key)

                ctx_text = str(ctx.get("text", "")).strip()
                if not ctx_text:
                    continue
                if role == "left_pad":
                    left_pads.append(ctx_text)
                else:
                    right_pads.append(ctx_text)

        merged_context = [*left_pads, key_text, *right_pads]
        merged_context = [x for x in merged_context if x]
        contextual_sub_texts.append(" ".join(merged_context) if merged_context else key_text)

        frame_plan = item.get("frame_plan", [])
        if frame_plan:
            for p in frame_plan:
                if not isinstance(p, dict) or p.get("time") is None:
                    continue
                source = str(p.get("source", "unknown"))
                if source not in allowed_sources:
                    continue
                merged_plan.append({
                    "time": float(p.get("time")),
                    "source": source,
                    "rank": int(item.get("rank", -1)),
                    "sub_idx": int(item.get("sub_idx", -1)),
                })

    if not merged_plan:
        raise ValueError("topk_key_sub_sentences 中没有可用 frame_plan")

    # 先按时间排序，再按(时间, source)去重，确保最终输入帧为时间顺序。
    merged_plan = sorted(merged_plan, key=lambda x: float(x["time"]))

    dedup = []
    seen = set()
    for x in merged_plan:
        key = (round(x["time"], 3), x["source"])
        if key in seen:
            continue
        seen.add(key)
        dedup.append(x)

    frames: list[Image.Image] = []
    valid_plan: list[dict] = []
    for p in dedup:
        img = read_frame_at_abs_time(
            clip_path=clip_path,
            abs_time=float(p["time"]),
            clip_abs_start=clip_abs_start,
            clip_abs_end=clip_abs_end,
        )
        if img is not None:
            frames.append(img)
            valid_plan.append(p)

    if not frames:
        raise RuntimeError("按 topk frame_plan 取帧失败，请检查 clip.path 与时间戳")

    meta = {
        "video_id": video_id,
        "seg_idx": seg_idx,
        "clip_path": str(clip_path),
        "topk_count": len(topk_items),
        "key_sub_texts": key_sub_texts,
        "contextual_sub_texts": contextual_sub_texts,
        "frame_plan": valid_plan,
    }
    return frames, meta


def build_prompt(
    question: str,
    sub_texts: list[str] | None = None,
    key_sub_texts: list[str] | None = None,
    frame_plan: list[dict] | None = None,
) -> str:
    """在 prompt 里显式给出“句子(关键句+邻居)”，并标明其中关键句，再给出对应帧。"""
    lines = [
        "这是一组按照时间顺序排列的视频帧。",
        "下面已显式给出关键句与对应帧的映射，请基于该映射进行理解。",
    ]

    grouped: dict[tuple[int, int], list[str]] = {}
    if frame_plan:
        for p in frame_plan:
            rank = int(p.get("rank", -1))
            sub_idx = int(p.get("sub_idx", -1))
            t = float(p.get("time", 0.0))
            src = str(p.get("source", "unknown"))
            grouped.setdefault((rank, sub_idx), []).append(f"{src}@{t:.2f}s")

    if sub_texts:
        lines.append("关键句与帧映射：")
        for i, text in enumerate(sub_texts, start=1):
            hit_key = None
            for k in grouped.keys():
                if k[0] == i:
                    hit_key = k
                    break

            key_text = ""
            if key_sub_texts and i - 1 < len(key_sub_texts):
                key_text = key_sub_texts[i - 1]

            lines.append(f"- 句子{i}（关键句+邻居）：{text}")
            if key_text:
                lines.append(f"  其中关键句：{key_text}")
            if hit_key is not None:
                lines.append(f"  对应帧为【{'，'.join(grouped[hit_key])}】")
            else:
                lines.append("  对应帧为【未提供】")

    lines.append(f"问题：{question}")
    return "\n".join(lines)


def print_model_inputs(
    frames: list[Image.Image],
    prompt: str,
    question: str,
    sub_texts: list[str] | None = None,
    key_sub_texts: list[str] | None = None,
    frame_plan: list[dict] | None = None,
) -> None:
    print("\n=== 模型输入（结构化）===")
    print(f"[输入-帧] 共 {len(frames)} 帧")
    for i, _ in enumerate(frames, start=1):
        print(f"  - 帧{i}")

    print("[输入-文本字段]")
    print("  - 字段: 任务前缀")
    print("    这是一组按照时间顺序排列的视频帧。")
    print("    下面已显式给出关键句与对应帧的映射，请基于该映射进行理解。")

    if sub_texts:
        print("  - 字段: 句子（关键句+邻居）")
        for i, t in enumerate(sub_texts, start=1):
            print(f"    句子{i}: {t}")
            if key_sub_texts and i - 1 < len(key_sub_texts):
                print(f"      其中关键句: {key_sub_texts[i - 1]}")

    if frame_plan:
        print("  - 字段: 关键句->帧映射")
        grouped: dict[tuple[int, int], list[str]] = {}
        for p in frame_plan:
            rank = int(p.get("rank", -1))
            sub_idx = int(p.get("sub_idx", -1))
            t = float(p.get("time", 0.0))
            src = str(p.get("source", "unknown"))
            grouped.setdefault((rank, sub_idx), []).append(f"{src}@{t:.2f}s")
        for (rank, sub_idx), hits in sorted(grouped.items(), key=lambda x: x[0][0]):
            print(f"    关键句rank={rank}, sub_idx={sub_idx}: {'，'.join(hits)}")

    print("  - 字段: 问题")
    print(f"    {question}")

    print("\n[输入-完整Prompt]")
    print(prompt)


# def run_infer(
#     model_name_or_path: str,
#     frames: list[Image.Image],
#     prompt: str,
#     max_new_tokens: int,
#     device: str,
#     use_device_map_auto: bool = True,
# ) -> str:
#     dtype = torch.float16 if device.startswith("cuda") else torch.float32

#     processor = AutoProcessor.from_pretrained(model_name_or_path, trust_remote_code=True,local_files_only=True)

#     if use_device_map_auto and device.startswith("cuda"):
#         model = AutoModelForCausalLM.from_pretrained(
#             model_name_or_path,
#             torch_dtype=dtype,
#             trust_remote_code=True,
#             device_map="auto",
#             low_cpu_mem_usage=True,
#             local_files_only=True,  # 本地加载模型，避免远程下载
#         )
#     else:
#         model = AutoModelForCausalLM.from_pretrained(
#             model_name_or_path,
#             torch_dtype=dtype,
#             trust_remote_code=True,
#             local_files_only=True,
#         ).to(device)

#     model.eval()

#     image_token = getattr(processor, "image_token", "<image>")
#     visual_prefix = "\n".join([image_token] * len(frames))
#     mm_prompt = f"{visual_prefix}\n{prompt}" if visual_prefix else prompt

#     inputs = processor(text=mm_prompt, images=frames, return_tensors="pt")

#     model_dtype = next(model.parameters()).dtype
#     target_device = device
#     if use_device_map_auto and hasattr(model, "hf_device_map"):
#         first_cuda = None
#         for _, d in model.hf_device_map.items():
#             if isinstance(d, int):
#                 first_cuda = f"cuda:{d}"
#                 break
#             if isinstance(d, str) and d.startswith("cuda"):
#                 first_cuda = d
#                 break
#         if first_cuda is not None:
#             target_device = first_cuda

#     casted_inputs = {}
#     for k, v in inputs.items():
#         if hasattr(v, "to"):
#             if torch.is_floating_point(v):
#                 casted_inputs[k] = v.to(device=target_device, dtype=model_dtype)
#             else:
#                 casted_inputs[k] = v.to(device=target_device)
#         else:
#             casted_inputs[k] = v
#     inputs = casted_inputs

#     # with torch.no_grad():
#     #     output_ids = model.generate(
#     #         **inputs,
#     #         max_new_tokens=max_new_tokens,
#     #         # do_sample=True,
#     #         # temperature=0.7,
#     #     )

#     # return processor.batch_decode(output_ids, skip_special_tokens=True)[0]
#     with torch.no_grad():
#         output_ids = model.generate(
#         **inputs,
#         max_new_tokens=max_new_tokens,
#     )

#     raw = processor.batch_decode(output_ids, skip_special_tokens=False)[0]
#     clean = processor.batch_decode(output_ids, skip_special_tokens=True)[0]

#     in_len = int(inputs["input_ids"].shape[-1])
#     out_len = int(output_ids.shape[-1])
#     print(f"[Debug] in_len={in_len} out_len={out_len} new_tokens={out_len - in_len}")
#     print("[Debug] decoded(raw)  :", repr(raw[:500]))
#     print("[Debug] decoded(clean):", repr(clean[:500]))

#     return clean

def run_infer(
    model_name_or_path: str,
    frames: list[Image.Image],
    prompt: str,
    max_new_tokens: int,
    device: str,
    use_device_map_auto: bool = True,
) -> str:
    dtype = torch.float16 if device.startswith("cuda") else torch.float32

    processor = AutoProcessor.from_pretrained(
        model_name_or_path,
        trust_remote_code=True,
        local_files_only=True,
    )

    if use_device_map_auto and device.startswith("cuda"):
        model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            torch_dtype=dtype,
            trust_remote_code=True,
            device_map="auto",
            low_cpu_mem_usage=True,
            local_files_only=True,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            torch_dtype=dtype,
            trust_remote_code=True,
            local_files_only=True,
        ).to(device)

    model.eval()

    # 关键：VideoLLaMA3 processor 会检查 image token 数量
    image_token = getattr(processor, "image_token", "<image>")
    visual_prefix = "\n".join([image_token] * len(frames))
    user_content = f"{visual_prefix}\n{prompt}" if visual_prefix else prompt

    # 用 chat template 包一层，并明确进入 assistant 生成
    if hasattr(processor, "apply_chat_template"):
        messages = [{"role": "user", "content": user_content}]
        mm_prompt = processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    else:
        mm_prompt = f"USER: {user_content}\nASSISTANT:"

    inputs = processor(text=mm_prompt, images=frames, return_tensors="pt")

    # device 对齐
    model_dtype = next(model.parameters()).dtype
    target_device = device
    if use_device_map_auto and hasattr(model, "hf_device_map"):
        for _, d in model.hf_device_map.items():
            if isinstance(d, int):
                target_device = f"cuda:{d}"
                break
            if isinstance(d, str) and d.startswith("cuda"):
                target_device = d
                break

    casted_inputs = {}
    for k, v in inputs.items():
        if hasattr(v, "to"):
            if torch.is_floating_point(v):
                casted_inputs[k] = v.to(device=target_device, dtype=model_dtype)
            else:
                casted_inputs[k] = v.to(device=target_device)
        else:
            casted_inputs[k] = v
    inputs = casted_inputs

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            min_new_tokens=16,
            do_sample=False,
            temperature=0.7,
            # top_p=0.9,
        )

    raw_full = processor.batch_decode(output_ids, skip_special_tokens=False)[0]
    raw_clean = processor.batch_decode(output_ids, skip_special_tokens=True)[0]
    # print("[Debug] raw_full:", repr(raw_full[:200]))
    # print("[Debug] raw_clean:", repr(raw_clean[:200]))
    # print("[Debug] output_ids_len:", int(output_ids.shape[-1]))
    # print("\n[Debug] mm_prompt_tail:\n", mm_prompt[-300:])
    return raw_clean

    # 只解码新生成部分
    # input_len = int(inputs["input_ids"].shape[-1])
    # gen_ids = output_ids[0][input_len:]
    # text = processor.decode(gen_ids, skip_special_tokens=True).strip()
    # return text


def main():
    parser = argparse.ArgumentParser(description="VideoLLaMA3 多帧+文本联合理解（支持 segment topk 自动取帧）")
    parser.add_argument("--model", type=str, help="VideoLLaMA3 模型名或本地路径", default="DAMO-NLP-SG/VideoLLaMA3-7B")
    parser.add_argument("--question", type=str, default="根据帧画面和文本内容，请用你自己的话理解视频内容（2-4句），不要逐字复述关键句，不要只输出一句原文。")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--use-device-map-auto", action="store_true", help="启用 device_map=auto 多卡切分")
    parser.add_argument("--max-frames", type=int, default=20, help="推理时最多使用多少帧，减少显存占用")

    parser.add_argument("--visual-json", type=Path, default="../asr_out/time_window_segmented.sub_ts.visual_fused.json", help="time_window_segmented.sub_ts.visual_fused.json 路径")
    parser.add_argument("--base-dir", type=Path, default=Path("/home/wqshen/video_understand"), help="clip.path 的基准目录")
    parser.add_argument("--video-id", type=str, default="不懂拉丁文的清朝，是如何谈判成功的？#尼布楚条约 #清朝 #俄罗斯 #历史 #陈浩武.mp3")
    parser.add_argument("--seg-idx", type=int, default=None)
    parser.add_argument("--topk-limit", type=int, default=2, help="仅使用前k个 topk_key_sub_sentences")

    parser.add_argument("--video", type=Path, default=None, help="直接输入视频路径（均匀采样模式）")
    parser.add_argument("--num-frames", type=int, default=8)

    args = parser.parse_args()

    use_json_mode = args.visual_json is not None

    key_sub_texts: list[str] = []
    contextual_sub_texts: list[str] = []
    frame_plan: list[dict] = []

    if use_json_mode:
        if not args.visual_json.exists():
            raise SystemExit(f"JSON 不存在: {args.visual_json}")
        if args.video_id is None or args.seg_idx is None:
            raise SystemExit("使用 --visual-json 时，必须提供 --video-id 和 --seg-idx")

        frames, meta = load_frames_from_segment_topk(
            json_path=args.visual_json,
            base_dir=args.base_dir,
            video_id=args.video_id,
            seg_idx=args.seg_idx,
            topk_limit=args.topk_limit,
        )
        key_sub_texts = meta.get("key_sub_texts", [])
        contextual_sub_texts = meta.get("contextual_sub_texts", [])
        frame_plan = meta.get("frame_plan", [])

        prompt = build_prompt(
            args.question,
            sub_texts=contextual_sub_texts,
            key_sub_texts=key_sub_texts,
            frame_plan=frame_plan,
        )

        print("[Info] 使用 segment topk 自动取帧模式")
        print(f"[Info] video_id={meta['video_id']} seg={meta['seg_idx']} topk_count={meta['topk_count']}")
        print(f"[Info] clip_path={meta['clip_path']}")
        print(f"[Info] frame_count(before_clip)={len(frames)}")
    else:
        if args.video is None or not args.video.exists():
            raise SystemExit("请提供 --video，或改用 --visual-json 模式")
        frames = sample_frames_uniform(args.video, num_frames=args.num_frames)
        prompt = build_prompt(args.question)
        print(f"[Info] 使用均匀采样模式，采样帧数(before_clip)={len(frames)}")

    if args.max_frames > 0 and len(frames) > args.max_frames:
        frames = frames[:args.max_frames]
    print(f"[Info] frame_count(used_for_infer)={len(frames)}")

    print_model_inputs(
        frames=frames,
        prompt=prompt,
        question=args.question,
        sub_texts=contextual_sub_texts,
        key_sub_texts=key_sub_texts,
        frame_plan=frame_plan,
    )

    answer = run_infer(
        model_name_or_path=args.model,
        frames=frames,
        prompt=prompt,
        max_new_tokens=args.max_new_tokens,
        device=args.device,
        use_device_map_auto=args.use_device_map_auto,
    )

    print("\n=== 模型输出 ===")
    print(answer)


if __name__ == "__main__":
    main()
