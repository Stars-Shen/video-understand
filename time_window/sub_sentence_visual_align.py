import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor


def minmax_normalize(arr: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    if arr.size == 0:
        return arr
    a_min = float(np.min(arr))
    a_max = float(np.max(arr))
    if a_max - a_min < eps:
        return np.zeros_like(arr, dtype=np.float32)
    return ((arr - a_min) / (a_max - a_min + eps)).astype(np.float32)


def choose_text_score(sub: dict[str, Any]) -> float:
    for k in ["fused_score", "contribution_norm", "global_centrality", "contribution"]:
        if k in sub:
            return float(sub[k])
    return 0.0


def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def build_global_fallback_times(seg_start: float, seg_end: float, k: int) -> list[float]:
    if k <= 0 or seg_end <= seg_start:
        return []
    span = seg_end - seg_start
    return [seg_start + (i + 1) * span / (k + 1) for i in range(k)]


def build_frame_pool_times(seg: dict[str, Any], sub_ts: dict[str, Any], fallback_k: int) -> list[dict[str, Any]]:
    seg_start = float(seg.get("start", 0.0))
    seg_end = float(seg.get("end", seg_start))

    s = float(sub_ts.get("start", seg_start))
    e = float(sub_ts.get("end", s))
    mid = (s + e) / 2.0

    out: list[dict[str, Any]] = [
        {"time": s, "source": "sub_start"},
        {"time": mid, "source": "sub_mid"},
        {"time": e, "source": "sub_end"},
    ]

    out.append({"time": seg_start - 1.0, "source": "seg_left_pad"})
    out.append({"time": seg_end + 1.0, "source": "seg_right_pad"})

    for t in build_global_fallback_times(seg_start, seg_end, fallback_k):
        out.append({"time": t, "source": "seg_global"})

    return out


def resolve_clip_path(base_dir: Path, clip_rel_path: str) -> Path:
    rel = Path(clip_rel_path)
    candidates = [
        base_dir / rel,
        Path.cwd() / rel,
        Path(__file__).resolve().parents[1] / rel,
    ]
    for p in candidates:
        if p.exists():
            return p
    return candidates[0]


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
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return Image.fromarray(rgb)
    finally:
        cap.release()


def encode_text_image_similarity(model: CLIPModel, processor: CLIPProcessor, device: torch.device, text: str, images: list[Image.Image]) -> np.ndarray:
    """
    使用多模态模型（CLIP）的文本编码器和图像编码器分别提取特征，
    然后在同一向量空间中计算图文余弦相似度（这里用单位化后的点积）。
    """
    if not images:
        return np.array([], dtype=np.float32)

    # 1) 文本侧预处理：把原始文本转成 CLIP 文本编码器可用的 token 输入，即input_ids等
    text_inputs = processor(
        text=[text],
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=model.config.text_config.max_position_embeddings,
    ).to(device)
    with torch.no_grad():
        # 2) 多模态模型的“文本编码器”前向：得到 text embedding
        text_feat = model.get_text_features(**text_inputs)
        # 单位化后，点积可直接视为余弦相似度
        text_feat = text_feat / text_feat.norm(dim=-1, keepdim=True)

    # 3) 图像侧预处理：把采样帧转成 CLIP 图像编码器可用的像素张量
    img_inputs = processor(images=images, return_tensors="pt", padding=True).to(device)
    with torch.no_grad():
        # 4) 多模态模型的“图像编码器”前向：得到 image embeddings
        img_feat = model.get_image_features(**img_inputs)
        img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)

    # 5) 图文相似度：image embeddings 与 text embedding 做点积（等价余弦）
    sims = (img_feat @ text_feat.T).squeeze(-1).detach().cpu().numpy().astype(np.float32)
    return sims


def sentence_mid(start: float, end: float) -> float:
    return (start + end) / 2.0


def build_key_sentence_bundle(seg: dict[str, Any], sub_idx: int, rank: int, clip_pad_sec: float) -> dict[str, Any]:
    subs = seg.get("sub_sentences_with_ts", []) or []
    sub = subs[sub_idx]

    s = float(sub.get("start", seg.get("start", 0.0)))
    e = float(sub.get("end", s))
    key_frames = [
        {"time": round(s, 3), "source": "key_start"},
        {"time": round(sentence_mid(s, e), 3), "source": "key_mid"},
        {"time": round(e, 3), "source": "key_end"},
    ]

    context_sentences: list[dict[str, Any]] = []
    context_frames: list[dict[str, Any]] = []

    if sub_idx - 1 >= 0:
        left = subs[sub_idx - 1]
        ls = float(left.get("start", seg.get("start", 0.0)))
        le = float(left.get("end", ls))
        context_sentences.append(
            {
                "role": "left_pad",
                "sub_idx": sub_idx - 1,
                "text": left.get("text", ""),
                "start": round(ls, 3),
                "end": round(le, 3),
                "final_score": float(left.get("final_score", 0.0)),
            }
        )
        context_frames.append({"time": round(sentence_mid(ls, le), 3), "source": "left_pad_mid"})

    if sub_idx + 1 < len(subs):
        right = subs[sub_idx + 1]
        rs = float(right.get("start", seg.get("start", 0.0)))
        re = float(right.get("end", rs))
        context_sentences.append(
            {
                "role": "right_pad",
                "sub_idx": sub_idx + 1,
                "text": right.get("text", ""),
                "start": round(rs, 3),
                "end": round(re, 3),
                "final_score": float(right.get("final_score", 0.0)),
            }
        )
        context_frames.append({"time": round(sentence_mid(rs, re), 3), "source": "right_pad_mid"})

    seg_start = float(seg.get("start", 0.0))
    seg_end = float(seg.get("end", seg_start))

    clip = seg.get("clip", {}) or {}
    clip_abs_start = float(clip.get("start", seg_start))
    clip_abs_end = float(clip.get("end", seg_end))

    left_pad_t = clamp(seg_start - clip_pad_sec, clip_abs_start, clip_abs_end)
    right_pad_t = clamp(seg_end + clip_pad_sec, clip_abs_start, clip_abs_end)

    continuity_frames = [
        {"time": round(left_pad_t, 3), "source": "clip_left_pad_3s"},
        {"time": round(right_pad_t, 3), "source": "clip_right_pad_3s"},
    ]

    frame_plan = key_frames + context_frames + continuity_frames

    return {
        "rank": rank,
        "sub_idx": sub_idx,
        "text": sub.get("text", ""),
        "start": round(s, 3),
        "end": round(e, 3),
        "final_score": float(sub.get("final_score", 0.0)),
        "context_sentences": context_sentences,
        "frame_plan": frame_plan,
    }


def select_topk_key_sentences_for_segments(video_item: dict[str, Any], topk: int = 2, clip_pad_sec: float = 3.0):
    for seg in video_item.get("segments", []):
        subs = seg.get("sub_sentences_with_ts", []) or []
        if not subs:
            seg["topk_key_sub_sentences"] = []
            continue

        ranking = sorted(
            [
                (idx, float(sub.get("final_score", 0.0)))
                for idx, sub in enumerate(subs)
                if (sub.get("text") or "").strip()
            ],
            key=lambda x: (-x[1], x[0]),
        )
        chosen = ranking[: max(0, topk)]

        seg["topk_key_sub_sentences"] = [
            build_key_sentence_bundle(seg=seg, sub_idx=sub_idx, rank=rank + 1, clip_pad_sec=clip_pad_sec)
            for rank, (sub_idx, _) in enumerate(chosen)
        ]


def process_video_item(video_item: dict[str, Any], base_dir: Path, model: CLIPModel, processor: CLIPProcessor, device: torch.device, fallback_k: int, beta: float, topk: int, clip_pad_sec: float):
    # 收集每个子句的视觉分数 / 文本分数，以及它在原始结构中的位置
    # 后续会做全局归一化与融合，因此先用平铺数组暂存
    all_visual_scores: list[float] = []
    all_text_scores: list[float] = []
    positions: list[tuple[int, int]] = []

    # 遍历视频中的每个 segment（通常对应一段连续时间片）
    for seg_idx, seg in enumerate(video_item.get("segments", [])):
        # 读取该 segment 对应 clip 的路径与绝对起止时间
        clip = seg.get("clip", {})
        clip_rel_path = str(clip.get("path", ""))
        clip_path = resolve_clip_path(base_dir, clip_rel_path)
        clip_abs_start = float(clip.get("start", seg.get("start", 0.0)))
        clip_abs_end = float(clip.get("end", seg.get("end", clip_abs_start)))

        # 该 segment 下的子句列表（每个子句有文本及时间戳）
        subs = seg.get("sub_sentences_with_ts", []) or []
        for sub_idx, sub in enumerate(subs):
            text = (sub.get("text") or "").strip()
            # 空文本直接跳过，避免无意义的图文相似度计算
            if not text:
                continue

            # 为当前子句构建候选帧时间池（优先使用子句自身时间，必要时 fallback）
            pool = build_frame_pool_times(seg, sub, fallback_k=fallback_k)
            pool_times = [p["time"] for p in pool]
            pool_sources = [p["source"] for p in pool]

            # 仅保留真正读帧成功的样本，避免坏帧/越界时间影响结果
            images: list[Image.Image] = []
            valid_times: list[float] = []
            valid_sources: list[str] = []

            # 从候选时间点取帧，并记录有效帧的时间与来源
            for t, src in zip(pool_times, pool_sources):
                img = read_frame_at_abs_time(clip_path, t, clip_abs_start, clip_abs_end)
                if img is not None:
                    images.append(img)
                    valid_times.append(float(t))
                    valid_sources.append(src)

            # 计算“文本 vs 多张候选帧”的相似度，取最大值作为该子句视觉对齐分
            # 语义：只要有一帧与文本强匹配，就认为该子句有较强视觉支撑
            sims = encode_text_image_similarity(model, processor, device, text, images)
            visual_score = float(np.max(sims)) if sims.size > 0 else 0.0

            # 回写中间结果，方便后续排查与可解释性分析
            sub["frame_pool_times"] = [round(x, 3) for x in valid_times]
            sub["frame_pool_sources"] = valid_sources
            sub["visual_sim_max"] = round(visual_score, 6)

            # 同步收集融合所需数据：视觉分、文本分、位置索引
            all_visual_scores.append(visual_score)
            all_text_scores.append(choose_text_score(sub))
            positions.append((seg_idx, sub_idx))

    if not positions:
        return

    visual_arr = np.array(all_visual_scores, dtype=np.float32)
    text_arr = np.array(all_text_scores, dtype=np.float32)

    visual_norm = minmax_normalize(visual_arr)
    text_norm = minmax_normalize(text_arr)
    fused = beta * text_norm + (1.0 - beta) * visual_norm

    print(f"\n[VisualAlign] video={video_item.get('video_id', '<unknown>')} count={len(positions)} beta={beta:.2f}")

    for (seg_idx, sub_idx), v_raw, v_n, t_n, f in zip(positions, visual_arr, visual_norm, text_norm, fused):
        sub = video_item["segments"][seg_idx]["sub_sentences_with_ts"][sub_idx]
        sub["visual_sim_norm"] = round(float(v_n), 6)
        sub["text_score_norm_for_fusion"] = round(float(t_n), 6)
        sub["final_score"] = round(float(f), 6)

        preview = sub.get("text", "")
        preview = preview if len(preview) <= 45 else preview[:45] + "..."
        print(
            f"[VisualAlign] seg={seg_idx:02d} sub={sub_idx:02d} "
            f"v_raw={float(v_raw):.4f} v_norm={float(v_n):.4f} t_norm={float(t_n):.4f} final={float(f):.4f} | {preview}"
        )

    select_topk_key_sentences_for_segments(video_item=video_item, topk=topk, clip_pad_sec=clip_pad_sec)


def main():
    parser = argparse.ArgumentParser(description="Sub-sentence 视觉对齐并与文本重要性分融合")
    parser.add_argument("--input", type=Path, default=Path("../asr_out/time_window_segmented.sub_ts.centrality.json"))
    parser.add_argument("--output", type=Path, default=Path("../asr_out/time_window_segmented.sub_ts.visual_fused.json"))
    parser.add_argument("--base-dir", type=Path, default=Path("."))
    parser.add_argument("--clip-model", type=str, default="openai/clip-vit-base-patch32")
    parser.add_argument("--fallback-k", type=int, default=5)
    parser.add_argument("--beta", type=float, default=0.7)
    parser.add_argument("--topk", type=int, default=2, help="每个 clip 选择的关键句数量")
    parser.add_argument("--clip-pad-sec", type=float, default=3.0, help="clip 前后连贯帧的 padding 秒数")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    if not args.input.exists():
        raise SystemExit(f"Input not found: {args.input}")

    model = CLIPModel.from_pretrained(args.clip_model).to(args.device)
    processor = CLIPProcessor.from_pretrained(args.clip_model)
    model.eval()

    data = json.loads(args.input.read_text(encoding="utf-8"))

    for video_item in data:
        process_video_item(
            video_item=video_item,
            base_dir=args.base_dir,
            model=model,
            processor=processor,
            device=torch.device(args.device),
            fallback_k=args.fallback_k,
            beta=args.beta,
            topk=args.topk,
            clip_pad_sec=args.clip_pad_sec,
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nWrote: {args.output}")


if __name__ == "__main__":
    main()
