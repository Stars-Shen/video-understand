import argparse
import json
import re
from pathlib import Path
from difflib import SequenceMatcher

# 6

PUNCT_RE = re.compile(r"[\s\u3000\.,!?;:，。！？；：、‘’“”\-—…（）()\[\]{}《》<>\"']+")


def normalize_text(s: str) -> str:
    if not s:
        return ""
    return PUNCT_RE.sub("", s)


def to_seconds(ms: float) -> float:
    return round(float(ms) / 1000.0, 3)


def collect_words_for_segment(asr_items: list[dict], seg_start_s: float, seg_end_s: float) -> list[dict]:
    """收集与 segment 时间重叠的词，并裁剪到 segment 边界内。"""
    seg_start_ms = int(seg_start_s * 1000)
    seg_end_ms = int(seg_end_s * 1000)

    words = []
    for item in asr_items:
        for w in item.get("words", []):
            token = (w.get("onebest") or "").strip()
            bg = int(w.get("bg", 0))
            ed = int(w.get("ed", bg))

            # 跳过空词
            if not token:
                continue
            # 跳过纯标点
            if not normalize_text(token):
                continue
            # 时间无重叠则跳过
            if ed < seg_start_ms or bg > seg_end_ms:
                continue

            words.append({
                "token": token,
                "norm": normalize_text(token),
                "bg": max(bg, seg_start_ms),
                "ed": min(ed, seg_end_ms),
            })

    words.sort(key=lambda x: (x["bg"], x["ed"]))
    return words


def find_best_span(words: list[dict], target_text: str, start_idx: int = 0) -> tuple[int, int, float]:
    """
    在 words 中查找最匹配 target_text 的连续片段。
    返回 (best_i, best_j, score)，其中 j 为包含端。
    """
    target_norm = normalize_text(target_text)
    if not target_norm or not words or start_idx >= len(words):
        return -1, -1, 0.0

    best = (-1, -1, 0.0)

    # 估计窗口大小，减少搜索复杂度
    est_len = max(1, len(target_norm))
    min_w = max(1, est_len // 3)
    max_w = min(len(words), max(min_w + 1, est_len * 2))

    for i in range(start_idx, len(words)):
        buf = ""
        for j in range(i, min(len(words), i + max_w)):
            buf += words[j]["norm"]
            if len(buf) < min_w:
                continue

            score = SequenceMatcher(None, target_norm, buf).ratio()
            # 偏好高相似度，次要偏好长度接近
            if score > best[2]:
                best = (i, j, score)

            # 如果已经非常高，且长度达到目标，提前收敛
            if score > 0.95 and len(buf) >= est_len:
                return i, j, score

            # 超长很多后继续扩展意义不大
            if len(buf) > est_len * 2:
                break

    return best


def alloc_by_char_ratio(sub_sentences: list[str], seg_start: float, seg_end: float) -> list[dict]:
    """兜底方案：按字符占比分配时间。"""
    duration = max(0.0, seg_end - seg_start)
    if not sub_sentences:
        return []
    if duration <= 0:
        return [{"text": s, "start": round(seg_start, 3), "end": round(seg_start, 3)} for s in sub_sentences]

    lens = [max(1, len(normalize_text(s))) for s in sub_sentences]
    total = sum(lens)
    out = []
    cur = seg_start
    for i, (s, l) in enumerate(zip(sub_sentences, lens)):
        nxt = seg_end if i == len(sub_sentences) - 1 else cur + duration * (l / total)
        out.append({"text": s, "start": round(cur, 3), "end": round(nxt, 3)})
        cur = nxt
    out[-1]["end"] = round(seg_end, 3)
    return out


def generate_sub_ts_for_segment(seg: dict, asr_items: list[dict], min_score: float = 0.60) -> list[dict]:
    sub_sentences = seg.get("sub_sentences", []) or []
    seg_start = float(seg.get("start", 0.0))
    seg_end = float(seg.get("end", seg_start))

    if not sub_sentences:
        return []

    words = collect_words_for_segment(asr_items, seg_start, seg_end)
    if not words:
        return alloc_by_char_ratio(sub_sentences, seg_start, seg_end)

    out = []
    cursor = 0
    for ss in sub_sentences:
        i, j, score = find_best_span(words, ss, start_idx=cursor)
        if i >= 0 and j >= i and score >= min_score:
            st = to_seconds(words[i]["bg"])
            ed = to_seconds(words[j]["ed"])
            # 保证单调与边界
            if out and st < out[-1]["end"]:
                st = out[-1]["end"]
            st = max(st, round(seg_start, 3))
            ed = max(ed, st)
            ed = min(ed, round(seg_end, 3))

            out.append({
                "text": ss,
                "start": round(st, 3),
                "end": round(ed, 3),
                "align_score": round(score, 4),
                "method": "asr_words",
            })
            cursor = j + 1
        else:
            # 先占位，稍后统一兜底填充
            out.append({
                "text": ss,
                "start": None,
                "end": None,
                "align_score": round(score, 4),
                "method": "fallback_pending",
            })

    # 对失败项做区间兜底：优先利用相邻成功项分配，否则整段字符占比
    if any(x["start"] is None for x in out):
        fallback = alloc_by_char_ratio(sub_sentences, seg_start, seg_end)
        for idx, item in enumerate(out):
            if item["start"] is None:
                item["start"] = fallback[idx]["start"]
                item["end"] = fallback[idx]["end"]
                item["method"] = "char_ratio_fallback"

    # 最后约束：严格单调、最后贴齐 segment end
    for i in range(1, len(out)):
        if out[i]["start"] < out[i - 1]["end"]:
            out[i]["start"] = out[i - 1]["end"]
        if out[i]["end"] < out[i]["start"]:
            out[i]["end"] = out[i]["start"]

    out[0]["start"] = max(out[0]["start"], round(seg_start, 3))
    out[-1]["end"] = round(seg_end, 3)

    return out


def process(input_json: Path, asr_json: Path, output_json: Path, min_score: float):
    data = json.loads(input_json.read_text(encoding="utf-8"))
    asr_data = json.loads(asr_json.read_text(encoding="utf-8"))

    for video_item in data:
        video_id = video_item.get("video_id")
        asr_items = asr_data.get(video_id, [])

        for seg in video_item.get("segments", []):
            seg["sub_sentences_with_ts"] = generate_sub_ts_for_segment(
                seg=seg,
                asr_items=asr_items,
                min_score=min_score,
            )

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="使用 all_results.json 词级时间戳生成 sub-sentence 时间戳")
    parser.add_argument("--input", type=Path, default=Path("asr_out/time_window_segmented.split_strong.json"))
    parser.add_argument("--asr", type=Path, default=Path("asr_out/all_results.json"))
    parser.add_argument("--output", type=Path, default=Path("asr_out/time_window_segmented.sub_ts.json"))
    parser.add_argument("--min-score", type=float, default=0.60, help="词序列匹配最低相似度阈值")
    args = parser.parse_args()

    if not args.input.exists():
        raise SystemExit(f"Input not found: {args.input}")
    if not args.asr.exists():
        raise SystemExit(f"ASR file not found: {args.asr}")

    process(args.input, args.asr, args.output, args.min_score)
    print(f"Wrote: {args.output}")


if __name__ == "__main__":
    main()

