# -*- coding: utf-8 -*-

import json
from pathlib import Path
import argparse
from typing import Any, Dict, List

from tqdm import tqdm


def align_sentences_to_words(sentences: List[str], all_words: List[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
    """Robustly align sentences to words using a sequential matching approach."""
    word_cursor = 0
    aligned_chunks = []

    for sentence_text in sentences:
        clean_sentence = sentence_text.strip().replace(" ", "")
        if not clean_sentence:
            continue

        sentence_words = []
        temp_word_idx = word_cursor
        temp_text = ""
        found = False

        # Slide through the word river to find the start of the sentence
        while temp_word_idx < len(all_words):
            # Rebuild the text from the current position
            rebuilt_text = ""
            temp_sentence_words = []
            for i in range(temp_word_idx, len(all_words)):
                word = all_words[i]
                # Ignore punctuation-only words for matching purposes if they cause issues
                if word['wp'] == 'p' and not word['onebest'].strip():
                    rebuilt_text += word['onebest']
                    temp_sentence_words.append(word)
                    continue
                
                rebuilt_text += word['onebest']
                temp_sentence_words.append(word)
                
                # Use startswith for robust matching against normalized text
                if rebuilt_text.replace(" ", "").startswith(clean_sentence):
                    sentence_words = temp_sentence_words
                    word_cursor = i + 1
                    found = True
                    break
            if found:
                break
            temp_word_idx += 1

        if found:
            aligned_chunks.append(sentence_words)
        else:
            # If a sentence is not found, we might log it but continue
            # This prevents the entire process from stopping.
            # The cursor is not advanced, so the next sentence might re-match.
            pass

    return aligned_chunks


def main():
    parser = argparse.ArgumentParser(description="将 asr_out/all_results.json 结合 wtpsplit 分段，生成最终格式的 JSON。")
    parser.add_argument(
        "--input-json",
        type=Path,
        default=Path("asr_out/all_results.json"),
        help="输入的汇总 JSON 文件路径"
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("asr_out/final_output.json"),
        help="最终输出的 JSON 文件路径"
    )
    parser.add_argument(
        "--model",
        default="sat-3l",
        help="要使用的 wtpsplit 模型"
    )
    args = parser.parse_args()

    if not args.input_json.exists():
        raise FileNotFoundError(f"输入文件不存在: {args.input_json}")

    try:
        from wtpsplit import SaT
    except ImportError:
        print("错误: wtpsplit 未安装。请运行 'pip install wtpsplit'。")
        return

    print(f"正在加载模型: {args.model}...")
    sat = SaT(args.model, style_or_domain="ersatz", language="zh")
    try:
        sat.half().to("cuda")
        print("模型已加载到 GPU。")
    except Exception:
        print("CUDA 不可用，模型将在 CPU 上运行。")

    with open(args.input_json, 'r', encoding='utf-8') as f:
        all_results = json.load(f)

    final_output = []

    print("开始处理每个样本...")
    for video_id, records in tqdm(all_results.items(), desc="处理样本"):
        if not records:
            continue

        full_text = "".join(r["sentence"]["onebest"] for r in records)
        all_words: List[Dict[str, Any]] = []
        for r in records:
            all_words.extend(r.get("words", []))

        if not full_text or not all_words:
            continue

        segments_result = list(sat.split([full_text], do_paragraph_segmentation=True))
        
        sentences = []
        if segments_result and segments_result[0]:
            for paragraph in segments_result[0]:
                sentences.extend(paragraph)

        aligned_word_chunks = align_sentences_to_words(sentences, all_words)

        chunks = []
        for chunk_id, sentence_words in enumerate(aligned_word_chunks, 1):
            if not sentence_words:
                continue

            sentence_text = "".join(w["onebest"] for w in sentence_words)
            start_time_ms = sentence_words[0]["bg"]
            end_time_ms = sentence_words[-1]["ed"]
            
            confs = [w["conf"] for w in sentence_words if isinstance(w.get("conf"), (int, float)) and w["conf"] > 0]
            avg_conf = sum(confs) / len(confs) if confs else 0.0

            chunk = {
                "chunk_id": chunk_id,
                "text": sentence_text.strip(),
                "start": start_time_ms / 1000.0,
                "end": end_time_ms / 1000.0,
                "pad_before": 1.0,
                "pad_after": 1.0,
                "asr_conf": avg_conf
            }
            chunks.append(chunk)

        video_data = {
            "video_id": video_id,
            "language": "zh",
            "chunks": chunks
        }
        final_output.append(video_data)

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_json, 'w', encoding='utf-8') as f:
        json.dump(final_output, f, ensure_ascii=False, indent=2)

    print(f"\n处理完成！结果已保存到: {args.output_json}")

if __name__ == "__main__":
    main()

