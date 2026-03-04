# -*- coding: utf-8 -*-
#用来对输出的重叠分词json进行过滤

import json
import argparse
from pathlib import Path
from typing import Any, Dict, List

def main():
    parser = argparse.ArgumentParser(description="过滤最终的 JSON 输出，移除无效的 chunks。")
    parser.add_argument(
        "--input-json",
        type=Path,
        default=Path("asr_out/final_output.json"),
        help="输入的 final_output.json 文件路径"
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("asr_out/final_output.filtered.json"),
        help="过滤后输出的 JSON 文件路径"
    )
    parser.add_argument(
        "--min-duration",
        type=float,
        default=0.2,
        help="chunk 的最小持续时间（秒），低于此值的将被过滤"
    )
    parser.add_argument(
        "--min-text-len",
        type=int,
        default=3,
        help="chunk 的最小文本长度（字符数），低于此值的将被过滤"
    )
    args = parser.parse_args()

    if not args.input_json.exists():
        raise FileNotFoundError(f"输入文件不存在: {args.input_json}")

    with open(args.input_json, 'r', encoding='utf-8') as f:
        data = json.load(f)

    filtered_data = []
    total_chunks_before = 0
    total_chunks_after = 0

    for video_entry in data:
        total_chunks_before += len(video_entry.get("chunks", []))
        
        filtered_chunks = []
        for chunk in video_entry.get("chunks", []):
            duration = chunk["end"] - chunk["start"]
            text_len = len(chunk["text"].strip())

            # 应用过滤规则
            if duration < args.min_duration:
                continue
            if text_len < args.min_text_len:
                continue
            
            filtered_chunks.append(chunk)

        # 重新编号 chunk_id
        for i, chunk in enumerate(filtered_chunks, 1):
            chunk["chunk_id"] = i

        video_entry["chunks"] = filtered_chunks
        filtered_data.append(video_entry)
        total_chunks_after += len(filtered_chunks)

    # 写入过滤后的文件
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_json, 'w', encoding='utf-8') as f:
        json.dump(filtered_data, f, ensure_ascii=False, indent=2)

    print("过滤完成！")
    print(f"过滤前总 chunks 数: {total_chunks_before}")
    print(f"过滤后总 chunks 数: {total_chunks_after}")
    print(f"结果已保存到: {args.output_json}")

if __name__ == "__main__":
    main()

