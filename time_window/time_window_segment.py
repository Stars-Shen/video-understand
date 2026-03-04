import json
import argparse
from pathlib import Path


# 1

def segment_by_time_window(chunks, window_size=30, tolerance=5):
    """
    按时间窗进行分块算法逻辑：
    - 窗口起点：第一个 chunk 的开始时间，或上一块结束后的第一个 chunk 开始时间。
    - 理想终点：window_start_time + window_size。
    - 吸附规则：
        - 检查理想终点落在哪个 chunk 内。
        - 如果该 chunk 的 end 距离理想终点的偏移在 tolerance 内，则该块包含此 chunk 并结束于该 chunk end。
        - 否则（超出容忍范围），该块不包含此 chunk，下一块从该 chunk 的 start 重新开始。
    """
    segments = []
    if not chunks:
        return segments

    current_chunk_indices = []
    # 窗口开始的基准时间点（取第一个 chunk 的开始时间）
    window_start_time = chunks[0]['start']
    
    i = 0
    while i < len(chunks):
        chunk = chunks[i]
        ideal_end_time = window_start_time + window_size
        
        # 情况 1: 如果当前 chunk 的开始时间已经超过了理想终点，说明前一个窗口已经结束
        if chunk['start'] >= ideal_end_time:
            if current_chunk_indices:
                segments.append({
                    "start": chunks[current_chunk_indices[0]]['start'],
                    "end": chunks[current_chunk_indices[-1]]['end'],
                    "text": "".join([chunks[idx]['text'] for idx in current_chunk_indices])
                })
            current_chunk_indices = [i]
            window_start_time = chunk['start']
            i += 1
            continue

        # 情况 2: 如果理想终点落在这个 chunk 内部 (start < ideal_end <= end)
        if chunk['start'] < ideal_end_time <= chunk['end']:
            diff = chunk['end'] - ideal_end_time
            if diff <= tolerance:
                # 在容忍范围内，吸附到当前句末
                current_chunk_indices.append(i)
                segments.append({
                    "start": chunks[current_chunk_indices[0]]['start'],
                    "end": chunk['end'],
                    "text": "".join([chunks[idx]['text'] for idx in current_chunk_indices])
                })
                current_chunk_indices = []
                # 下一个窗口从下一句开始
                if i + 1 < len(chunks):
                    window_start_time = chunks[i+1]['start']
                i += 1
            else:
                # 超出容忍范围，不吸附。当前块结束于上一句。
                if current_chunk_indices:
                    segments.append({
                        "start": chunks[current_chunk_indices[0]]['start'],
                        "end": chunks[current_chunk_indices[-1]]['end'],
                        "text": "".join([chunks[idx]['text'] for idx in current_chunk_indices])
                    })
                current_chunk_indices = []
                # 下一个窗口从“当前这一句”的句首开始
                window_start_time = chunk['start']
                # 注意：这里 i 不自增，下一轮循环会处理当前这个 chunk
            continue

        # 情况 3: 理想终点还在当前 chunk 之后，继续收集
        current_chunk_indices.append(i)
        i += 1

    # 处理最后一组
    if current_chunk_indices:
        segments.append({
            "start": chunks[current_chunk_indices[0]]['start'],
            "end": chunks[current_chunk_indices[-1]]['end'],
            "text": "".join([chunks[idx]['text'] for idx in current_chunk_indices])
        })

    return segments

def main():
    parser = argparse.ArgumentParser(description="Time-window based segmentation with tolerance snapping.")
    parser.add_argument("--input", default="asr_out/final_output.filtered.json", type=Path, help="Input ASR JSON file")
    parser.add_argument("--output", default="asr_out/time_window_segmented.json", type=Path, help="Output segmented JSON file")
    parser.add_argument("--window", type=float, default=30.0, help="Window size in seconds")
    parser.add_argument("--tolerance", type=float, default=5.0, help="Tolerance for snapping to sentence end in seconds")
    args = parser.parse_args()

    # 处理相对路径
    input_path = args.input if not args.input.is_absolute() and not args.input.exists() else args.input
    output_path = args.output if not args.output.is_absolute() else args.output

    if not input_path.exists():
        print(f"Error: Input file not found at {input_path}")
        return

    with open(input_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    results = []
    for item in data:
        video_id = item.get('video_id')
        chunks = item.get('chunks', [])
        print(f"Processing: {video_id} ({len(chunks)} chunks)")
        
        segmented = segment_by_time_window(chunks, args.window, args.tolerance)
        
        results.append({
            "video_id": video_id,
            "segments": segmented
        })

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\nDone! Output saved to: {output_path}")

if __name__ == "__main__":
    main()

