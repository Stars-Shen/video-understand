import re
from pathlib import Path
import argparse
#用于产出分段txt


def parse_merged_txt(file_path: Path) -> list[tuple[str, str]]:
    """解析合并后的 txt 文件，返回 (文件名, 文本内容) 的列表"""
    content = file_path.read_text(encoding="utf-8")

    # 以 "--- FILE: xxx ---" 作为样本分隔符
    pattern = r"(?ms)^--- FILE: (.+?) ---\n(.*?)(?=^--- FILE:|\Z)"
    matches = re.findall(pattern, content)

    samples: list[tuple[str, str]] = []
    for filename, text in matches:
        cleaned_text = "".join(line.strip() for line in text.splitlines() if line.strip())
        samples.append((filename.strip(), cleaned_text))

    return samples


def main():
    parser = argparse.ArgumentParser(description="Parse and segment ASR text, saving the output to a file.")
    parser.add_argument("--input-file", default="asr_out/all_results.txt", type=Path, help="输入的汇总 TXT 文件")
    parser.add_argument("--output-file", default="asr_out/segmented_output_ud.txt", type=Path, help="分段结果的输出文件")
    args = parser.parse_args()

    all_samples = parse_merged_txt(args.input_file)
    if not all_samples:
        raise RuntimeError(f"未从 {args.input_file} 解析到任何样本，请确认文件格式。")

    texts = [t for _, t in all_samples]

    from wtpsplit import SaT

    print("正在加载分段模型...")
    sat = SaT("sat-3l", style_or_domain="ersatz", language="zh")

    try:
        sat.half().to("cuda")
        print("模型已加载到 GPU。")
    except Exception:
        print("CUDA 不可用，模型将在 CPU 上运行。")
        pass

    print("正在进行分段处理...")
    segments_gen = sat.split(texts, do_paragraph_segmentation=True)
    segments = list(segments_gen)

    output_lines = []
    # segments 期望形状：batch -> paragraphs -> sentences
    for idx, (name, _) in enumerate(all_samples):
        output_lines.append(f"==================== SAMPLE {idx + 1}/{len(all_samples)} ====================")
        output_lines.append(f"FILE: {name}")

        if idx >= len(segments):
            output_lines.append("[WARN] 模型输出的 batch 数量少于输入文本数量")
            continue

        paragraphs = segments[idx]
        for p_i, para_sents in enumerate(paragraphs, 1):
            para_text = "".join(para_sents)
            output_lines.append(f"\n--- 段落 {p_i} ---")
            output_lines.append(para_text)
    
    # 确保输出目录存在
    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    
    # 写入文件
    with open(args.output_file, 'w', encoding='utf-8') as f:
        f.write("\n".join(output_lines))

    print(f"\n处理完成！分段结果已保存到: {args.output_file}")


if __name__ == "__main__":
    main()
