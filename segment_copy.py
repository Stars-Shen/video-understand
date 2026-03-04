import re
from pathlib import Path


def parse_merged_txt(file_path: Path) -> list[tuple[str, str]]:
    content = file_path.read_text(encoding="utf-8")

    # 以 "--- FILE: xxx ---" 作为样本分隔符
    pattern = r"(?ms)^--- FILE: (.+?) ---\n(.*?)(?=^--- FILE:|\Z)"
    matches = re.findall(pattern, content)

    samples: list[tuple[str, str]] = []
    for filename, text in matches:
        cleaned_text = "".join(line.strip() for line in text.splitlines() if line.strip())
        samples.append((filename.strip(), cleaned_text))

    return samples


all_samples = parse_merged_txt(Path("asr_out/all_results.txt"))
if not all_samples:
    raise RuntimeError("未从 asr_out/all_results.txt 解析到任何样本，请确认文件格式包含 --- FILE: xxx --- 分隔符")

texts = [t for _, t in all_samples]

from wtpsplit import SaT

sat = SaT("sat-3l", style_or_domain="ersatz", language="zh")

try:
    sat.half().to("cuda")
except Exception:
    pass

segments_gen = sat.split(texts, do_paragraph_segmentation=True)
segments = list(segments_gen)

# segments 期望形状：batch -> paragraphs -> sentences
for idx, (name, _) in enumerate(all_samples):
    print(f"\n==================== SAMPLE {idx + 1}/{len(all_samples)} ====================")
    print(f"FILE: {name}")

    if idx >= len(segments):
        print("[WARN] 模型输出的 batch 数量少于输入文本数量")
        continue

    paragraphs = segments[idx]
    for p_i, para_sents in enumerate(paragraphs, 1):
        para_text = "".join(para_sents)
        print(f"\n--- 段落 {p_i} ---")
        print(para_text)
