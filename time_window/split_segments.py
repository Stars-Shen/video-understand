import json
import re
import argparse
from pathlib import Path

# 5

SENT_BOUNDARY_RE = re.compile(r"([^。？！；.!?;]+[。？！；.!?;])")


def split_by_strong_boundaries(text: str) -> list[str]:
    """
    强边界切分：按 。 ？ ！ ； 以及英文 . ? ! ; 切分，并保留这些标点。

    说明：
    - 仅按“强边界符号”切分，不做智能断句。
    - 会尽量把标点保留在前一段末尾。
    - 末尾若没有边界符号，也会保留为最后一段。
    """
    if not text:
        return []

    text = text.strip()
    if not text:
        return []

    parts = []
    last_end = 0
    for m in SENT_BOUNDARY_RE.finditer(text):
        seg = m.group(1).strip()
        if seg:
            parts.append(seg)
        last_end = m.end()

    tail = text[last_end:].strip()
    if tail:
        parts.append(tail)

    return parts


def process(input_path: Path, output_path: Path):
    data = json.loads(input_path.read_text(encoding="utf-8"))

    for video_item in data:
        for seg in video_item.get("segments", []):
            text = seg.get("text", "")
            seg["sub_sentences"] = split_by_strong_boundaries(text)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Split each segment text by strong sentence boundaries.")
    parser.add_argument("--input", type=Path, default="asr_out/time_window_segmented.cleaned.json")
    parser.add_argument("--output", type=Path, default="asr_out/time_window_segmented.split_strong.json")
    args = parser.parse_args()

    base = Path("video_understand")
    input_path = args.input if args.input.is_absolute() else args.input
    output_path = args.output if args.output.is_absolute() else args.output

    if not input_path.exists():
        raise SystemExit(f"Input not found: {input_path}")

    process(input_path, output_path)
    print(f"Wrote: {output_path}")


if __name__ == "__main__":
    main()

