import json
import re
import argparse
from pathlib import Path


# 4

def clean_redundant_fillers(text):
    """
    清洗 ASR 文本中的重复口头填充 (A + 标点/空格 + A)
    例如: "因为？因为" -> "因为", "你。你" -> "你"
    """
    # 定义常见的口头禅词汇
    filler_words = [
        "因为", "所以", "但是", "如果", "就是", "其实", 
        "这个", "那个", "那么", "然后",
        "我", "你", "他", "她", "它", "我们", "你们", "他们",
        "从", "在", "到", "以"
    ]
    
    cleaned_text = text
    for word in filler_words:
        # 正则说明: 
        # (?:^|(?<=[\s\u4e00-\u9fa5])) : 起始位置或汉字/空格之后
        # {word} : 目标词
        # [\s，。？！,.;?!]+ : 中间的标点或空格
        # {word} : 重复的目标词
        pattern = rf"{word}[\s，。？！,.;?!]+{word}"
        # 替换为单个词
        cleaned_text = re.sub(pattern, word, cleaned_text)
    
    # 处理连续三个相同词的情况 (A标点A标点A)
    # 循环运行几次以确保彻底清洗
    for _ in range(2):
        for word in filler_words:
            pattern = rf"{word}[\s，。？！,.;?!]+{word}"
            cleaned_text = re.sub(pattern, word, cleaned_text)
            
    return cleaned_text

def process_json(input_path, output_path):
    if not input_path.exists():
        print(f"错误: 找不到输入文件 {input_path}")
        return

    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    print("开始清洗文本中的重复口头填充...")
    for video_item in data:
        for seg in video_item.get("segments", []):
            original = seg["text"]
            cleaned = clean_redundant_fillers(original)
            seg["text"] = cleaned

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    print(f"清洗完成！结果保存至: {output_path}")

def main():
    parser = argparse.ArgumentParser(description="清洗 ASR 文本中的 A+A 重复口头填充。")
    parser.add_argument("--input", default="asr_out/time_window_segmented.final.json", type=Path)
    parser.add_argument("--output", default="asr_out/time_window_segmented.cleaned.json", type=Path)
    
    args = parser.parse_args()
    
    base_dir = Path("video_understand")
    input_path = args.input if not args.input.is_absolute() else args.input
    output_path = args.output if not args.output.is_absolute() else args.output
    
    process_json(input_path, output_path)

if __name__ == "__main__":
    main()

