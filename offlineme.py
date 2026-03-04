#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import requests
import time
import json as jsonlib
import os
import argparse
from pathlib import Path

HOST = "http://lasr.duiopen.com"
PRODUCT_ID = "279633154"
API_KEY = "0482d937558342449e4d015e9a98ac35"

AUDIO_CREATE_URL = f"{HOST}/lasr-file-api/v2/audio?productId={PRODUCT_ID}&apiKey={API_KEY}"
AUDIO_SLICE_URL = f"{HOST}/lasr-file-api/v2/audio/{{audio_id}}/slice/{{slice_index}}?productId={PRODUCT_ID}&apiKey={API_KEY}"
TASK_CREATE_URL = f"{HOST}/lasr-file-api/v2/task?productId={PRODUCT_ID}&apiKey={API_KEY}"
TASK_PROGRESS_URL = f"{HOST}/lasr-file-api/v2/task/{{task_id}}/progress?productId={PRODUCT_ID}&apiKey={API_KEY}"
TASK_RESULT_URL = f"{HOST}/lasr-file-api/v2/task/{{task_id}}/result?productId={PRODUCT_ID}&apiKey={API_KEY}"


def create_audio(audio_type="mp3", sample_rate=16000, channel=1, sample_bytes=2, slice_num=1):
    """
    第一步：创建 audio_id（告诉服务器你要上传一个多少片的音频）
    """
    data = {
        "audio_type": audio_type,
        "sample_rate": sample_rate,
        "channel": channel,
        "sample_bytes": sample_bytes,
        "slice_num": slice_num,
    }

    resp = requests.post(AUDIO_CREATE_URL, data=data, timeout=10)
    print("AUDIO_CREATE:", resp.status_code, resp.text)

    resp.raise_for_status()
    js = resp.json()
    if js["errno"] != 0:
        raise RuntimeError(f"create_audio error: {js}")

    audio_id = js["data"]["audio_id"]
    print("audio_id:", audio_id)
    return audio_id


def upload_audio_slice(audio_id, file_path, slice_index=0):
    """
    第二步：上传具体的音频分片
    小文件可以 slice_num=1, slice_index=0 一次性传完
    """
    url = AUDIO_SLICE_URL.format(audio_id=audio_id, slice_index=slice_index)

    # 注意：这里必须用 multipart/form-data，所以用 files 参数
    with open(file_path, "rb") as f:
        files = {
            "file": f  # 字段名根据文档就是 file
        }
        resp = requests.post(url, files=files, timeout=60)

    print("AUDIO_SLICE:", resp.status_code, resp.text)
    resp.raise_for_status()
    js = resp.json()
    if js["errno"] != 0:
        raise RuntimeError(f"upload_audio_slice error: {js}")

    print("AUDIO_SLICE saved slices:", js["data"]["slices"])


def create_task_with_audio(audio_id, lang="cn"):
    """
    第三步：用 audio_id 创建转写任务
    """
    data = {
        "audio_id": audio_id,
        "lang": lang,
        # "use_aux": 1,         # 返回情绪/性别/年龄等
        "use_txt_smooth": 1,
        "use_inverse_txt": 1,
        "sample_rate": 16000,
        "sample_bytes": 2,
        "channel": 1,
        "use_segment": 1,
        "use_fullstop": 1,
        "use_paragraph": 1,
        "use_confidence": 1,
        "use_nbest_confi": 1,
        "use_word_confi": 1,
    }

    resp = requests.post(TASK_CREATE_URL, data=data, timeout=10)
    print("TASK_CREATE:", resp.status_code, resp.text)

    resp.raise_for_status()
    js = resp.json()
    if js["errno"] != 0:
        raise RuntimeError(f"create_task error: {js}")

    task_id = js["data"]["task_id"]
    print("task_id:", task_id)
    return task_id


def wait_for_task(task_id, max_wait_sec=300):
    """
    第四步：轮询任务进度，直到 progress=100 或超时
    """
    start = time.time()
    progress = 0
    while progress < 100 and time.time() - start < max_wait_sec:
        url = TASK_PROGRESS_URL.format(task_id=task_id)
        resp = requests.get(url, timeout=10)
        print("TASK_PROGRESS raw:", resp.status_code, resp.text)

        resp.raise_for_status()
        js = resp.json()
        if js["errno"] != 0:
            raise RuntimeError(f"task progress error: {js}")

        progress = js["data"]["progress"]
        print(f"progress: {progress}")
        if progress < 100:
            time.sleep(3)

    if progress < 100:
        raise RuntimeError(f"task not finished, last progress={progress}")


def get_task_result(task_id):
    """
    第五步：获取任务结果（原样 JSON 返回）
    """
    url = TASK_RESULT_URL.format(task_id=task_id)
    resp = requests.get(url, timeout=30)
    print("TASK_RESULT raw:", resp.status_code, resp.text)

    resp.raise_for_status()
    js = resp.json()
    if js["errno"] != 0:
        raise RuntimeError(f"task result error: {js}")

    # 打印漂亮点（可选）
    print(jsonlib.dumps(js, ensure_ascii=False, indent=2))
    return js


def merge_sentence_and_segments(json_data):
    """
    将接口返回的信息中，属于同一个时间戳的句子和分词归并为一条记录

    Args:
        json_data: API返回的JSON数据，包含result和segment字段

    Returns:
        list: 归并后的记录列表，每个记录包含句子信息和对应的分词列表
    """

    def _pick(obj, keys, default=None):
        """从嵌套字典中提取值"""
        cur = obj
        for k in keys:
            if isinstance(cur, dict) and k in cur:
                cur = cur[k]
            else:
                return default
        return cur

    # 提取result（句子）和segment（分词）
    data = _pick(json_data, ["data"]) or json_data
    sentences = _pick(data, ["result"]) or []
    segments = _pick(data, ["segment"]) or []

    if not isinstance(sentences, list):
        sentences = []
    if not isinstance(segments, list):
        segments = []

    # 构建归并结果
    merged_records = []

    for sent in sentences:
        if not isinstance(sent, dict):
            continue

        # 提取句子信息
        sent_bg = sent.get("bg")
        sent_ed = sent.get("ed")
        sent_onebest = sent.get("onebest", "")
        sent_conf = sent.get("conf", 0.0)

        if sent_bg is None:
            continue

        # 构建句子记录
        record = {
            "sentence": {
                "bg": sent_bg,
                "ed": sent_ed,
                "onebest": sent_onebest,
                "conf": sent_conf,
            },
            "words": [],
        }

        # 查找属于该句子的分词
        # 分词的bg在句子时间范围内 [sent_bg, sent_ed]
        for seg in segments:
            if not isinstance(seg, dict):
                continue

            seg_bg = seg.get("bg")
            seg_ed = seg.get("ed")
            seg_onebest = seg.get("onebest", "")
            seg_wp = seg.get("wp", "")
            seg_conf = seg.get("conf", 0.0)

            if seg_bg is None:
                continue

            # 判断分词是否属于该句子：分词的开始时间在句子时间范围内
            if sent_ed is not None:
                if sent_bg <= seg_bg <= sent_ed:
                    word_info = {
                        "bg": seg_bg,
                        "ed": seg_ed,
                        "wp": seg_wp,
                        "conf": seg_conf,
                        "onebest": seg_onebest,
                    }
                    record["words"].append(word_info)
            else:
                # 如果句子没有结束时间，只匹配开始时间相同的
                if sent_bg == seg_bg:
                    word_info = {
                        "bg": seg_bg,
                        "ed": seg_ed,
                        "wp": seg_wp,
                        "conf": seg_conf,
                        "onebest": seg_onebest,
                    }
                    record["words"].append(word_info)

        # 按时间顺序排序分词
        record["words"].sort(key=lambda x: x.get("bg", 0))

        merged_records.append(record)

    return merged_records


def save_merged_records(result_json, out_path=None):
    merged_records = merge_sentence_and_segments(result_json)

    out_path = out_path or os.environ.get("LASR_OUT", "result.jsonl")
    out_dir = os.path.dirname(out_path)
    if out_dir and not os.path.exists(out_dir):
        os.makedirs(out_dir, exist_ok=True)

    with open(out_path, "w", encoding="utf-8") as f:
        jsonlib.dump(merged_records, f, ensure_ascii=False, indent=2)

    print(f"已归并 {len(merged_records)} 条记录，结果保存到 {out_path}")

    if merged_records:
        print("\n前3条记录示例：")
        for i, record in enumerate(merged_records[:3], 1):
            sent = record.get("sentence", {})
            print(f"\n记录 {i}:")
            print(f"  句子: {sent.get('onebest', '')}")
            print(f"  时间: {sent.get('bg')}ms - {sent.get('ed')}ms")
            conf = sent.get("conf", 0.0)
            try:
                print(f"  置信度: {float(conf):.4f}")
            except Exception:
                print(f"  置信度: {conf}")
            words = record.get("words", []) or []
            print(f"  分词数: {len(words)}")
            if words:
                print(f"  前5个词: {[w.get('onebest', '') for w in words[:5]]}")

    return merged_records


# ==== 新增：把 result 里的所有 onebest 抽出并写入 txt ====


def extract_onebest_text(result_json):
    """
    从接口返回 JSON 中，把所有 onebest 抽出来，拼成一段文本（按顺序换行）
    兼容：单通道(result) & 多通道(channels) 两种结构
    """
    data = result_json.get("data", {})
    texts = []

    if "channels" in data and data["channels"] is not None:
        # 多通道情况
        for ch in data["channels"]:
            if not ch:
                continue
            # 通道内部也有 errno / result
            if ch.get("errno", 0) != 0:
                continue
            for seg in ch.get("result", []) or []:
                onebest = seg.get("onebest", "")
                if onebest:
                    texts.append(onebest)
    else:
        # 单通道情况：data.result 是一个 list
        for seg in data.get("result", []) or []:
            onebest = seg.get("onebest", "")
            if onebest:
                texts.append(onebest)

    # 这里选择每个句子一行，如果你更想要空格拼成一整段，可以用 " ".join(texts)
    return "\n".join(texts)


def save_onebest_to_txt(result_json, out_path="output.txt"):
    """
    把抽取的 onebest 文本写入到一个 txt 文件
    """
    text = extract_onebest_text(result_json)

    # 确保目录存在
    out_dir = os.path.dirname(out_path)
    if out_dir and not os.path.exists(out_dir):
        os.makedirs(out_dir, exist_ok=True)

    with open(out_path, "w", encoding="utf-8") as f:
        f.write(text)

    print(f"[INFO] 已写入 onebest 文本到: {out_path}")


def _iter_audio_files(input_dir: Path, suffixes: tuple[str, ...], recursive: bool = True):
    if recursive:
        for p in input_dir.rglob("*"):
            if p.is_file() and p.suffix.lower() in suffixes:
                yield p
    else:
        for p in input_dir.iterdir():
            if p.is_file() and p.suffix.lower() in suffixes:
                yield p


def process_one_file(
    audio_path: Path,
    input_root: Path,
    max_wait_sec: int,
    lang: str = "cn",
):
    rel_path = audio_path.relative_to(input_root).as_posix()

    print(f"\n===== 处理文件: {audio_path} =====")

    audio_id = create_audio(
        audio_type=audio_path.suffix.lstrip(".").lower(),
        sample_rate=16000,
        channel=1,
        sample_bytes=2,
        slice_num=1,
    )

    upload_audio_slice(audio_id, str(audio_path), slice_index=0)

    task_id = create_task_with_audio(audio_id, lang=lang)
    wait_for_task(task_id, max_wait_sec=max_wait_sec)
    result = get_task_result(task_id)

    merged_records = merge_sentence_and_segments(result)
    onebest_text = extract_onebest_text(result)

    return rel_path, merged_records, onebest_text


def main():
    parser = argparse.ArgumentParser(description="批量递归转写目录下的 mp3 音频")
    parser.add_argument("--input_dir", default = "../video_understand/audio_data", help="输入目录（递归扫描）")
    parser.add_argument("--out-dir", default="asr_out", help="输出目录（默认: asr_out）")
    parser.add_argument("--max-wait-sec", type=int, default=300, help="单个任务最大等待秒数（默认: 300）")
    parser.add_argument("--lang", default="cn", help="识别语言（默认: cn）")
    parser.add_argument("--no-recursive", action="store_true", help="不递归，仅处理当前目录")
    parser.add_argument("--merged-json-out", default="all_results.json", help="汇总 JSON 输出文件名（写入到 out-dir 下）")
    parser.add_argument("--merged-txt-out", default="all_results.txt", help="汇总 TXT 输出文件名（写入到 out-dir 下）")
    args = parser.parse_args()

    input_dir = Path(args.input_dir).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()

    if not input_dir.exists() or not input_dir.is_dir():
        raise RuntimeError(f"input_dir 不存在或不是目录: {input_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)

    suffixes = (".mp3",)
    files = sorted(_iter_audio_files(input_dir, suffixes=suffixes, recursive=not args.no_recursive))

    if not files:
        print(f"[WARN] 在目录中未找到 {suffixes} 文件: {input_dir}")
        return

    print(f"[INFO] 找到 {len(files)} 个文件，开始处理。输出目录: {out_dir}")

    merged_json = {}
    merged_txt_blocks = []

    ok = 0
    failed = 0
    for p in files:
        try:
            rel_path, merged_records, onebest_text = process_one_file(
                p,
                input_root=input_dir,
                max_wait_sec=args.max_wait_sec,
                lang=args.lang,
            )
            merged_json[rel_path] = merged_records
            merged_txt_blocks.append(f"--- FILE: {rel_path} ---\n{onebest_text}\n")
            ok += 1
        except Exception as e:
            failed += 1
            print(f"[ERROR] 处理失败: {p} -> {e}")

    json_out_path = out_dir / args.merged_json_out
    with open(json_out_path, "w", encoding="utf-8") as f:
        jsonlib.dump(merged_json, f, ensure_ascii=False, indent=2)

    txt_out_path = out_dir / args.merged_txt_out
    with open(txt_out_path, "w", encoding="utf-8") as f:
        f.write("\n\n".join(merged_txt_blocks))

    print(f"\n[DONE] 完成。成功: {ok}, 失败: {failed}, 总数: {len(files)}")
    print(f"[DONE] 汇总 JSON: {json_out_path}")
    print(f"[DONE] 汇总 TXT:  {txt_out_path}")


if __name__ == "__main__":
    main()
