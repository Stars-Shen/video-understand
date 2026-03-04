#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import logging
from logging.handlers import SysLogHandler, SYSLOG_UDP_PORT
import requests
import time
from datetime import timedelta, datetime
import json as jsonlib
import os

HOST_URL = 'http://lasr.duiopen.com'

AUDIO_CREATE_URL = 'http://lasr.duiopen.com/lasr-file-api/v2/audio?productId=279633154&apikey=0482d937558342449e4d015e9a98ac35'
AUDIO_UPDATE_URL = 'http://lasr.duiopen.com/lasr-file-api/v2/audio/{}/slice/{}?productId=279633154&apikey=0482d937558342449e4d015e9a98ac35'
TASK_CREATE_URL = '/lasr-file-api/v2/task?productId=279633154&apikey=0482d937558342449e4d015e9a98ac35'
TASK_PROGRESS_URL = '/lasr-file-api/v2/task/{}/progress?productId=279633154&apikey=0482d937558342449e4d015e9a98ac35'
TASK_RESULT_URL = '/lasr-file-api/v2/task/{}/result?productId=279633154&apikey=0482d937558342449e4d015e9a98ac35'

###WAV_FILE = '../audios/dial-sentence.mp3'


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
    data = _pick(json_data, ['data']) or json_data
    sentences = _pick(data, ['result']) or []
    segments = _pick(data, ['segment']) or []
    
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
        sent_bg = sent.get('bg')
        sent_ed = sent.get('ed')
        sent_onebest = sent.get('onebest', '')
        sent_conf = sent.get('conf', 0.0)
        
        if sent_bg is None:
            continue
        
        # 构建句子记录
        record = {
            'sentence': {
                'bg': sent_bg,
                'ed': sent_ed,
                'onebest': sent_onebest,
                'conf': sent_conf
            },
            'words': []
        }
        
        # 查找属于该句子的分词
        # 分词的bg在句子时间范围内 [sent_bg, sent_ed]
        for seg in segments:
            if not isinstance(seg, dict):
                continue
            
            seg_bg = seg.get('bg')
            seg_ed = seg.get('ed')
            seg_onebest = seg.get('onebest', '')
            seg_wp = seg.get('wp', '')
            seg_conf = seg.get('conf', 0.0)
            
            if seg_bg is None:
                continue
            
            # 判断分词是否属于该句子：分词的开始时间在句子时间范围内
            if sent_ed is not None:
                if sent_bg <= seg_bg <= sent_ed:
                    word_info = {
                        'bg': seg_bg,
                        'ed': seg_ed,
                        'wp': seg_wp,
                        'conf': seg_conf,
                        'onebest': seg_onebest
                    }
                    record['words'].append(word_info)
            else:
                # 如果句子没有结束时间，只匹配开始时间相同的
                if sent_bg == seg_bg:
                    word_info = {
                        'bg': seg_bg,
                        'ed': seg_ed,
                        'wp': seg_wp,
                        'conf': seg_conf,
                        'onebest': seg_onebest
                    }
                    record['words'].append(word_info)
        
        # 按时间顺序排序分词
        record['words'].sort(key=lambda x: x.get('bg', 0))
        
        merged_records.append(record)

    return merged_records


def dial():
    errno = -1
    error = "unknown error"
    audio_id = None
    task_id = None

    # 1、根据audioId创建转写任务
    createParam = dict(sample_rate=16000,
                       speaker_number=-1,
                       # speaker_rate = 16000,
                       sample_bytes=2,
                       lang='cn',
                       debug=1,
                       use_aux=1,
                       # use_metrics=0,
                       channel=1,
                    #    use_txt_smooth = 0,
                       # use_segment=1,
                       # audio_type='wav',
                       audio_type='mp3',
                       # file_path='/data/resources/lasr-task-reactor/18-41-26_600.m4a')
                       file_path='http://10.12.7.17:8234/audio/testcenter/manualcollections/data/case_data/lasr-task-reactor/1分多钟.mp3')
                       # file_path='http://10.12.7.118:8234/audio/testcenter/manualcollections/oneHour/oneHour.wav')

    begin = time.time()
    try:
        resp = requests.post(
            HOST_URL + TASK_CREATE_URL,
            createParam,
            None,
            timeout=10
        )
        print(resp)

        if resp.status_code == 200:
            json = resp.json()
            print(json)
            errno = json['errno']
            error = str(json['error']).replace('"', "'")
            if errno == 0:
                task_id = json['data']['task_id']
        else:
            errno = resp.status_code
            error = resp.text.replace('"', "'").strip()
            print(error)
    except Exception as ex:
        error = str(ex)
        print(error)

    elpsed = time.time() - begin
    print("task_id:" + task_id)

    if errno != 0:
        return

    # 2、查询任务进度
    progress = 0
    begin = time.time()
    try:
        while (progress < 100):
            resp = requests.get(
                str.format(HOST_URL + TASK_PROGRESS_URL, task_id),
                timeout=10
            )

            if resp.status_code == 200:
                json = resp.json()
                # print(json)
                errno = json['errno']
                error = str(json['error']).replace('"', "'")
                if errno == 0:
                    progress = json['data']['progress']
                    print('progress:' + str(progress))
                    time.sleep(3)
            else:
                errno = resp.status_code
                error = resp.text.replace('"', "'").strip()
    except Exception as ex:
        error = str(ex)
        print(error)

    elpsed = time.time() - begin

    if errno != 0 or progress != 100:
        return

    # 3、查询任务结果
    try:
        resp = requests.get(
            str.format(HOST_URL + TASK_RESULT_URL, task_id),
            timeout=10
        )

        if resp.status_code == 200:
            json = resp.json()
            # print(json)
            # print(jsonlib.dumps(json,ensure_ascii=False))



            # 使用归并方法处理结果
            merged_records = merge_sentence_and_segments(json)
            
            # 输出归并后的结果
            out_path = os.environ.get('LASR_OUT', 'result.jsonl')
            with open(out_path, 'w', encoding='utf-8') as f:
                # for record in merged_records:  #这种是将每条记录都当作一个json
                #     f.write(jsonlib.dumps(record, ensure_ascii=False) + '\n')
                jsonlib.dump(merged_records, f, ensure_ascii=False, indent=2)  #这种是将整个文件中的数据当作一个整体的json
            
            print(f"已归并 {len(merged_records)} 条记录，结果保存到 {out_path}")
            
            # 可选：打印前几条记录作为示例
            if merged_records:
                print("\n前3条记录示例：")
                for i, record in enumerate(merged_records[:3], 1):
                    print(f"\n记录 {i}:")
                    print(f"  句子: {record['sentence']['onebest']}")
                    print(f"  时间: {record['sentence']['bg']}ms - {record['sentence']['ed']}ms")
                    print(f"  置信度: {record['sentence']['conf']:.4f}")
                    print(f"  分词数: {len(record['words'])}")
                    if record['words']:
                        print(f"  前5个词: {[w['onebest'] for w in record['words'][:5]]}")
        else:
            errno = resp.status_code
            error = resp.text.replace('"', "'").strip()
            print(error)
    except Exception as ex:
        error = str(ex)
        print(error)


if __name__ == '__main__':
    dial()
