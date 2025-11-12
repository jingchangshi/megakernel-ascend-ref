#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
JSON跟踪文件分析工具
分析workloop、tile launch时间差以及统计readCond和enqueueAIC的时间
注意：ts和dur的单位都是微秒(us)
"""

import json
import numpy as np
from collections import defaultdict
from typing import List, Dict, Tuple


def parse_json_file(file_path: str) -> List[Dict]:
    """读取JSON文件"""
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data if isinstance(data, list) else [data]


def find_work_entries(data: List[Dict]) -> List[Dict]:
    """找到所有cat为aicpu_op且name为work的条目"""
    work_entries = []
    for entry in data:
        if entry.get('cat') == 'aicpu_op' and entry.get('name') == 'work':
            work_entries.append(entry)
    return work_entries


def get_time_range(work_entry: Dict) -> Tuple[float, float]:
    """
    计算work条目的时间范围
    ts和dur单位都为us
    返回值统一为us
    """
    start_time = work_entry['ts']  # us
    duration = work_entry['dur']  # us
    end_time = start_time + duration
    return start_time, end_time


def find_entries_in_range(data: List[Dict], start_time: float, end_time: float, 
                          categories: List[str]) -> List[Dict]:
    """找到指定时间范围内的指定category的条目"""
    entries = []
    for entry in data:
        cat = entry.get('cat', '')
        # 支持多种可能的category名称
        if cat in categories:
            entry_ts = entry.get('ts', 0)
            if start_time <= entry_ts <= end_time:
                entries.append(entry)
    return entries


def parse_op_tile(name: str) -> Tuple[int, int]:
    """
    从name中解析op和tileId
    例如: "14_12" -> (14, 12)
    """
    try:
        parts = name.split('_')
        if len(parts) >= 2:
            op = int(parts[0])
            tile_id = int(parts[1])
            return op, tile_id
    except (ValueError, IndexError):
        pass
    return None, None


def group_by_op(entries: List[Dict]) -> Dict[int, List[Dict]]:
    """按op分组"""
    op_groups = defaultdict(list)
    for entry in entries:
        name = entry.get('name', '')
        op, tile_id = parse_op_tile(name)
        if op is not None:
            entry['_op'] = op
            entry['_tile_id'] = tile_id
            op_groups[op].append(entry)
    return op_groups


def calculate_tile_launch_diff(op_groups: Dict[int, List[Dict]]) -> Dict[int, List[float]]:
    """
    计算每个op的tile launch时间差
    返回：{op: [diff1, diff2, ...]}，单位为us
    """
    op_diffs = {}
    for op, entries in op_groups.items():
        # 按ts排序
        sorted_entries = sorted(entries, key=lambda x: x['ts'])
        
        diffs = []
        for i in range(1, len(sorted_entries)):
            # 计算相邻tile的启动时间差，单位us
            time_diff = sorted_entries[i]['ts'] - sorted_entries[i-1]['ts']
            diffs.append(time_diff)
        
        op_diffs[op] = {
            'tile_count': len(sorted_entries),
            'tile_ids': [e['_tile_id'] for e in sorted_entries],
            'start_times': [e['ts'] for e in sorted_entries],
            'diffs': diffs
        }
    
    return op_diffs


def find_specific_entries(data: List[Dict], start_time: float, end_time: float, 
                         names: List[str]) -> Dict[str, List[Dict]]:
    """找到指定时间范围内的特定name的条目"""
    result = {name: [] for name in names}
    
    for entry in data:
        if entry.get('cat') in ['aicpu_op', 'aicpu_o']:
            entry_name = entry.get('name', '')
            if entry_name in names:
                entry_ts = entry.get('ts', 0)
                if start_time <= entry_ts <= end_time:
                    result[entry_name].append(entry)
    
    return result


def calculate_statistics(values: List[float]) -> Dict:
    """计算统计数据"""
    if not values:
        return {
            'count': 0,
            'mean': 0,
            'max': 0,
            'min': 0,
            'p50': 0,
            'p95': 0,
            'p99': 0,
            'std': 0
        }
    
    arr = np.array(values)
    return {
        'count': len(values),
        'mean': float(np.mean(arr)),
        'max': float(np.max(arr)),
        'min': float(np.min(arr)),
        'p50': float(np.percentile(arr, 50)),
        'p95': float(np.percentile(arr, 95)),
        'p99': float(np.percentile(arr, 99)),
        'std': float(np.std(arr))
    }


def analyze_trace_file(file_path: str):
    """主分析函数"""
    print(f"正在读取文件: {file_path}")
    data = parse_json_file(file_path)
    print(f"共读取 {len(data)} 条记录\n")
    
    # 1. 找到work条目
    work_entries = find_work_entries(data)
    print(f"找到 {len(work_entries)} 个work条目\n")
    
    # 对每个work条目进行分析
    for idx, work_entry in enumerate(work_entries):
        print(f"{'='*80}")
        print(f"分析Work #{idx + 1}")
        print(f"{'='*80}")
        
        # 获取时间范围
        start_time, end_time = get_time_range(work_entry)
        duration_us = end_time - start_time
        print(f"Work时间范围:")
        print(f"  起始时间: {start_time:.2f} us")
        print(f"  结束时间: {end_time:.2f} us")
        print(f"  持续时间: {duration_us:.2f} us\n")
        
        # 2. 找到aiv或aic的条目
        aic_entries = find_entries_in_range(data, start_time, end_time, 
                                            ['aiv_op', 'aic_op'])
        print(f"在此时间范围内找到 {len(aic_entries)} 个AIC/AIV条目\n")
        
        # 3. 按op分组并计算tile launch差值
        if aic_entries:
            op_groups = group_by_op(aic_entries)
            op_diffs = calculate_tile_launch_diff(op_groups)
            
            print(f"Tile Launch时间差分析:")
            print(f"{'='*80}")
            for op in sorted(op_diffs.keys()):
                info = op_diffs[op]
                print(f"\nOP {op}:")
                print(f"  Tile数量: {info['tile_count']}")
                print(f"  Tile IDs: {info['tile_ids']}")
                
                if info['diffs']:
                    stats = calculate_statistics(info['diffs'])
                    print(f"  Launch时间差统计 (us):")
                    print(f"    平均值: {stats['mean']:.3f}")
                    print(f"    最小值: {stats['min']:.3f}")
                    print(f"    最大值: {stats['max']:.3f}")
                    print(f"    中位数: {stats['p50']:.3f}")
                    print(f"    95%值: {stats['p95']:.3f}")
                    print(f"    99%值: {stats['p99']:.3f}")
                    print(f"    标准差: {stats['std']:.3f}")
                    print(f"    详细差值: {[f'{d:.3f}' for d in info['diffs']]}")
        
        # 4. 统计readCond和enqueueAIC
        print(f"\n{'='*80}")
        print(f"{['readCond', 'enqueueAIC', 'launchTile']}统计:")
        print(f"{'='*80}")
        
        specific_entries = find_specific_entries(data, start_time, end_time, 
                                                 ['readCond', 'enqueueAIC', 'launchTile'])
        
        for name, entries in specific_entries.items():
            print(f"\n{name}:")
            if entries:
                durations = [entry['dur'] for entry in entries]
                stats = calculate_statistics(durations)
                
                print(f"  数量: {stats['count']}")
                print(f"  平均值: {stats['mean']:.3f} us")
                print(f"  最小值: {stats['min']:.3f} us")
                print(f"  最大值: {stats['max']:.3f} us")
                print(f"  中位数: {stats['p50']:.3f} us")
                print(f"  95%值: {stats['p95']:.3f} us")
                print(f"  99%值: {stats['p99']:.3f} us")
                print(f"  标准差: {stats['std']:.3f} us")
            else:
                print(f"  未找到{name}条目")
        
        print(f"\n")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        file_path = sys.argv[1]
    else:
        file_path = input("请输入JSON文件路径: ").strip()
    
    try:
        analyze_trace_file(file_path)
    except FileNotFoundError:
        print(f"错误: 找不到文件 {file_path}")
    except json.JSONDecodeError as e:
        print(f"错误: JSON解析失败 - {e}")
    except Exception as e:
        print(f"错误: {e}")
        import traceback
        traceback.print_exc()
