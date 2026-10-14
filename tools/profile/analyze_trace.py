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
import os


def parse_json_file(file_path: str) -> List[Dict]:
    """读取JSON文件"""
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data if isinstance(data, list) else [data]


def find_work_entries(data: List[Dict]) -> List[Dict]:
    """找到所有cat为aicpu_op且name为work的条目

    支持Plan C的graph_id区分：当to_json.py检测到graph_id→model_tag映射时，
    会将work重命名为target_work/draft_work。此函数同时匹配这三种名称。
    """
    work_entries = []
    work_names = {"work", "target_work", "draft_work"}
    for entry in data:
        if entry.get('cat') in ['aicpu_op', 'aicpu_o'] and entry.get('name') in work_names:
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


def time_ranges_overlap(range1: Tuple[float, float], range2: Tuple[float, float]) -> bool:
    """
    判断两个时间范围是否重叠
    range1: (start1, end1)
    range2: (start2, end2)
    """
    start1, end1 = range1
    start2, end2 = range2
    # 如果range1的结束时间 >= range2的开始时间 且 range2的结束时间 >= range1的开始时间，则重叠
    return end1 >= start2 and end2 >= start1


def merge_overlapping_works(work_entries: List[Dict]) -> List[List[Dict]]:
    """
    将有重叠的work合并成组
    返回：[[work1, work2], [work3], ...] 每个子列表是一组有重叠的work
    """
    if not work_entries:
        return []
    
    # 为每个work计算时间范围并附加到work对象中
    works_with_ranges = []
    for work in work_entries:
        start, end = get_time_range(work)
        works_with_ranges.append({
            'work': work,
            'start': start,
            'end': end
        })
    
    # 按开始时间排序
    works_with_ranges.sort(key=lambda x: x['start'])
    
    # 使用并查集或简单的贪心算法来分组
    groups = []
    current_group = [works_with_ranges[0]]
    current_start = works_with_ranges[0]['start']
    current_end = works_with_ranges[0]['end']
    
    for i in range(1, len(works_with_ranges)):
        work_info = works_with_ranges[i]
        # 检查当前work是否与当前组重叠
        if work_info['start'] <= current_end:
            # 重叠，加入当前组
            current_group.append(work_info)
            # 更新当前组的结束时间
            current_end = max(current_end, work_info['end'])
        else:
            # 不重叠，保存当前组，开始新组
            groups.append([item['work'] for item in current_group])
            current_group = [work_info]
            current_start = work_info['start']
            current_end = work_info['end']
    
    # 添加最后一组
    if current_group:
        groups.append([item['work'] for item in current_group])
    
    return groups


def find_entries_in_range(data: List[Dict], start_time: float, end_time: float, 
                          categories: List[str]) -> List[Dict]:
    """找到指定时间范围内的指定category的条目"""
    entries = []
    for entry in data:
        cat = entry.get('cat', '')
        # 精确匹配category，避免'aic'匹配到'aicpu_op'
        # 检查cat是否以指定的category开头或完全匹配
        matches = False
        for c in categories:
            if cat == c or cat.startswith(c + '_'):
                matches = True
                break
        
        if matches:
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
    """
    主分析函数
    自动检测work的时间重叠，有重叠的合并统计，没有重叠的单独统计
    """
    print(f"正在读取文件: {file_path}")
    data = parse_json_file(file_path)
    print(f"共读取 {len(data)} 条记录\n")
    
    # 1. 找到work条目
    work_entries = find_work_entries(data)
    print(f"找到 {len(work_entries)} 个work条目\n")
    
    if not work_entries:
        print("未找到work条目，退出分析")
        return
    
    # 2. 将有重叠的work分组
    work_groups = merge_overlapping_works(work_entries)
    
    print(f"{'='*80}")
    print(f"Work分组结果：共 {len(work_groups)} 组")
    print(f"{'='*80}\n")
    
    for group_idx, group_works in enumerate(work_groups):
        if len(group_works) > 1:
            # 多个work有重叠，合并分析
            print(f"{'='*80}")
            print(f"组 #{group_idx + 1} - 合并分析（{len(group_works)} 个重叠的work）")
            print(f"{'='*80}\n")
            
            # 显示每个work的基本信息
            print("各个Work的时间范围:")
            all_start_times = []
            all_end_times = []
            
            for idx, work_entry in enumerate(group_works):
                start_time, end_time = get_time_range(work_entry)
                all_start_times.append(start_time)
                all_end_times.append(end_time)
                duration = end_time - start_time
                tid = work_entry.get('tid', 'unknown')
                print(f"  Work #{idx + 1} (线程ID: {tid}):")
                print(f"    起始: {start_time:.2f} us")
                print(f"    结束: {end_time:.2f} us")
                print(f"    持续: {duration:.2f} us")
            
            # 计算合并后的时间范围
            merged_start = min(all_start_times)
            merged_end = max(all_end_times)
            merged_duration = merged_end - merged_start
            
            print(f"\n合并后的时间范围:")
            print(f"  起始时间: {merged_start:.2f} us")
            print(f"  结束时间: {merged_end:.2f} us")
            print(f"  总跨度: {merged_duration:.2f} us\n")
            
            # 在合并的时间范围内进行统计
            analyze_time_range(data, merged_start, merged_end, f"组 #{group_idx + 1}")
            
        else:
            # 单个work，单独分析
            work_entry = group_works[0]
            print(f"{'='*80}")
            print(f"组 #{group_idx + 1} - 单独work（无重叠）")
            print(f"{'='*80}\n")
            
            # 获取时间范围
            start_time, end_time = get_time_range(work_entry)
            duration_us = end_time - start_time
            tid = work_entry.get('tid', 'unknown')
            print(f"Work时间范围 (线程ID: {tid}):")
            print(f"  起始时间: {start_time:.2f} us")
            print(f"  结束时间: {end_time:.2f} us")
            print(f"  持续时间: {duration_us:.2f} us\n")
            
            # 分析这个时间范围
            analyze_time_range(data, start_time, end_time, f"组 #{group_idx + 1}")
        
        print(f"\n")


def find_callbacks_in_range(data: List[Dict], start_time: float, end_time: float) -> List[Dict]:
    """找到指定时间范围内的callback条目"""
    callbacks = []
    for entry in data:
        if entry.get('cat') in ['aicpu_op', 'aicpu_o']:
            entry_name = entry.get('name', '').lower()
            # 匹配callback相关的name
            if 'callback' in entry_name or 'call_back' in entry_name:
                entry_ts = entry.get('ts', 0)
                if start_time <= entry_ts <= end_time:
                    callbacks.append(entry)
    return callbacks


def determine_aicpu_tid_from_op(op_tid: int, cat: str, 
                                aic_per_aicpu: List[int] = None) -> int:
    """
    根据AIC/AIV op的tid确定负责的aicpu tid
    
    参数:
        op_tid: AIC/AIV op的tid
        cat: 类别 ('aic_op'或'aiv_op')
        aic_per_aicpu: 每个aicpu负责的AIC数量列表，例如[7, 7, 6]表示
                       aicpu_tid=0负责7个AIC，tid=1负责7个，tid=2负责6个
    
    返回:
        对应的aicpu tid
    """
    # 默认配置：3个aicpu线程，分别负责[7, 7, 6]个AIC
    if aic_per_aicpu is None:
        aic_per_aicpu = [7, 7, 6]
    
    # 确定AIC的编号
    # AIV: tid范围是20-59，每个AIC配2个AIV
    # AIV tid -> AIC id: (tid - 20) // 2
    aicCount = 20
    if (os.environ.get('ENABLE_PLATFORM_A3') == "ON"):
        aicCount = 24
    if op_tid >= aicCount:
        aic_id = (op_tid - aicCount) // 2
    else:
        aic_id = op_tid
    
    # 根据AIC id确定对应的aicpu tid
    cumsum = 0
    for aicpu_tid, count in enumerate(aic_per_aicpu):
        if aic_id < cumsum + count:
            return str(aicpu_tid)
        cumsum += count


def match_ops_with_callbacks(aic_entries: List[Dict], callbacks: List[Dict], 
                             strategy: str = 'tid_based',
                             aic_per_aicpu: List[int] = None) -> List[Dict]:
    """
    将AIC/AIV op与callback进行匹配
    
    strategy:
        - 'time_order': 按时间顺序匹配（旧版，不考虑tid）
        - 'tid_based': 基于tid绑定关系匹配（新版，推荐）
    
    aic_per_aicpu: 每个aicpu负责的AIC数量，例如[7, 7, 6]
    """
    results = []
    
    if strategy == 'tid_based':
        # 新策略：基于tid的绑定关系
        
        # 1. 按aicpu tid分组callbacks
        callbacks_by_aicpu_tid = defaultdict(list)
        for cb in callbacks:
            aicpu_tid = cb.get('tid')
            if aicpu_tid is not None:
                callbacks_by_aicpu_tid[aicpu_tid].append(cb)
        
        # 2. 为每个op确定负责的aicpu tid和完成时间
        ops_with_info = []
        for op in aic_entries:
            op_tid = op.get('tid')
            cat = op.get('cat', '')
            
            # 确定负责的aicpu tid
            aicpu_tid = determine_aicpu_tid_from_op(op_tid, cat, aic_per_aicpu)
            
            start_time = op['ts']
            end_time   = start_time + op['dur']
            ops_with_info.append({
                'op': op,
                'op_tid': op_tid,
                'cat': cat,
                'start_time': start_time,
                'end_time': end_time,
                'aicpu_tid': aicpu_tid,
                'name': op.get('name', '')
            })
        
        # 3. 按aicpu tid分组ops
        ops_by_aicpu_tid = defaultdict(list)
        for op_info in ops_with_info:
            ops_by_aicpu_tid[op_info['aicpu_tid']].append(op_info)
        
        # 4. 在每个aicpu tid内部进行匹配
        for aicpu_tid in sorted(ops_by_aicpu_tid.keys()):
            # 该aicpu tid负责的所有ops
            ops = ops_by_aicpu_tid[aicpu_tid]
            # 该aicpu tid的所有callbacks
            cbs = callbacks_by_aicpu_tid.get(aicpu_tid, [])

            # mix算子去重
            ops_by_name = defaultdict(list)
            for op_info in ops:
                op_name = op_info['name']
                ops_by_name[op_name].append(op_info)

            filtered_ops = []
            for op_name, op_list in ops_by_name.items():
                if len(op_list) >= 3:
                    # 有3个或更多相同name的op，只保留tid<20的（AIC op）
                    aicCount = 20
                    if (os.environ.get('ENABLE_PLATFORM_A3') == "ON"):
                        aicCount = 24
                    aic_ops = [op for op in op_list if op['op_tid'] < aicCount]
                    if aic_ops:
                        filtered_ops.extend(aic_ops)
                    else:
                        # 如果没有tid<20的，保留所有（容错处理）
                        print("there is some wrong with op process")
                        filtered_ops.extend(op_list)
                else:
                    # 少于3个，保留所有
                    filtered_ops.extend(op_list)

            ops = filtered_ops
            
            if not cbs:
                continue
            
            # 按下发时间排序ops（先下发的先匹配）
            ops.sort(key=lambda x: x['start_time'])
            # 按开始时间排序callbacks
            cbs.sort(key=lambda x: x['ts'])
            
            # 贪心匹配：按完成顺序，为每个op找完成后最近的未使用callback
            used_cbs = set()
            
            for op_info in ops:
                op_end = op_info['end_time']
                
                # 找到该op完成后最近的未使用callback
                best_cb = None
                best_idx = -1
                min_diff = float('inf')
                
                for idx, cb in enumerate(cbs):
                    if idx in used_cbs:
                        continue
                    
                    cb_time = cb['ts']
                    if cb_time >= op_end:
                        diff = cb_time - op_end
                        if diff < min_diff:
                            min_diff = diff
                            best_cb = cb
                            best_idx = idx
                        # 找到第一个就停止（最近的）
                        break
                
                if best_cb:
                    used_cbs.add(best_idx)
                    results.append({
                        'op': op_info['op'],
                        'op_name': op_info['name'],
                        'op_tid': op_info['op_tid'],
                        'op_cat': op_info['cat'],
                        'op_start': op_info['op']['ts'],
                        'op_end': op_end,
                        'aicpu_tid': aicpu_tid,
                        'callback': best_cb,
                        'callback_time': best_cb['ts'],
                        'latency': best_cb['ts'] - op_end
                    })
    
    elif strategy == 'time_order':
        print("Error there is some bug for this strategy")
        exit(1)
        # 旧策略：全局按时间顺序匹配（不考虑tid）
        # 计算每个op的完成时间
        ops_with_end = []
        for op in aic_entries:
            start_time = op['ts']
            ops_with_end.append({
                'op': op,
                'start_time': start_time,
                'name': op.get('name', ''),
                'ts': op['ts']
            })
        
        # 按完成时间排序
        ops_with_end.sort(key=lambda x: x['start_time'])
        
        # 按时间排序callbacks
        sorted_callbacks = sorted(callbacks, key=lambda x: x['ts'])
        
        # 贪心匹配：为每个op找完成后最近的callback
        used_callbacks = set()
        
        for op_info in ops_with_end:
            op_end = op_info['start_time']
            best_callback = None
            min_diff = float('inf')
            best_idx = -1
            
            # 找到op完成后最近的未使用callback
            for idx, cb in enumerate(sorted_callbacks):
                if idx in used_callbacks:
                    continue
                
                cb_time = cb['ts']
                if cb_time >= op_end:
                    diff = cb_time - op_end
                    if diff < min_diff:
                        min_diff = diff
                        best_callback = cb
                        best_idx = idx
                    # 如果找到了一个callback，且下一个callback更远，可以停止
                    break
            
            if best_callback:
                used_callbacks.add(best_idx)
                results.append({
                    'op': op_info['op'],
                    'op_name': op_info['name'],
                    'op_start': op_info['ts'],
                    'op_end': op_end,
                    'callback': best_callback,
                    'callback_time': best_callback['ts'],
                    'latency': best_callback['ts'] - op_end
                })
    
    return results


def analyze_time_range(data: List[Dict], start_time: float, end_time: float, label: str):
    """分析指定时间范围内的数据"""
    
    # 2. 找到aiv或aic的条目
    aic_entries = find_entries_in_range(data, start_time, end_time, 
                                        ['aiv', 'aic'])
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
    
    # 4. 统计目标值
    targets = ['readCond', 'enqueueAIC', 'launchTile']
    print(f"\n{'='*80}")
    print(f"{targets}统计:")
    print(f"{'='*80}")
    
    specific_entries = find_specific_entries(data, start_time, end_time, 
                                             targets)
    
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
    
    # 5. 分析AIC/AIV op完成到callback调用的延迟
    if aic_entries:
        print(f"\n{'='*80}")
        print(f"AIC/AIV Op到Callback延迟分析:")
        print(f"{'='*80}\n")
        
        # 查找callbacks
        callbacks = find_callbacks_in_range(data, start_time, end_time)
        print(f"找到 {len(callbacks)} 个callback条目")
        
        if callbacks:
            # 使用基于tid的匹配策略
            matches = match_ops_with_callbacks(aic_entries, callbacks, 
                                              strategy='tid_based',
                                              aic_per_aicpu=[7, 7, 6])
            
            if matches:
                print(f"成功匹配 {len(matches)} 对 (op <-> callback)\n")
                
                # 按aicpu tid分组统计
                matches_by_aicpu_tid = defaultdict(list)
                for match in matches:
                    matches_by_aicpu_tid[match['aicpu_tid']].append(match)
                
                # 整体统计
                latencies = [m['latency'] for m in matches]
                stats = calculate_statistics(latencies)
                
                print(f"整体延迟统计 (us):")
                print(f"  匹配数量: {stats['count']}")
                print(f"  平均延迟: {stats['mean']:.3f} us")
                print(f"  最小延迟: {stats['min']:.3f} us")
                print(f"  最大延迟: {stats['max']:.3f} us")
                print(f"  中位数: {stats['p50']:.3f} us")
                print(f"  95%值: {stats['p95']:.3f} us")
                print(f"  99%值: {stats['p99']:.3f} us")
                print(f"  标准差: {stats['std']:.3f} us")
                
                # 按aicpu tid分别统计
                print(f"\n按AICPU线程分组统计:")
                print(f"{'-'*80}")
                for aicpu_tid in sorted(matches_by_aicpu_tid.keys()):
                    tid_matches = matches_by_aicpu_tid[aicpu_tid]
                    tid_latencies = [m['latency'] for m in tid_matches]
                    tid_stats = calculate_statistics(tid_latencies)
                    
                    print(f"\nAICPU TID={aicpu_tid}:")
                    print(f"  匹配数量: {tid_stats['count']}")
                    print(f"  平均延迟: {tid_stats['mean']:.3f} us")
                    print(f"  最小延迟: {tid_stats['min']:.3f} us")
                    print(f"  最大延迟: {tid_stats['max']:.3f} us")
                    print(f"  99%值: {tid_stats['p99']:.3f} us")
                
                # 显示详细的匹配信息
                print(f"\n详细匹配信息（按AICPU TID分组）:")
                print(f"{'-'*100}")
                print(f"{'Op类型':<8} {'Op CoreD':<8} {'Op Name':<15} {'Op开始':<15} "
                      f"{'AICPU TID':<10} {'Callback':<15} {'延迟(us)':<10}")
                print(f"{'-'*100}")
                
                for aicpu_tid in sorted(matches_by_aicpu_tid.keys()):
                    tid_matches = matches_by_aicpu_tid[aicpu_tid]
                    print(f"\n--- AICPU TID={aicpu_tid} (共{len(tid_matches)}对) ---")
                    
                    for i, match in enumerate(tid_matches):
                        op_cat = match['op_cat'].replace('_op', '').upper()
                        print(f"{op_cat:<8} {match['op_tid']:<8} {match['op_name']:<15} "
                              f"{match['op_end']:<15.2f} {match['aicpu_tid']:<10} "
                              f"{match['callback_time']:<15.2f} {match['latency']:<10.3f}")
                
            else:
                print("未能匹配任何op和callback对")
                print("提示：请检查callback是否在op完成之后出现，以及tid绑定关系是否正确")
        else:
            print("未找到callback条目")
            print("提示：callback条目的name应包含'callback'或'call_back'关键字")
    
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
