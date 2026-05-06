import json
from statistics import mean, median

# 假设你的数据存储在 data.json 中，或者是已经加载的列表
def process_trace_data(entries):
    # 1. 筛选并提取数据
    # 只抓取 name 以 '0_' 开头的数据，并转换为浮点数/整数
    filtered_data = []
    for entry in entries:
        if isinstance(entry.get('name'), str) and entry['name'].startswith('0_'):
            filtered_data.append({
                'name': entry['name'],
                'ts': float(entry['ts']),
                'dur': float(entry['dur'])
            })

    if not filtered_data:
        print("未找到符合条件(0_*)的条目。")
        return

    # 2. 按照开始执行时间 ts 排序
    filtered_data.sort(key=lambda x: x['ts'])

    # 3. 计算下发时间（当前 ts 与前一个 ts 的差值）
    # 第一条数据的下发时间定义为 0，或者你可以根据需求调整
    print(f"{'Name':<15} | {'Start TS':<15} | {'Duration':<10} | {'Dispatch Gap'}")
    print("-" * 60)
    
    durations = []
    for i in range(len(filtered_data)):
        current = filtered_data[i]
        durations.append(current['dur'])
        
        if i == 0:
            gap = 0.0
        else:
            gap = current['ts'] - filtered_data[i-1]['ts']
        
        print(f"{current['name']:<15} | {current['ts']:<15.2f} | {current['dur']:<10.2f} | {gap:.2f}")

    # 4. 统计 dur 数据
    print("\n" + "="*20 + " DUR 统计数据 " + "="*20)
    print(f"样本总数: {len(durations)}")
    print(f"最大值 (Max): {max(durations):.4f}")
    print(f"最小值 (Min): {min(durations):.4f}")
    print(f"平均值 (Avg): {mean(durations):.4f}")
    print(f"中位数 (Med): {median(durations):.4f}")

# 示例调用
if __name__ == "__main__":
    # 这里放你的 JSON 数据列表
    raw_json_data = [
        {"ph": "X", "cat": "aic_op", "name": "0_94", "pid": "5678", "tid": 11, "ts": 87980427563.3, "dur": 39.36},
        {"ph": "X", "cat": "aic_op", "name": "0_95", "pid": "5678", "tid": 11, "ts": 87980427610.5, "dur": 45.12},
        {"ph": "X", "cat": "aic_op", "name": "0_93", "pid": "5678", "tid": 11, "ts": 87980427500.0, "dur": 30.00}
    ]
    
    process_trace_data(raw_json_data)
