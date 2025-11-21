import os
import json
from pathlib import Path
import pandas as pd

def find_largest_subdirectory(root_dir):
    subdirs = [
        d for d in os.listdir(root_dir)
        if os.path.isdir(os.path.join(root_dir, d))
    ]
    if not subdirs:
        return None  # 没有子目录
    largest_dir_name = max(subdirs)  # 字典序最大
    return os.path.join(root_dir, largest_dir_name)

def find_files_with_prefix(path, prefix, only_files):
    base = Path(path)
    if not base.is_dir():
        raise FileNotFoundError(f"目录不存在: {base}")

    results = []
    for entry in base.iterdir():
        if entry.name.startswith(prefix):
            if only_files and not entry.is_file():
                continue
            results.append(str(entry.resolve()))
    return results

def get_time_data(df, op_start_idx, op_fusion_num, shape_num, tileshape_num, warmup_times, test_times):
    df = df[df["Op Name"].notna()]
    df = df.reset_index(drop=True)
    time_data = []

    for shape_idx in range(shape_num):
        shape_start_row = op_start_idx + shape_idx * (warmup_times + test_times * tileshape_num) * op_fusion_num

        for tileshape_idx in range(tileshape_num):
            tileshape_start_row =  shape_start_row + (warmup_times + tileshape_idx * test_times) * op_fusion_num
            group_time = df.iloc[
                tileshape_start_row : tileshape_start_row + test_times * op_fusion_num : op_fusion_num
            ]["Task Duration(us)"]

            avg_time = group_time.mean()
            time_data.append(avg_time)

    return time_data

def count_combinations(ranges):
    total = 1
    for r in ranges:
        start, end, step = r["range"]
        count = (end - start) // step + 1   # 含端点
        total *= count
    return total

# 寻找重复模式的函数
def find_repeated_pattern(seq):
    n = len(seq)
    # 从可能的模式长度遍历
    for size in range(1, n // 2 + 1):
        pattern = seq[:size]
        # 检查是否全序列由 pattern 重复构成
        if seq == pattern * (n // size):
            return pattern
    return None

def process_data():

    current_dir = os.path.dirname(os.path.abspath(__file__))

    # 计算shape数和tileshape数
    with open(current_dir + "/../kernel.json", "r", encoding="utf-8") as f:
        data = json.load(f)
    shape_num = count_combinations(data["shape"])
    tileshape_num = count_combinations(data["tile_shape"])

    # 从环境变量中获取 warmup_times 和 test_times，默认值为 10 和 3
    warmup_times = int(os.getenv("WARM_UP_TIMES", 10))
    test_times = int(os.getenv("TEST_CYCLE_TIMES", 3))

    # 找到最新的msprof生成的数据目录
    perf_dir = find_largest_subdirectory(current_dir + "/../perf_output/standard_kernel_data")

    # 找到性能数据文件
    perf_file = find_files_with_prefix(perf_dir + "/mindstudio_profiler_output/", "op_summary", False)[0]
    perf_file = pd.read_csv(perf_file)

    # 逐个写入每个op的性能数据
    ops = perf_file["Op Name"].tolist()
    op_fusion = find_repeated_pattern(ops)
    result_file = pd.read_csv(current_dir + "/../perf_output/result.csv")
    for op_idx, op_name in enumerate(op_fusion):

        # 计算性能数据
        time_data = get_time_data(perf_file, op_idx, len(op_fusion), shape_num, tileshape_num, warmup_times, test_times)

        # 写入性能数据
        result_file[f"op{op_idx} time(us) in standard kernel"] = time_data
    
    # 计算total time
    if len(op_fusion) == 1:
        result_file = result_file.rename(columns={"op0 time(us) in standard kernel": "total time(us) standard kernel"})
    else:
        # 1. 识别所有属于 standard kernel 的 op 列
        pattern = " time(us) in standard kernel"
        op_cols = [col for col in result_file.columns if pattern in col]

        # 2. 行求和
        result_file["total time(us) standard kernel"] = result_file[op_cols].sum(axis=1)

    result_file.to_csv(current_dir + "/../perf_output/result.csv", index=False)

if __name__ == '__main__':
    process_data()