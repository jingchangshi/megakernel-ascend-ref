import os
import json
from pathlib import Path
import pandas as pd


def find_latest_subdirectory(root_dir: str):
    root = Path(root_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"目录不存在: {root}")
    subdirs = [p for p in root.iterdir() if p.is_dir()]
    if not subdirs:
        return None
    latest = max(subdirs, key=lambda p: p.stat().st_mtime)
    return str(latest.resolve())


def find_files_with_prefix(path: str, prefix: str, only_files: bool = True):
    base = Path(path)
    if not base.is_dir():
        raise FileNotFoundError(f"目录不存在: {base}")
    results = []
    for entry in base.iterdir():
        if entry.name.startswith(prefix):
            if only_files and not entry.is_file():
                continue
            results.append(entry)
    results.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return [str(p.resolve()) for p in results]


def count_combinations(ranges):
    total = 1
    for r in ranges:
        if r["range_type"] == "list":
            total *= len(r["range"])
        else:
            start, end, step = r["range"]
            count = (end - start) // step + 1
            total *= count
    return total


def compute_op_fusion_num(perf_df_valid: pd.DataFrame,
                          shape_num: int,
                          tileshape_num: int,
                          warmup_times: int,
                          test_times: int) -> int:
    total_runs_per_shape = warmup_times + tileshape_num * test_times
    denom = shape_num * total_runs_per_shape
    L = len(perf_df_valid)

    if denom <= 0:
        raise ValueError("denom <= 0，请检查 shape_num / warmup_times / test_times / tileshape_num")

    if L % denom != 0:
        raise ValueError(
            f"无法整除计算 op_fusion_num：len(df_valid)={L}, denom={denom} "
            f"(shape_num={shape_num}, runs/shape={total_runs_per_shape}).\n"
            "说明：op_summary 可能混入其他profile数据/多次运行，或 warmup/test 参数与实际不一致。"
        )

    op_fusion_num = L // denom
    if op_fusion_num <= 0:
        raise ValueError(f"op_fusion_num 非法：{op_fusion_num}")
    return op_fusion_num


def get_time_data_by_position(perf_df: pd.DataFrame,
                              op_pos: int,
                              op_fusion_num: int,
                              shape_num: int,
                              tileshape_num: int,
                              warmup_times: int,
                              test_times: int):
    df = perf_df[perf_df["Op Name"].notna()].reset_index(drop=True)

    total_runs_per_shape = warmup_times + tileshape_num * test_times
    expected_rows = shape_num * total_runs_per_shape * op_fusion_num
    if len(df) < expected_rows:
        raise ValueError(
            f"op_summary 行数不足：len={len(df)} < expected_rows={expected_rows}。"
        )
    if not (0 <= op_pos < op_fusion_num):
        raise ValueError(f"op_pos 越界：op_pos={op_pos}, op_fusion_num={op_fusion_num}")

    out = []
    for shape_idx in range(shape_num):
        shape_start = shape_idx * total_runs_per_shape * op_fusion_num

        for tile_idx in range(tileshape_num):
            test_run0 = warmup_times + tile_idx * test_times
            rows = [
                shape_start + (test_run0 + t) * op_fusion_num + op_pos
                for t in range(test_times)
            ]
            out.append(df.loc[rows, "Task Duration(us)"].mean())

    return out


def process_data():
    current_dir = Path(__file__).resolve().parent

    with open(current_dir / "../kernel.json", "r", encoding="utf-8") as f:
        data = json.load(f)
    shape_num = count_combinations(data["shape"])
    tileshape_num = count_combinations(data["tile_shape"])

    warmup_times = int(os.getenv("WARM_UP_TIMES", 10))
    test_times = int(os.getenv("TEST_CYCLE_TIMES", 3))

    perf_root = current_dir / "../perf_output/standard_kernel_data"
    perf_dir = find_latest_subdirectory(str(perf_root))
    if perf_dir is None:
        raise FileNotFoundError(f"perf_root 下没有子目录: {perf_root}")

    op_dir = Path(perf_dir) / "mindstudio_profiler_output"
    op_files = find_files_with_prefix(str(op_dir), "op_summary", only_files=True)
    if not op_files:
        raise FileNotFoundError(f"未找到 op_summary 文件: {op_dir}")

    op_summary_path = op_files[0]

    print(f"op summary file: {op_summary_path}")

    perf_df = pd.read_csv(op_summary_path)
    perf_df_valid = perf_df[perf_df["Op Name"].notna()].reset_index(drop=True)

    # 关键：直接用 kernel.json 的 shape_num 计算 op_fusion_num
    op_fusion_num = compute_op_fusion_num(
        perf_df_valid, shape_num, tileshape_num, warmup_times, test_times
    )

    result_path = current_dir / "../perf_output/result.csv"
    result_df = pd.read_csv(result_path)

    for op_pos in range(op_fusion_num):
        time_data = get_time_data_by_position(
            perf_df, op_pos, op_fusion_num,
            shape_num, tileshape_num, warmup_times, test_times
        )
        result_df[f"op_pos_{op_pos} time(us) in standard kernel"] = time_data

    # total time
    suffix = " time(us) in standard kernel"
    op_cols = [c for c in result_df.columns if c.startswith("op_pos_") and c.endswith(suffix)]
    result_df["total time(us) standard kernel"] = result_df[op_cols].sum(axis=1)

    result_df.to_csv(result_path, index=False)
    print(f"[OK] op_summary: {op_summary_path}")
    print(f"[OK] op_fusion_num={op_fusion_num}")
    print(f"[OK] wrote: {result_path}")


if __name__ == "__main__":
    process_data()
