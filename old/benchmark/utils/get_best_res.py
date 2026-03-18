#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
import csv
import sys
from pathlib import Path


def load_key_fields(json_path):
    """
    从 JSON 配置中解析所有参与分组的字段名：
    - shape 里的 name，例如 m, n, k
    """
    with open(json_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    key_fields = []

    for item in cfg.get("shape", []):
        name = item.get("name")
        if name and name not in key_fields:
            key_fields.append(name)

    return key_fields


def main(json_path, csv_in_path, csv_out_path):
    key_fields = load_key_fields(json_path)

    if not key_fields:
        raise ValueError("JSON 中未找到任何 shape/tile_shape 的 name 字段，无法分组。")

    best_rows = {}  # key: tuple(values of key_fields) -> (best_workloop, row_dict)

    with open(csv_in_path, "r", encoding="utf-8") as f_in:
        reader = csv.DictReader(f_in)
        fieldnames = reader.fieldnames

        if fieldnames is None:
            raise ValueError("输入 CSV 没有表头（header）。")

        workloop_col = "workloop(us) t0"
        if workloop_col not in fieldnames:
            raise ValueError(f"CSV 中找不到列: '{workloop_col}'")

        for row in reader:
            # 确保这一行包含所有 key_fields
            if any(field not in row for field in key_fields):
                # 有缺失列，跳过
                continue

            key = tuple(int(row[field]) for field in key_fields)

            # 解析 workloop(us) t0
            try:
                workloop_val = float(row[workloop_col])
            except (ValueError, TypeError):
                # 数值异常，跳过
                continue

            # 保存最小 workloop 的行
            if key not in best_rows or workloop_val < best_rows[key][0]:
                best_rows[key] = (workloop_val, row)

    # 输出新 CSV，只保留最优行
    with open(csv_out_path, "w", encoding="utf-8", newline="") as f_out:
        writer = csv.DictWriter(f_out, fieldnames=fieldnames)
        writer.writeheader()

        # 为便于阅读，按 key 排序输出
        for _, (_, row) in sorted(best_rows.items(), key=lambda x: x[0]):
            writer.writerow(row)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        print(f"用法: {Path(sys.argv[0]).name} kernel.json input.csv output.csv")
        sys.exit(1)

    json_file = sys.argv[1]
    csv_in_file = sys.argv[2]
    csv_out_file = sys.argv[3]

    main(json_file, csv_in_file, csv_out_file)
