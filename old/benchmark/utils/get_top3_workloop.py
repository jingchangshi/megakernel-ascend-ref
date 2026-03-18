#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import re
import sys
import pandas as pd


def build_top3(input_csv: str, output_csv: str = "top3_by_max_workloop.csv") -> None:
    df = pd.read_csv(input_csv)

    # 1) 找到所有 workloop 列：形如 "workloop(us) t0" / "workloop(us) t1" ...
    workloop_cols = [
        c for c in df.columns
        if re.fullmatch(r"\s*workloop\(us\)\s+t\d+\s*", str(c))
    ]
    if not workloop_cols:
        raise ValueError("未找到 workloop 列。期望列名类似：'workloop(us) t0'、'workloop(us) t1' ...")

    # 2) 计算每行的 max(workloop t0..tn)
    df["_max_workloop"] = df[workloop_cols].max(axis=1)

    # 3) 对每个 (m,n,k) 取 top3（按 _max_workloop 降序）
    top3 = (
        df.sort_values(["m", "n", "k", "_max_workloop"], ascending=[True, True, True, True])
          .groupby(["m", "n", "k"], as_index=False, sort=False)
          .head(3)
          .copy()
    )

    # 4) 给每个组内的前三名打 rank：1/2/3
    top3["_rank"] = top3.groupby(["m", "n", "k"]).cumcount() + 1

    # 5) 只保留需要的字段，并做 wide pivot
    need = ["m", "n", "k", "l1m", "l1n", "tm", "tn", "_max_workloop", "_rank"]
    missing = [c for c in ["m", "n", "k", "l1m", "l1n", "tm", "tn"] if c not in df.columns]
    if missing:
        raise ValueError(f"缺少必要列：{missing}")

    top3 = top3[need]

    wide = top3.pivot(index=["m", "n", "k"], columns="_rank",
                      values=["l1m", "l1n", "tm", "tn", "_max_workloop"])

    int_cols = [
        c for c in wide.columns
        if any(x in c for x in ["l1m", "l1n", "tm", "tn"])
    ]
    wide[int_cols] = wide[int_cols].astype("Int64") # 确保l1m、l1n、tm、tn是整数

    # 6) 扁平化列名，按 top1/top2/top3 输出
    def col_name(metric: str, rank: int) -> str:
        if metric == "_max_workloop":
            metric = "max workloop(us)"
        return f"top{rank} {metric}"

    wide.columns = [col_name(metric, rank) for (metric, rank) in wide.columns]
    wide = wide.reset_index()

    # 7) 确保列顺序符合你定义的表头
    out_cols = ["m", "n", "k"]
    for r in (1, 2, 3):
        out_cols += [f"top{r} l1m", f"top{r} l1n", f"top{r} tm", f"top{r} tn", f"top{r} max workloop(us)"]
    # 某些 (m,n,k) 可能不足3条，列会存在但值为 NaN；若某列不存在就跳过
    out_cols = [c for c in out_cols if c in wide.columns]
    wide = wide[out_cols]

    wide.to_csv(output_csv, index=False)
    print(f"OK -> {output_csv}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python top3_workloop.py input.csv [output.csv]")
        sys.exit(1)
    inp = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) >= 3 else "top3_by_max_workloop.csv"
    build_top3(inp, out)
