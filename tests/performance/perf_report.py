#!/usr/bin/env python3
"""
MegaKernel 性能分析报告生成器

概念定义:
  Launch — 一次 prepare→quitLoop 循环
  Batch  — AI CPU 一次性向 AI Core 分发的一组 tile

性能指标:
  1.1  相邻 launch 间隔 (quitLoop.end → next.prepare.ts)
  2.1  prepare / firstCB / work / quitLoop 延时
  3.1  批内相邻 tile 启动间隔
  3.2 前批末 tile 结束 → 下批首 tile 启动
  3.3 前批首 tile 结束 → 下批首 tile 启动

用法:
  python3 perf_report.py trace.json
  python3 perf_report.py trace.json --format markdown --output report.md
  python3 perf_report.py trace.json --format json
"""

import json
import sys
import os
import argparse
import numpy as np
from bisect import bisect_left
from typing import List, Dict, Optional, Tuple

# ── 常量 ──────────────────────────────────────────────────────────────────

INTER_RUN_GAP = 1e6
CORRUPT_DUR_THRESHOLD = 1e10
MAX_INTRA_BATCH_GAP_US = 10

CONCEPTS = [
    ("Launch", "一次 prepare→quitLoop 循环，对应 AICPU 调度器的一次完整调度周期"),
    ("Batch",
     "AI CPU 一次性向 AI Core 分发的一组 tile。"
     "同一 batch 内相邻 tile 启动间隔 < 10us；"
     "间隔超过 10us 视为新 batch 的开始"),
]

METRICS = [
    ("1.1", "Host CPU", "相邻 launch 间隔",
     "前一个 quitLoop 结束到后一个 prepare 开始的时间间隔"),
    ("2.1", "AI CPU", "prepare / firstCB / work / quitLoop 延时",
     "每个阶段在所有 launch 中的持续时间统计"),
    ("3.1", "AI Core", "批内相邻 tile 启动间隔",
     "同一个 batch 内相邻两个 tile 开始时间戳之差"),
    ("3.2", "AI Core", "前批末 tile 结束 → 下批首 tile 启动",
     "同一 launch 内，前 batch 最后 tile 结束到下 batch 首 tile 开始"),
    ("3.3", "AI Core", "前批首 tile 结束 → 下批首 tile 启动",
     "同一 launch 内，前 batch 第一 tile 结束到下 batch 首 tile 开始"),
]


# ── Trace 加载与过滤 ──────────────────────────────────────────────────────

def load_trace(file_path: str) -> List[Dict]:
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data if isinstance(data, list) else [data]


def filter_valid_events(events: List[Dict]) -> List[Dict]:
    return [e for e in events
            if e.get("ph") == "X"
            and e.get("dur", 0) < CORRUPT_DUR_THRESHOLD
            and e.get("ts", 0) > 0]


def filter_events(events, cat="", name=""):
    return [e for e in events
            if e.get("ph") == "X"
            and (not cat or e.get("cat", "") == cat)
            and (not name or e.get("name", "") == name)]


def filter_aicore_events(events):
    return [e for e in events
            if e.get("ph") == "X"
            and ("aic_op" in e.get("cat", "") or "aiv_op" in e.get("cat", ""))]


def detect_runs(events, gap=INTER_RUN_GAP):
    if not events:
        return []
    sv = sorted(events, key=lambda e: e["ts"])
    runs = [[sv[0]]]
    for i in range(1, len(sv)):
        if sv[i]["ts"] - sv[i - 1]["ts"] > gap:
            runs.append([])
        runs[-1].append(sv[i])
    return runs


def filter_main_run(aicpu_ev, aicore_ev, aicore_valid):
    all_valid = [e for e in aicpu_ev if e.get("ts", 0) > 0] + aicore_valid
    if not all_valid:
        return aicpu_ev, aicore_ev, aicore_valid
    runs = detect_runs(all_valid)
    if len(runs) <= 1:
        return aicpu_ev, aicore_ev, aicore_valid
    main_run = max(runs, key=len)
    t0 = min(e["ts"] for e in main_run)
    t1 = max(e["ts"] + e.get("dur", 0) for e in main_run)
    return (
        [e for e in aicpu_ev if t0 <= e.get("ts", 0) <= t1],
        [e for e in aicore_ev if t0 <= e.get("ts", 0) <= t1],
        [e for e in aicore_valid if t0 <= e.get("ts", 0) <= t1],
    )


# ── 统计 ──────────────────────────────────────────────────────────────────

def stats(values):
    if not values:
        return {"count": 0, "min": 0, "mean": 0, "max": 0}
    arr = np.array(values, dtype=float)
    return {
        "count": len(arr),
        "min": round(float(np.min(arr)), 2),
        "mean": round(float(np.mean(arr)), 2),
        "max": round(float(np.max(arr)), 2),
    }


# ── Launch 与 Batch 解析 ──────────────────────────────────────────────────

def detect_batches(tiles, checkcompletes):
    if not tiles:
        return []

    n = len(tiles)

    if checkcompletes:
        tile_ts = [t["ts"] for t in tiles]
        batch_starts = [0]
        for cc in sorted(checkcompletes, key=lambda e: e["ts"]):
            idx = bisect_left(tile_ts, cc["ts"])
            if 0 < idx < n and idx not in batch_starts:
                batch_starts.append(idx)
        batch_starts.sort()
        batch_starts.append(n)
    else:
        batch_starts = [0]
        for i in range(1, n):
            gap = tiles[i]["ts"] - tiles[i - 1]["ts"]
            if gap > MAX_INTRA_BATCH_GAP_US:
                batch_starts.append(i)
        batch_starts.append(n)

    batches = []
    for i in range(len(batch_starts) - 1):
        batch = tiles[batch_starts[i]:batch_starts[i + 1]]
        if batch:
            batches.append(batch)
    return batches


def parse_launches(aicpu_ev, aicore_valid):
    prepares = sorted(filter_events(aicpu_ev, name="prepare"), key=lambda e: e["ts"])
    quitloops = sorted(filter_events(aicpu_ev, name="quitLoop"), key=lambda e: e["ts"])
    firstcbs = sorted(filter_events(aicpu_ev, name="firstCB"), key=lambda e: e["ts"])
    works = sorted(filter_events(aicpu_ev, name="work"), key=lambda e: e["ts"])
    ccs = sorted(filter_events(aicpu_ev, name="checkComplete"), key=lambda e: e["ts"])

    n = min(len(prepares), len(quitloops))
    launches = []

    for i in range(n):
        p, q = prepares[i], quitloops[i]
        b_start, b_end = p["ts"], q["ts"] + q["dur"]
        tiles = sorted(
            [e for e in aicore_valid if b_start <= e["ts"] < b_end],
            key=lambda e: e["ts"])
        launch_ccs = [cc for cc in ccs if b_start <= cc["ts"] < b_end]
        batches = detect_batches(tiles, launch_ccs)

        launches.append({
            "index": i,
            "prepare": p,
            "quitLoop": q,
            "firstCB": firstcbs[i] if i < len(firstcbs) else None,
            "work": works[i] if i < len(works) else None,
            "tiles": tiles,
            "batches": batches,
        })

    return launches


# ── 指标收集 ──────────────────────────────────────────────────────────────

def _op_count(tiles):
    ops = set()
    for t in tiles:
        name = t.get("name", "")
        if "_" in name:
            ops.add(name.rsplit("_", 1)[0])
        else:
            ops.add(name)
    return len(ops)


def collect_host_gaps(launches):
    gaps = []
    for i in range(1, len(launches)):
        prev_q = launches[i - 1]["quitLoop"]
        curr_p = launches[i]["prepare"]
        g = curr_p["ts"] - (prev_q["ts"] + prev_q["dur"])
        curr = launches[i]
        gaps.append((g, len(curr["tiles"]), _op_count(curr["tiles"])))
    return {
        "stats": stats([g for g, _, _ in gaps]),
        "per_gap": [
            {"from": i - 1, "to": i, "gap_us": round(g, 1),
             "next_tiles": t, "next_ops": o}
            for i, (g, t, o) in enumerate(gaps, 1)
        ],
    }


def collect_phase_stats(launches):
    phases = {}
    for name in ["prepare", "firstCB", "work", "quitLoop"]:
        durs = [l[name]["dur"] for l in launches if l.get(name)]
        phases[name] = stats(durs)
    return phases


def collect_batch_metrics(launches):
    all_intra = []
    all_last_end = []
    all_first_end = []
    per_launch = []

    for li, launch in enumerate(launches):
        batches = launch["batches"]
        l_intra, l_last, l_first = [], [], []

        for batch in batches:
            for j in range(1, len(batch)):
                g = batch[j]["ts"] - batch[j - 1]["ts"]
                if 0 < g < MAX_INTRA_BATCH_GAP_US:
                    l_intra.append(g)

        for bi in range(1, len(batches)):
            prev, curr = batches[bi - 1], batches[bi]
            first_start = curr[0]["ts"]

            last_end = prev[-1]["ts"] + prev[-1].get("dur", 0)
            g = first_start - last_end
            if g > 0:
                l_last.append(g)

            first_end = prev[0]["ts"] + prev[0].get("dur", 0)
            g2 = first_start - first_end
            if g2 > 0:
                l_first.append(g2)

        all_intra.extend(l_intra)
        all_last_end.extend(l_last)
        all_first_end.extend(l_first)

        per_launch.append({
            "launch_index": li,
            "batch_count": len(batches),
            "batch_sizes": [len(b) for b in batches],
            "tile_count": len(launch["tiles"]),
            "intra_batch": stats(l_intra),
            "inter_batch_last_end": stats(l_last),
            "inter_batch_first_end": stats(l_first),
        })

    return {
        "intra_batch_tile_gaps": stats(all_intra),
        "inter_batch_last_end_gaps": stats(all_last_end),
        "inter_batch_first_end_gaps": stats(all_first_end),
        "per_launch": per_launch,
    }


def collect_report(file_path):
    events = load_trace(file_path)
    aicpu_ev = filter_events(events, cat="aicpu_op")
    aicore_ev = filter_aicore_events(events)
    aicore_valid = filter_valid_events(aicore_ev)

    all_x = [e for e in events if e.get("ph") == "X"]
    valid = filter_valid_events(all_x)
    corrupted = len(all_x) - len(valid)

    aicpu_ev, aicore_ev, aicore_valid = filter_main_run(aicpu_ev, aicore_ev, aicore_valid)
    launches = parse_launches(aicpu_ev, aicore_valid)

    total_batches = sum(len(l["batches"]) for l in launches)
    total_tiles = sum(len(l["tiles"]) for l in launches)

    return {
        "meta": {
            "source": file_path,
            "total_events": len(all_x),
            "valid_events": len(valid),
            "corrupted_events": corrupted,
            "main_run_aicpu": len(aicpu_ev),
            "main_run_aicore": len(aicore_valid),
            "launch_count": len(launches),
            "batch_count": total_batches,
            "tile_count": total_tiles,
        },
        "host_gaps": collect_host_gaps(launches),
        "phase_stats": collect_phase_stats(launches),
        "batch_metrics": collect_batch_metrics(launches),
    }


# ── TXT 渲染 ──────────────────────────────────────────────────────────────

def _s(st):
    if st["count"] == 0:
        return "—"
    return f"min={st['min']:.2f}  mean={st['mean']:.2f}  max={st['max']:.2f} us  (n={st['count']})"


def render_txt(r):
    L = []
    w = L.append
    m = r["meta"]

    w("=" * 80)
    w(" MegaKernel 性能分析报告")
    w("=" * 80)

    w("\n概念定义:")
    for name, desc in CONCEPTS:
        w(f"  {name}: {desc}")

    w("\n性能指标:")
    for num, domain, title, desc in METRICS:
        w(f"  {num} [{domain}] {title}")
        w(f"      {desc}")
        w(f"      统计: min / mean / max (us)")

    w("")
    w("=" * 80)
    w(f" 数据源:        {m['source']}")
    w(f" 事件总数:      {m['total_events']}  (有效 {m['valid_events']}, 损坏 {m['corrupted_events']})")
    w(f" Main run:      AICPU {m['main_run_aicpu']} events, AICore {m['main_run_aicore']} events")
    w(f" Launch 数:     {m['launch_count']}")
    w(f" Batch 数:      {m['batch_count']}")
    w(f" Tile 数:       {m['tile_count']}")
    w("=" * 80)

    # ── 1. Host CPU ──
    w("\n─── 1. 面向 Host CPU ───────────────────────────────────────────────\n")
    hg = r["host_gaps"]
    w("  1.1 相邻 launch 间隔 (quitLoop.end → next.prepare.ts)")
    w("  " + "─" * 60)
    w(f"  {_s(hg['stats'])}")
    if hg["per_gap"]:
        w(f"\n  {'from→to':<12} {'gap (us)':>12} {'ops':>5} {'tiles':>6}")
        w("  " + "─" * 40)
        for g in hg["per_gap"]:
            w(f"  L{g['from']}→L{g['to']:<9} {g['gap_us']:>12.1f} {g['next_ops']:>5} {g['next_tiles']:>6}")

    # ── 2. AI CPU ──
    w("\n─── 2. 面向 AI CPU ─────────────────────────────────────────────────\n")
    ps = r["phase_stats"]
    w("  2.1 prepare / firstCB / work / quitLoop 延时")
    w("  " + "─" * 60)
    w(f"  {'Phase':<12} {'min(us)':>10} {'mean(us)':>10} {'max(us)':>10} {'count':>6}")
    w("  " + "─" * 50)
    for name in ["prepare", "firstCB", "work", "quitLoop"]:
        s = ps.get(name, {"count": 0, "min": 0, "mean": 0, "max": 0})
        w(f"  {name:<12} {s['min']:>10.2f} {s['mean']:>10.2f} {s['max']:>10.2f} {s['count']:>6}")

    # ── 3. AI Core ──
    w("\n─── 3. 面向 AI Core ────────────────────────────────────────────────\n")
    bm = r["batch_metrics"]

    w("  3.1 批内相邻 tile 启动间隔")
    w("  " + "─" * 60)
    w(f"  {_s(bm['intra_batch_tile_gaps'])}")

    w("\n  3.2 前批末 tile 结束 → 下批首 tile 启动 (同 launch 内)")
    w("  " + "─" * 60)
    w(f"  {_s(bm['inter_batch_last_end_gaps'])}")

    w("\n  3.3 前批首 tile 结束 → 下批首 tile 启动 (同 launch 内)")
    w("  " + "─" * 60)
    w(f"  {_s(bm['inter_batch_first_end_gaps'])}")

    # Per-launch detail
    w("\n  Per-Launch 明细:")
    w(f"  {'Launch':>6} {'batches':>8} {'tiles':>6} {'batch_sizes':<25} "
      f"{'3.1 mean':>10} {'3.2 mean':>11} {'3.3 mean':>11}")
    w("  " + "─" * 85)
    for pl in bm["per_launch"]:
        w(f"  {pl['launch_index']:>6} {pl['batch_count']:>8} {pl['tile_count']:>6} "
          f"{str(pl['batch_sizes']):<25} "
          f"{pl['intra_batch']['mean']:>10.2f} "
          f"{pl['inter_batch_last_end']['mean']:>11.2f} "
          f"{pl['inter_batch_first_end']['mean']:>11.2f}")

    w("\n" + "=" * 80)
    w(" 报告结束")
    w("=" * 80)
    return "\n".join(L)


# ── Markdown 渲染 ─────────────────────────────────────────────────────────

def render_markdown(r):
    L = []
    w = L.append
    m = r["meta"]

    w("# MegaKernel 性能分析报告\n")

    w("## 概念定义\n")
    w("| 概念 | 定义 |")
    w("|---|---|")
    for name, desc in CONCEPTS:
        w(f"| **{name}** | {desc} |")
    w("")

    w("## 性能指标\n")
    w("| 编号 | 领域 | 指标 | 说明 |")
    w("|---|---|---|---|")
    for num, domain, title, desc in METRICS:
        w(f"| {num} | {domain} | {title} | {desc} |")
    w("")

    w("## 数据概览\n")
    w("| 项目 | 值 |")
    w("|---|---|")
    w(f"| 数据源 | `{m['source']}` |")
    w(f"| 事件总数 | {m['total_events']} (有效 {m['valid_events']}, 损坏 {m['corrupted_events']}) |")
    w(f"| Main run | AICPU {m['main_run_aicpu']}, AICore {m['main_run_aicore']} |")
    w(f"| Launch 数 | {m['launch_count']} |")
    w(f"| Batch 数 | {m['batch_count']} |")
    w(f"| Tile 数 | {m['tile_count']} |")
    w("")

    # 1. Host CPU
    hg = r["host_gaps"]
    w("## 1. 面向 Host CPU\n")
    w("### 1.1 相邻 launch 间隔\n")
    s = hg["stats"]
    if s["count"] > 0:
        w(f"| min (us) | mean (us) | max (us) | count |")
        w("|---|---|---|---|")
        w(f"| {s['min']} | {s['mean']} | {s['max']} | {s['count']} |")
        w("")
        w("| from → to | gap (us) | ops | tiles |")
        w("|---|---|---|---|")
        for g in hg["per_gap"]:
            w(f"| L{g['from']} → L{g['to']} | {g['gap_us']} | {g['next_ops']} | {g['next_tiles']} |")
        w("")
        unique_ops = set(g["next_ops"] for g in hg["per_gap"])
        if len(unique_ops) > 4:
            gap_vals = [g["gap_us"] for g in hg["per_gap"]]
            x_labels = "[" + ", ".join(f'"{g["next_ops"]}"' for g in hg["per_gap"]) + "]"
            y_max = int(max(gap_vals) * 1.15) if gap_vals else 100
            w("```mermaid")
            w("xychart-beta")
            w('    title "相邻 launch 间隔 (x=ops, y=gap us)"')
            w(f"    x-axis {x_labels}")
            w(f'    y-axis "gap (us)" 0 --> {y_max}')
            w(f"    line {gap_vals}")
            w("```")
            w("")
    else:
        w("仅 1 个 launch，无相邻间隔。")
    w("")

    # 2. AI CPU
    ps = r["phase_stats"]
    w("## 2. 面向 AI CPU\n")
    w("### 2.1 prepare / firstCB / work / quitLoop 延时\n")
    w("| Phase | min (us) | mean (us) | max (us) | count |")
    w("|---|---|---|---|---|")
    for name in ["prepare", "firstCB", "work", "quitLoop"]:
        s = ps.get(name, {"count": 0, "min": 0, "mean": 0, "max": 0})
        w(f"| {name} | {s['min']} | {s['mean']} | {s['max']} | {s['count']} |")
    w("")

    # 3. AI Core
    bm = r["batch_metrics"]
    w("## 3. 面向 AI Core\n")

    w("### 3.1 批内相邻 tile 启动间隔\n")
    s = bm["intra_batch_tile_gaps"]
    if s["count"] > 0:
        w("| min (us) | mean (us) | max (us) | count |")
        w("|---|---|---|---|")
        w(f"| {s['min']} | {s['mean']} | {s['max']} | {s['count']} |")
    else:
        w("无有效数据。")
    w("")

    w("### 3.2 前批末 tile 结束 → 下批首 tile 启动\n")
    s = bm["inter_batch_last_end_gaps"]
    if s["count"] > 0:
        w("| min (us) | mean (us) | max (us) | count |")
        w("|---|---|---|---|")
        w(f"| {s['min']} | {s['mean']} | {s['max']} | {s['count']} |")
    else:
        w("无有效数据（每 launch 仅 1 个 batch）。")
    w("")

    w("### 3.3 前批首 tile 结束 → 下批首 tile 启动\n")
    s = bm["inter_batch_first_end_gaps"]
    if s["count"] > 0:
        w("| min (us) | mean (us) | max (us) | count |")
        w("|---|---|---|---|")
        w(f"| {s['min']} | {s['mean']} | {s['max']} | {s['count']} |")
    else:
        w("无有效数据（每 launch 仅 1 个 batch）。")
    w("")

    w("### Per-Launch 明细\n")
    w("| Launch | batches | tiles | batch_sizes | 3.1 mean | 3.2 mean | 3.3 mean |")
    w("|---|---|---|---|---|---|---|")
    for pl in bm["per_launch"]:
        w(f"| {pl['launch_index']} | {pl['batch_count']} | {pl['tile_count']} | "
          f"{pl['batch_sizes']} | {pl['intra_batch']['mean']} | "
          f"{pl['inter_batch_last_end']['mean']} | "
          f"{pl['inter_batch_first_end']['mean']} |")
    w("")

    return "\n".join(L)


# ── JSON 渲染 ─────────────────────────────────────────────────────────────

def render_json(r):
    return json.dumps(r, indent=2, ensure_ascii=False)


# ── 主函数 ─────────────────────────────────────────────────────────────────

RENDERERS = {"txt": render_txt, "markdown": render_markdown, "json": render_json}


def main():
    parser = argparse.ArgumentParser(description="MegaKernel 性能分析报告生成器")
    parser.add_argument("trace_json", help="trace JSON 文件路径")
    parser.add_argument("--format", choices=["txt", "markdown", "json"],
                        default="txt", help="输出格式 (默认: txt)")
    parser.add_argument("--output", default="", help="输出到文件 (默认: stdout)")
    args = parser.parse_args()

    if not os.path.exists(args.trace_json):
        print(f"错误: 文件不存在: {args.trace_json}")
        sys.exit(1)

    report = collect_report(args.trace_json)
    output = RENDERERS[args.format](report)

    if args.output:
        with open(args.output, 'w', encoding='utf-8') as f:
            f.write(output)
        print(f"报告已保存到: {args.output}")
    else:
        print(output)


if __name__ == "__main__":
    main()
