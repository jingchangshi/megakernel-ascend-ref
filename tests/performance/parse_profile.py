#!/usr/bin/env python3
"""
blade/runtime Profile Parser — Phase 2 (TC-S1, TC-S2, TC-S3, TC-A3)

Parses AICPU and AICore profile data files produced by ENABLE_PROFILE builds,
computing statistics for the Phase 2 scheduler and AICore test cases.

Input files (produced by running matmul/examples with ENABLE_PROFILE):
  /tmp/raw_profile_{tid}.data        — AICPU trace events (one file per AICPU thread)
  /tmp/raw_profile_aicore_{tid}.data — AICore per-tile execution metrics

File format (text, one event per line):
  phase cat name pid tid ts dur
  e.g: X aicpu_op loadOwnedCondCachelines 1234 0 12345 678
  e.g: X aic_op 0_0 5678 0 14000 3000

Test cases:
  TC-S1: batched-cond polling decomposition
  TC-S2: doLaunch latency decomposition (writeTask / updateDMB)
  TC-S3: lazy batch efficiency (batch size histogram from lazyTileLaunch events)
  TC-A3: AICore execution latency baseline (P50/P95/P99 per op type)

Usage:
  python3 parse_profile.py [--aicpu-dir=/tmp] [--aicore-dir=/tmp] [--chrome=out.json]
  python3 parse_profile.py --help
"""

import argparse
import os
import sys
import json
import glob
from collections import defaultdict
from dataclasses import dataclass, field
from typing import List, Dict, Optional

from op_name_mapper import load_op_name_maps, resolve_op_name


@dataclass
class TraceEvent:
    phase: str
    cat: str
    name: str
    pid: int
    tid: int
    ts: int      # nanoseconds (relative to rdtsc start)
    dur: int     # nanoseconds
    graph_id: int = 0  # 0 = legacy/unset; 1 = target; 2 = draft (convention)


@dataclass
class EventStats:
    name: str
    count: int = 0
    durations: List[int] = field(default_factory=list)

    def add(self, dur: int) -> None:
        self.count += 1
        self.durations.append(dur)

    def mean(self) -> float:
        return sum(self.durations) / len(self.durations) if self.durations else 0

    def percentile(self, p: float) -> int:
        if not self.durations:
            return 0
        s = sorted(self.durations)
        idx = int(p / 100.0 * len(s))
        if idx >= len(s):
            idx = len(s) - 1
        return s[idx]

    def p50(self) -> int: return self.percentile(50)
    def p95(self) -> int: return self.percentile(95)
    def p99(self) -> int: return self.percentile(99)

    def min_val(self) -> int:
        return min(self.durations) if self.durations else 0

    def max_val(self) -> int:
        return max(self.durations) if self.durations else 0


def parse_trace_file(filepath: str) -> List[TraceEvent]:
    events = []
    if not os.path.exists(filepath):
        return events
    with open(filepath, 'r') as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            if line.startswith("#"):
                continue
            parts = line.split()
            # Accept 7-field (legacy) and 8-field (with graph_id) formats:
            #   7-field:  ph cat name pid tid ts dur
            #   8-field:  ph cat name pid tid ts dur graph_id
            if len(parts) < 7:
                continue
            try:
                graph_id = int(parts[7]) if len(parts) >= 8 else 0
                ev = TraceEvent(
                    phase=parts[0],
                    cat=parts[1],
                    name=parts[2],
                    pid=int(parts[3]),
                    tid=int(parts[4]),
                    ts=int(parts[5]),
                    dur=int(parts[6]),
                    graph_id=graph_id,
                )
                events.append(ev)
            except (ValueError, IndexError):
                sys.stderr.write(f"  WARN: {filepath}:{line_no}: malformed line: {line}\n")
    return events


def load_all_events(aicpu_dir: str, aicore_dir: str) -> tuple:
    aicpu_events = []
    for path in sorted(glob.glob(os.path.join(aicpu_dir, "**", "raw_profile_*.data"), recursive=True)):
        if "aicore" in os.path.basename(path):
            continue
        evs = parse_trace_file(path)
        aicpu_events.extend(evs)
        print(f"  Loaded {len(evs)} events from {path}")

    aicore_events = []
    for path in sorted(glob.glob(os.path.join(aicore_dir, "**", "raw_profile_aicore_*.data"), recursive=True)):
        evs = parse_trace_file(path)
        aicore_events.extend(evs)
        print(f"  Loaded {len(evs)} events from {path}")

    return aicpu_events, aicore_events


# ============================================================================
# TC-S1: checkComplete Latency Decomposition
# Events: loadOwnedCondCachelines, realCheckComplete, checkComplete1/2/3,
#         getTileTask
# Metric: L10 decomposition (per-stage ns breakdown)
# ============================================================================

def tc_s1(aicpu_events: List[TraceEvent]) -> None:
    print("\n=== TC-S1: checkComplete Latency Decomposition ===")
    print("  Design: decompose batched HBM refresh and completion scanning\n")

    ordered_names = [
        "loadOwnedCondCachelines", "realCheckComplete",
        "checkComplete1", "checkComplete2", "checkComplete3", "getTileTask",
    ]
    target_names = set(ordered_names)
    stats: Dict[str, EventStats] = {}

    for ev in aicpu_events:
        if ev.name in target_names:
            if ev.name not in stats:
                stats[ev.name] = EventStats(name=ev.name)
            stats[ev.name].add(ev.dur)

    if not stats:
        print("  [SKIP] No matching events found. Ensure PROFILE_FILTER_LEVEL >= 1")
        return

    print(f"  {'Stage':<20} {'Count':>8} {'Mean(ns)':>10} {'P50(ns)':>10} "
          f"{'P95(ns)':>10} {'P99(ns)':>10} {'Min(ns)':>10} {'Max(ns)':>10}")
    print("  " + "-" * 90)

    for name in ordered_names:
        if name in stats:
            s = stats[name]
            print(f"  {name:<20} {s.count:>8} {int(s.mean()):>10} {s.p50():>10} "
                  f"{s.p95():>10} {s.p99():>10} {s.min_val():>10} {s.max_val():>10}")

    if "loadOwnedCondCachelines" in stats and "realCheckComplete" in stats:
        total_mean = (stats["loadOwnedCondCachelines"].mean() +
                      stats["realCheckComplete"].mean())
        print(f"\n  Total polling-pass mean: {int(total_mean)} ns")
        print(f"  HBM refresh: {stats['loadOwnedCondCachelines'].mean()/total_mean*100:.1f}%")
        print(f"  scan:        {stats['realCheckComplete'].mean()/total_mean*100:.1f}%")

    # Per-tid breakdown (core count scaling)
    per_tid: Dict[int, Dict[str, EventStats]] = defaultdict(
        lambda: defaultdict(lambda: EventStats(name=""))
    )
    for ev in aicpu_events:
        if ev.name in target_names:
            per_tid[ev.tid][ev.name].name = ev.name
            per_tid[ev.tid][ev.name].add(ev.dur)

    print(f"\n  Per-AICPU-thread breakdown ({len(per_tid)} threads):")
    for tid in sorted(per_tid.keys()):
        refresh = per_tid[tid].get("loadOwnedCondCachelines")
        scan = per_tid[tid].get("realCheckComplete")
        if refresh:
            scan_text = f", scan mean={int(scan.mean())} ns" if scan else ""
            print(f"    tid={tid}: HBM refresh mean={int(refresh.mean())} ns{scan_text} "
                  f"(count={refresh.count})")


# ============================================================================
# TC-S2: doLaunch Latency Decomposition
# Events: writeTask, updateDMB
# Metric: L7 decomposition (cache flush vs dsb sy + stnp)
# ============================================================================

def tc_s2(aicpu_events: List[TraceEvent]) -> None:
    print("\n=== TC-S2: doLaunch Latency Decomposition ===")
    print("  Design: decompose L7 into writeTask (dc civac + dsb sy) / updateDMB (doorbell)\n")

    target_names = {"writeTask", "updateDMB", "computeCID", "enqueueAIC", "enqueueAIV"}
    stats: Dict[str, EventStats] = {}

    for ev in aicpu_events:
        if ev.name in target_names:
            if ev.name not in stats:
                stats[ev.name] = EventStats(name=ev.name)
            stats[ev.name].add(ev.dur)

    if not stats:
        print("  [SKIP] No matching events found. Ensure PROFILE_FILTER_LEVEL >= 3")
        return

    print(f"  {'Stage':<20} {'Count':>8} {'Mean(ns)':>10} {'P50(ns)':>10} "
          f"{'P95(ns)':>10} {'P99(ns)':>10} {'Min(ns)':>10} {'Max(ns)':>10}")
    print("  " + "-" * 90)

    for name in ["writeTask", "updateDMB", "computeCID", "enqueueAIC", "enqueueAIV"]:
        if name in stats:
            s = stats[name]
            print(f"  {name:<20} {s.count:>8} {int(s.mean()):>10} {s.p50():>10} "
                  f"{s.p95():>10} {s.p99():>10} {s.min_val():>10} {s.max_val():>10}")

    if "writeTask" in stats and "updateDMB" in stats:
        wt = stats["writeTask"]
        ud = stats["updateDMB"]
        total = wt.mean() + ud.mean()
        print(f"\n  Total doLaunch mean: {int(total)} ns")
        print(f"  writeTask (dc civac):  {wt.mean()/total*100:.1f}% ({int(wt.mean())} ns)")
        print(f"  updateDMB (dsb sy):    {ud.mean()/total*100:.1f}% ({int(ud.mean())} ns)")

        if ud.mean() > wt.mean():
            print("  [PASS] updateDMB (dsb sy) > writeTask (cache flush) as expected")
        else:
            print("  [WARN] writeTask > updateDMB — unexpected, investigate")


# ============================================================================
# TC-S3: Lazy Batch Efficiency
# Parses lazyTileLaunch events and infers batch sizes from event clustering
# Metric: Q2 (batch size distribution histogram)
# ============================================================================

def tc_s3(aicpu_events: List[TraceEvent]) -> None:
    print("\n=== TC-S3: Lazy Batch Efficiency ===")
    print("  Design: batch size distribution from lazyTileLaunch / lazyTileEnque\n")

    # Look for lazyTileLaunch events (LOG_LEVEL_0)
    lazy_events = [ev for ev in aicpu_events if "lazy" in ev.name.lower()]

    if not lazy_events:
        # Fallback: infer batch sizes from doLaunch clustering
        # Consecutive doLaunch events with <100ns gaps form a batch
        doLaunch_events = [ev for ev in aicpu_events if ev.name == "doLaunch"]
        if not doLaunch_events:
            print("  [SKIP] No lazy/doLaunch events found. Ensure ENABLE_PROFILE is set.")
            return

        # Group by tid, then cluster by time gaps
        per_tid: Dict[int, List[TraceEvent]] = defaultdict(list)
        for ev in doLaunch_events:
            per_tid[ev.tid].append(ev)

        all_batch_sizes = []
        for tid in sorted(per_tid.keys()):
            evs = sorted(per_tid[tid], key=lambda e: e.ts)
            batch_size = 1
            for i in range(1, len(evs)):
                gap = evs[i].ts - (evs[i-1].ts + evs[i-1].dur)
                if gap < 1000:  # <1us gap = same batch
                    batch_size += 1
                else:
                    all_batch_sizes.append(batch_size)
                    batch_size = 1
            if batch_size > 1:
                all_batch_sizes.append(batch_size)

        if not all_batch_sizes:
            print("  [SKIP] Could not infer batch sizes from doLaunch events")
            return

        _print_batch_histogram(all_batch_sizes)
        return

    # Direct lazyTileLaunch events available
    per_tid: Dict[int, List[TraceEvent]] = defaultdict(list)
    for ev in lazy_events:
        per_tid[ev.tid].append(ev)

    batch_sizes = []
    for tid in sorted(per_tid.keys()):
        batch_sizes.append(len(per_tid[tid]))

    _print_batch_histogram(batch_sizes)


def _print_batch_histogram(sizes: List[int]) -> None:
    bins = [(0, 1, "0-1"), (2, 4, "2-4"), (5, 9, "5-9"),
            (10, 19, "10-19"), (20, 49, "20-49"), (50, 999999, "50+")]
    print(f"  Total batches: {len(sizes)}")
    print(f"  Mean batch size: {sum(sizes)/len(sizes):.1f}")
    print(f"\n  {'Bin':<10} {'Count':>8} {'%':>8}")
    print("  " + "-" * 30)
    for lo, hi, label in bins:
        count = sum(1 for s in sizes if lo <= s <= hi)
        pct = count / len(sizes) * 100 if sizes else 0
        bar = "#" * int(pct / 2)
        print(f"  {label:<10} {count:>8} {pct:>7.1f}% {bar}")


# ============================================================================
# TC-A3: AICore Execution Latency Baseline
# Parses aic_op / aiv_op events, computes P50/P95/P99 per op type
# Metric: L9 distribution (per-tile execution latency)
# ============================================================================

def tc_a3(aicore_events: List[TraceEvent],
          op_maps: Optional[Dict[str, str]] = None) -> None:
    print("\n=== TC-A3: AICore Execution Latency Baseline ===")
    print("  Design: per-tile execution latency P50/P95/P99 by op type\n")

    if not aicore_events:
        print("  [SKIP] No AICore profile data found. Ensure ENABLE_PROFILE_AICORE is set.")
        return

    if op_maps is None:
        op_maps = {}

    # Group by cat (aic_op vs aiv_op)
    by_cat: Dict[str, EventStats] = {}
    # Group by op (resolved name or opId)
    by_op: Dict[str, EventStats] = {}

    for ev in aicore_events:
        cat = ev.cat
        if cat not in by_cat:
            by_cat[cat] = EventStats(name=cat)
        by_cat[cat].add(ev.dur)

        # Resolve op name or fall back to opId
        resolved_name = resolve_op_name(ev.name, op_maps)
        if "_" in ev.name:
            op_key = resolved_name.rsplit("_", 1)[0]  # strip tileId suffix
        else:
            op_key = resolved_name

        if op_key not in by_op:
            by_op[op_key] = EventStats(name=op_key)
        by_op[op_key].add(ev.dur)

    print(f"  Total AICore events: {len(aicore_events)}")
    print(f"\n  By core type:")
    print(f"  {'Type':<12} {'Count':>8} {'Mean(ns)':>10} {'P50(ns)':>10} "
          f"{'P95(ns)':>10} {'P99(ns)':>10} {'Min(ns)':>10} {'Max(ns)':>10}")
    print("  " + "-" * 80)

    for cat in ["aic_op", "aiv_op"]:
        if cat in by_cat:
            s = by_cat[cat]
            print(f"  {cat:<12} {s.count:>8} {int(s.mean()):>10} {s.p50():>10} "
                  f"{s.p95():>10} {s.p99():>10} {s.min_val():>10} {s.max_val():>10}")

    print(f"\n  By operator:")
    for op_key in sorted(by_op.keys()):
        s = by_op[op_key]
        print(f"  {op_key:<30} {s.count:>8} {int(s.mean()):>10} ns mean, "
              f"P50={s.p50()} P95={s.p95()} P99={s.p99()} ns")

    # Per-core breakdown (by tid=cid)
    by_core: Dict[int, EventStats] = {}
    for ev in aicore_events:
        if ev.tid not in by_core:
            by_core[ev.tid] = EventStats(name=f"core{ev.tid}")
        by_core[ev.tid].add(ev.dur)

    print(f"\n  Per-core ({len(by_core)} cores):")
    for cid in sorted(by_core.keys())[:10]:  # show first 10
        s = by_core[cid]
        print(f"  core{cid:<4} {s.count:>6} tiles, mean={int(s.mean()):>6} ns")
    if len(by_core) > 10:
        print(f"  ... ({len(by_core) - 10} more cores)")

    # U1 utilization estimate
    if "aic_op" in by_cat:
        aic = by_cat["aic_op"]
        total_exec_ns = sum(aic.durations)
        total_span_ns = max(ev.ts + ev.dur for ev in aicore_events) - \
                        min(ev.ts for ev in aicore_events)
        if total_span_ns > 0 and by_core:
            n_cores = len(by_core)
            u1 = total_exec_ns / (total_span_ns * n_cores) * 100
            print(f"\n  U1 (AICore utilization estimate): {u1:.1f}% "
                  f"(exec={total_exec_ns} ns, span={total_span_ns} ns, cores={n_cores})")


# ============================================================================
# Timestamp normalization
# ============================================================================

# Durations >= 1e10 us (~2.78 h) are clearly corrupted — AICore metrics race.
_CORRUPT_DUR_THRESHOLD = 1e10


def normalize_timestamps(events: list) -> tuple:
    """Shift all event timestamps so the trace starts from 0.

    raw_profile timestamps come from two different absolute counters:
      - AICPU events: rdtsc() / 1000  (nanoseconds since boot → microseconds)
      - AICore events: get_sys_cnt() / 50  (50 MHz device counter → microseconds)

    Both are absolute values (~4.3×10¹¹ us on a server with ~48 h uptime),
    so every trace starts at a huge offset instead of 0.  This function:

      1. Removes corrupted events  (ts == 0 or dur <= 0 or dur >= 1e10).
      2. Subtracts the minimum *valid* ts from every remaining trace event.

    Global min_ts is used (not per-clock-domain) so the relative offset
    between AICPU and AICore is preserved — the trace faithfully shows
    when the first AICore event fires relative to the first AICPU event.

    Metadata events (ph == "M") have no ts field and pass through unchanged.

    Returns:
        (normalized_events, removed_count, min_ts_us)
    """
    trace_events = [e for e in events if e.get("ph") == "X"]
    meta_events = [e for e in events if e.get("ph") != "X"]

    valid: list = []
    removed = 0
    for e in trace_events:
        ts = e.get("ts", 0)
        dur = e.get("dur", 0)
        if ts <= 0 or dur <= 0 or dur >= _CORRUPT_DUR_THRESHOLD:
            removed += 1
            continue
        valid.append(e)

    if not valid:
        return events, 0, 0.0

    min_ts = min(e["ts"] for e in valid)
    for e in valid:
        e["ts"] = e["ts"] - min_ts

    return valid + meta_events, removed, min_ts


# ============================================================================
# Chrome Trace JSON output
# ============================================================================

def write_chrome_trace(trace_dir: str, output_path: str,
                       op_maps: Optional[Dict[str, str]] = None) -> None:
    if op_maps is None:
        op_maps = {}

    trace_files = sorted(glob.glob(os.path.join(trace_dir, "**", "mk_profile_*.json"), recursive=True))
    if not trace_files:
        print(f"  [SKIP] No mk_profile_*.json found in {trace_dir}")
        print(f"         Run: python3 tools/profile/to_json.py --data_path={trace_dir}")
        return

    events = []
    for base_json_path in trace_files:
        with open(base_json_path, 'r') as f:
            events.extend(json.load(f))

    aicore_cats = ("AICore","5678","aic_op", "aiv_op")
    mapped = 0
    for ev in events:
        cat = ev.get("cat", "")
        if any(k in cat for k in aicore_cats) and "_" in ev.get("name", ""):
            original = ev["name"]
            ev["name"] = resolve_op_name(original, op_maps)
            if ev["name"] != original:
                mapped += 1

    events, removed, min_ts = normalize_timestamps(events)

    with open(output_path, 'w') as f:
        json.dump(events, f, indent=2)
    print(f"\n  Chrome trace written to {output_path} ({len(events)} events, {mapped} names resolved)")
    print(f"  Sources: {len(trace_files)} file(s) under {trace_dir}")
    if removed > 0 or min_ts > 0:
        print(f"  Timestamps normalized: min_ts={min_ts:.1f} us subtracted, {removed} corrupted events removed")
    print(f"  View at: chrome://tracing")


# ============================================================================
# Main
# ============================================================================

def main() -> int:
    parser = argparse.ArgumentParser(
        description="Parse blade/runtime profile data (TC-S1/S2/S3/A3)")
    parser.add_argument("--aicpu-dir", default="/tmp",
                        help="Directory containing raw_profile_*.data (default: /tmp)")
    parser.add_argument("--aicore-dir", default="/tmp",
                        help="Directory containing raw_profile_aicore_*.data (default: /tmp)")
    parser.add_argument("--map-dir", default="",
                        help="Directory containing op_name_map_*.txt for opId→kernelName resolution "
                             "(default: same as --aicore-dir)")
    parser.add_argument("--trace-dir", default="",
                        help="Directory containing mk_profile_*.json from to_json.py "
                             "(default: same as --aicore-dir)")
    parser.add_argument("--chrome", default="",
                        help="Output Chrome trace JSON to this file")
    parser.add_argument("--test", choices=["s1", "s2", "s3", "a3", "all"],
                        default="all", help="Run specific test case")
    args = parser.parse_args()

    # Determine map directory
    map_dir = args.map_dir if args.map_dir else args.aicore_dir
    trace_dir = args.trace_dir if args.trace_dir else args.aicore_dir

    print("========================================")
    print(" blade/runtime Profile Parser")
    print(" Phase 2: TC-S1/S2/S3/A3")
    print("========================================\n")

    # Load op name mappings for opId→kernelName resolution
    op_maps: Dict[str, str] = {}
    if os.path.isdir(map_dir):
        op_maps = load_op_name_maps(map_dir)
        if op_maps:
            print(f"  Loaded {len(op_maps)} op name mappings\n")
        else:
            print("  (No op_name_map_*.txt files found — op names will be numeric)\n")
    else:
        print(f"  (map-dir '{map_dir}' not found — op names will be numeric)\n")

    aicpu_events, aicore_events = load_all_events(args.aicpu_dir, args.aicore_dir)
    print(f"\n  Total AICPU events: {len(aicpu_events)}")
    print(f"  Total AICore events: {len(aicore_events)}")

    if not aicpu_events and not aicore_events:
        print("\n  [ERROR] No profile data found. Run matmul with ENABLE_PROFILE first:")
        print("    1. Build normally, then run with ENABLE_PROFILE=ON PROFILE_FILTER_LEVEL=3")
        print("    2. Run: MEGA_KERNEL_HOME=... ./build/examples/operators/matmul_exe")
        print("    3. Re-run: python3 parse_profile.py")
        return 1

    run_all = args.test == "all"
    if run_all or args.test == "s1":
        tc_s1(aicpu_events)
    if run_all or args.test == "s2":
        tc_s2(aicpu_events)
    if run_all or args.test == "s3":
        tc_s3(aicpu_events)
    if run_all or args.test == "a3":
        tc_a3(aicore_events, op_maps)

    if args.chrome:
        write_chrome_trace(trace_dir, args.chrome, op_maps)

    print("\n========================================")
    print(" Profile parsing complete")
    print("========================================")
    return 0


if __name__ == "__main__":
    sys.exit(main())
