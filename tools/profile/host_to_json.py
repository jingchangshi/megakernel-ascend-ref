#
# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
#

"""
Host-side profile data parser.

Converts raw host profiling data (/tmp/raw_host_profile_{pid}.data) generated
by host_prof.h into Chrome Trace Event Format JSON, viewable in MindStudio /
Perfetto / chrome://tracing.

Each running megakernel instance dumps to its own PID-suffixed file to avoid
collision; this parser globs raw_host_profile*.data and merges all files into
a single JSON trace.

The raw format is identical to the device-side aicpu_prof format:
    phase cat name pid tid ts dur
e.g.
    X host_op aclrtGetDevice 9999 12 87980427563000 2345

Time fields (ts, dur) are in nanoseconds (from rdtsc_elapsed_ns) and are
converted to microseconds (÷1000) in the JSON output.

Usage:
    python3 host_to_json.py --data_path /tmp
    python3 host_to_json.py --data_path /tmp --analyze

With --analyze, also prints a hierarchical level-based summary of event
durations (count, mean, p50, p95, p99, max) grouped by event name.
"""

import argparse
import json
import os
import copy
from collections import defaultdict
from datetime import datetime
from pathlib import Path


# ------------------------------------------------------------------------- #
# Constants                                                                  #
# ------------------------------------------------------------------------- #

HEADERS       = ["ph", "cat", "name", "pid", "tid", "ts", "dur"]
NS_TO_US      = 1000
HOST_PID      = 9999          # must match HOST_PROF_PID in host_prof.h
HOST_CAT      = "host_op"     # must match cat in host_prof.h
LAUNCH_EVENT  = "aclrtLaunchMega"  # event name used as alignment anchor


# ------------------------------------------------------------------------- #
# Converter                                                                   #
# ------------------------------------------------------------------------- #

class HostProfConverter:
    """Convert raw host profile data → Trace Event Format JSON."""

    def __init__(self, data_dir):
        self._data_dir = data_dir
        now = datetime.now().strftime("%Y%m%d_%H%M%S")
        self._json_filename = os.path.join(data_dir, f"mk_host_profile_{now}.json")

    @staticmethod
    def _load_device_json(data_dir):
        """Load device-side mk_profile_*.json if present; return events list or []."""
        path = Path(data_dir)
        device_files = sorted(path.glob("mk_profile_*.json"))
        if not device_files:
            return []
        # Pick the most recent one
        fname = device_files[-1]
        with open(fname.absolute(), "r", encoding="utf-8") as f:
            device_events = json.load(f)
        print(f"  Loaded {len(device_events)} device event(s) from {fname.name}")
        return device_events

    # Device PIDs (must match to_json.py / aicpu_manager.cpp)
    AICPU_PID  = 1234   # AICPU events: rdtsc() / cntvct_el0, epoch = device boot
    AICORE_PID = 5678   # AICore events: get_sys_cnt(), epoch = kernel launch

    @staticmethod
    def _align_device_time(device_events, host_launch_ts):
        """Shift AICPU and AICore trace-event timestamps INDEPENDENTLY so each
        timeline's earliest event aligns with the host launch timestamp.

        Why per-PID alignment is required:
          - AICPU  uses rdtsc() (cntvct_el0)  → epoch = device boot, can be
            hundreds of hours ahead of host → ts ~ 1e12 µs.
          - AICore uses get_sys_cnt()         → epoch = AICore kernel launch,
            typically just seconds before the first tile runs → ts ~ 1e3 µs.
          - Host   uses rdtsc() on host CPU   → epoch = host boot.

        A single global shift (based on min over all device events) would
        anchor AICore correctly but leave AICPU at ~1e12 µs; the trace viewer
        then auto-scales the timeline to span [host ~800 µs, AICPU ~1e12 µs],
        compressing host events to a single invisible pixel.

        Per-PID alignment gives each device source its own shift::

            shift_pid = host_launch_ts - min_ts(pid)
            for e in events with that pid: e.ts += shift_pid

        Both device timelines end up anchored at host_launch_ts, so all three
        (Host / AICPU / AICore) are visible in the same view.

        Metadata (ph == 'M') / sort_index entries are left untouched.
        """
        # Group trace events by pid (skip metadata)
        by_pid = {HostProfConverter.AICPU_PID: [],
                  HostProfConverter.AICORE_PID: []}
        for e in device_events:
            if e.get("ph") == "M":
                continue
            pid = e.get("pid")
            if pid not in by_pid:
                by_pid[pid] = []
            by_pid[pid].append(e)

        total_shifted = 0
        for pid, evts in by_pid.items():
            if not evts:
                continue
            min_ts = min(e["ts"] for e in evts)
            shift = host_launch_ts - min_ts
            if abs(shift) < 1.0:
                label = "AICPU" if pid == HostProfConverter.AICPU_PID else "AICore"
                print(f"  {label} (pid={pid}): already aligned, min_ts={min_ts:.0f} us")
                continue
            for e in evts:
                e["ts"] += shift
                total_shifted += 1
            label = "AICPU" if pid == HostProfConverter.AICPU_PID else "AICore"
            print(f"  {label} (pid={pid}): min_ts={min_ts:.0f} us, "
                  f"shift={shift:.0f} us, shifted {len(evts)} event(s)")

        return device_events

    @staticmethod
    def _find_launch_ts(host_events):
        """Return the latest host ``aclrtLaunchMega`` start timestamp (µs)."""
        launch_ts = None
        for e in host_events:
            if e.get("ph") == "X" and e.get("name") == LAUNCH_EVENT:
                ts = e["ts"]
                if launch_ts is None or ts > launch_ts:
                    launch_ts = ts
        return launch_ts

    @staticmethod
    def _merge_events(host_events, device_events, launch_ts=None):
        """Merge host + device events, deduplicating metadata entries
        and aligning the device timeline to host time.

        Parameters
        ----------
        host_events : list[dict]
        device_events : list[dict]
        launch_ts : float or None
            Host launch timestamp (µs) for device alignment.  When *None*
            the function tries to auto-detect it from host events.
        """
        # --- Align device timeline to host -------------------------------- #
        if launch_ts is None:
            launch_ts = HostProfConverter._find_launch_ts(host_events)
        if launch_ts is not None:
            device_events = HostProfConverter._align_device_time(
                device_events, launch_ts)
        else:
            print("  WARNING: no host aclrtLaunchMega event found, "
                  "device timeline will NOT be aligned.")

        # --- Deduplicate metadata ----------------------------------------- #
        host_meta_keys = set()
        for e in host_events:
            if e.get("ph") == "M":
                key = (e.get("name", ""), e.get("pid"), e.get("tid"))
                host_meta_keys.add(key)

        merged = list(host_events)  # mutable copy
        dup_meta = 0
        for e in device_events:
            if e.get("ph") == "M":
                key = (e.get("name", ""), e.get("pid"), e.get("tid"))
                if key in host_meta_keys:
                    dup_meta += 1
                    continue
                merged.append(e)
            else:
                merged.append(e)

        if dup_meta:
            print(f"  Deduplicated {dup_meta} metadata entr(ies)")
        return merged

    def convert_to_json(self, merge_device=False):
        """Parse raw_host_profile*.data files and emit a single JSON file.

        If merge_device is True, also loads the device-side mk_profile_*.json
        and merges both into a combined file.
        """
        path = Path(self._data_dir)
        data_file_list = sorted(path.glob("raw_host_profile*.data"))
        if not data_file_list:
            print("No raw data file found matching raw_host_profile*.data")
            return None

        events = []
        cpu_ids = set()
        for filename in data_file_list:
            with open(filename.absolute(), "r", encoding="utf-8-sig") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    parts = line.split()
                    # Accept 7-field (legacy) and 8-field (with graph_id)
                    if len(parts) < 7:
                        continue
                    kvs = dict(zip(HEADERS, parts[:7]))
                    kvs["ts"]  = int(kvs["ts"])  / NS_TO_US
                    kvs["dur"] = int(kvs["dur"]) / NS_TO_US
                    kvs["tid"] = int(kvs["tid"])
                    # Attach graph_id if present (8th field, Plan C)
                    if len(parts) >= 8:
                        try:
                            kvs["graph_id"] = int(parts[7])
                        except ValueError:
                            pass
                    cpu_ids.add(kvs["tid"])
                    events.append(kvs)

        # --- Trace Event Format metadata entries --------------------------- #
        events.append({
            "name": "process_name",
            "pid": HOST_PID,
            "tid": 0,
            "ph": "M",
            "args": {"name": "Host"}
        })
        base_sort = {
            "name": "thread_sort_index",
            "ph": "M",
            "pid": HOST_PID,
            "tid": 0,
            "args": {"sort_index": 0}
        }
        for tid in sorted(cpu_ids):
            entry = copy.deepcopy(base_sort)
            entry["tid"] = tid
            entry["args"]["sort_index"] = tid
            events.append(entry)

        # --- Optional: merge with device-side events ---------------------- #
        device_events = []
        if merge_device:
            device_events = self._load_device_json(self._data_dir)
            if device_events:
                launch_ts = self._find_launch_ts(events)
                events = self._merge_events(events, device_events,
                                            launch_ts=launch_ts)
                out_name = os.path.join(
                    self._data_dir,
                    f"mk_combined_profile_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
                )
            else:
                out_name = self._json_filename
                print("  WARNING: --merge requested but no mk_profile_*.json found, "
                      "outputting host-only file.")
        else:
            out_name = self._json_filename

        with open(out_name, "w", encoding="utf-8") as f:
            json.dump(events, f, ensure_ascii=False, indent=2)

        print(f"Parsed {len(events) - len(cpu_ids) - 1} host event(s) from "
              f"{len(data_file_list)} file(s), CPUs={sorted(cpu_ids)}")
        if device_events:
            total_events = len(events)
            print(f"Merged: {total_events} total event(s) "
                  f"(host + {len(device_events)} device)")
        print(f"Generated: {out_name}")
        return events


# ------------------------------------------------------------------------- #
# Analyzer                                                                    #
# ------------------------------------------------------------------------- #

def _percentile(sorted_vals, p):
    """Linear-interpolation percentile (matches numpy behavior)."""
    if not sorted_vals:
        return 0.0
    n = len(sorted_vals)
    if n == 1:
        return sorted_vals[0]
    k = (n - 1) * (p / 100.0)
    lo = int(k)
    hi = min(lo + 1, n - 1)
    frac = k - lo
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * frac


def _stats(durations):
    """Return a stats dict for a list of durations (in us)."""
    if not durations:
        return {"count": 0, "total": 0, "mean": 0, "p50": 0, "p95": 0,
                "p99": 0, "max": 0, "min": 0}
    sv = sorted(durations)
    return {
        "count": len(sv),
        "total": sum(sv),
        "mean":  sum(sv) / len(sv),
        "p50":   _percentile(sv, 50),
        "p95":   _percentile(sv, 95),
        "p99":   _percentile(sv, 99),
        "max":   sv[-1],
        "min":   sv[0],
    }


# Known event-name → hierarchy-level mapping.
# MUST be kept in sync with HOST_PROF_BEGIN_L/END_L call sites in megakernel.cpp.
# If an event name is not found here, analyze() prints a warning and defaults
# to level 0 so drift is immediately visible.
EVENT_LEVEL_MAP = {
    # Level 0 — outermost scope
    "aclrtLaunchMega":                               0,
    # Level 1 — aclrtLaunchMega top-level stages
    "aclrtGetDevice":                                1,
    "mega_init_device":                              1,
    "mega_init_ctx":                                 1,
    "mega_launch_aicore":                            1,
    "mega_launch_aicpu":                             1,
    "mega_launch_post_event_sync":                   1,
    "mega_launch_post_clear_scoreboard":             1,
    # Level 2 — mega_init_ctx / mega_launch_* sub-stages
    "mega_init_ctx_refreshCtx":                       2,
    "mega_init_ctx_setup_cb_data":                    2,
    "mega_init_ctx_setup_or_update_ctx":              2,
    "mega_init_ctx_load_and_launch_callback":         2,
    "mega_launch_aicpu_prepare":                      2,
    "mega_launch_aicore_prepare":                     2,
    # Level 3 - load_and_launch_callback / mega_launch_aicpu_prepare
    "mega_init_ctx_load_and_launch_prepare":          3,
    "dav3510_dlsym_halResMap":                        3,
    "dav3510_halResMap_loop":                         3,
}


def analyze(events):
    """Print a hierarchical level-based summary of host profile events."""
    # Filter to actual trace events (skip metadata "M" entries)
    trace_events = [e for e in events
                    if isinstance(e, dict) and e.get("ph") == "X"
                    and e.get("cat") in (HOST_CAT, HOST_CAT)]

    if not trace_events:
        print("No host trace events found to analyze.")
        return

    # Group by event name
    by_name = defaultdict(list)
    for e in trace_events:
        by_name[e["name"]].append(e["dur"])

    # Group names by level
    by_level = defaultdict(list)
    unknown_names = []
    for name, durs in by_name.items():
        level = EVENT_LEVEL_MAP.get(name)
        if level is None:
            unknown_names.append(name)
            level = 0
        by_level[level].append((name, durs))

    if unknown_names:
        print(f"WARNING: {len(unknown_names)} event name(s) not in EVENT_LEVEL_MAP, "
              f"defaulting to level 0. Update the map in host_to_json.py:")
        for n in sorted(unknown_names):
            print(f"  -> {n}")

    print("=" * 80)
    print("Host Profile Analysis (durations in microseconds)")
    print("=" * 80)

    for level in sorted(by_level.keys()):
        print(f"\n--- Level {level} ---")
        names = by_level[level]
        # Sort by total time descending (biggest cost first)
        names.sort(key=lambda x: sum(x[1]), reverse=True)
        print(f"{'Event':<36} {'Count':>6} {'Total':>12} {'Mean':>10} "
              f"{'P50':>10} {'P95':>10} {'P99':>10} {'Max':>10}")
        print("-" * 116)
        for name, durs in names:
            s = _stats(durs)
            print(f"{name:<36} {s['count']:>6} {s['total']:>12.2f} "
                  f"{s['mean']:>10.2f} {s['p50']:>10.2f} {s['p95']:>10.2f} "
                  f"{s['p99']:>10.2f} {s['max']:>10.2f}")

    # Overall totals
    all_durs = [e["dur"] for e in trace_events]
    print(f"\n{'=' * 80}")
    print(f"Total: {len(all_durs)} events, "
          f"sum={sum(all_durs):.2f} us, "
          f"mean={sum(all_durs)/len(all_durs):.2f} us")

    # Per-CPU breakdown
    by_cpu = defaultdict(list)
    for e in trace_events:
        by_cpu[e["tid"]].append(e["dur"])
    if len(by_cpu) > 1:
        print(f"\nPer-CPU breakdown:")
        print(f"{'CPU':>6} {'Count':>8} {'Total(us)':>12} {'Mean(us)':>10}")
        print("-" * 40)
        for cpu in sorted(by_cpu.keys()):
            durs = by_cpu[cpu]
            print(f"{cpu:>6} {len(durs):>8} {sum(durs):>12.2f} "
                  f"{sum(durs)/len(durs):>10.2f}")


# ------------------------------------------------------------------------- #
# CLI                                                                         #
# ------------------------------------------------------------------------- #

def main():
    parser = argparse.ArgumentParser(
        description="Convert host-side raw profile data to Trace Event Format JSON")
    parser.add_argument("--data_path", default="./", type=str,
                        help="Directory containing raw_host_profile*.data files")
    parser.add_argument("--analyze", action="store_true",
                        help="Also print a hierarchical level-based summary")
    parser.add_argument("--merge", action="store_true",
                        help="Merge with device-side mk_profile_*.json into a combined JSON")
    args = parser.parse_args()

    if not os.path.exists(args.data_path):
        print(f"Directory {args.data_path} not exist.")
        return

    converter = HostProfConverter(args.data_path)
    events = converter.convert_to_json(merge_device=args.merge)

    if args.analyze and events:
        print()
        analyze(events)


if __name__ == "__main__":
    main()
