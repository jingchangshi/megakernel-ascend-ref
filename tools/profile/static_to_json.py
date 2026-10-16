"""Convert host-exported static A3/A5 tile metrics to Chrome/Perfetto traces."""

import argparse
from collections import Counter
import json
from pathlib import Path

OP_COLORS = (
    "rail_response", "rail_animation", "rail_idle", "rail_load",
    "thread_state_runnable", "thread_state_uninterruptible",
    "thread_state_unknown", "background_memory_dump",
    "light_memory_dump", "detailed_memory_dump", "good", "olive",
)


def convert(raw_path):
    suffix = raw_path.name.removeprefix("raw_profile_aicore_static_").removesuffix(
        ".data"
    )
    structured = raw_path.parent.name == "aicore" and raw_path.parent.parent.name == "raw"
    companion_dir = raw_path.parents[2] / "metadata" if structured else raw_path.parent
    names = (companion_dir / f"static_ops_{suffix}.txt").read_text().splitlines()
    clock_path = companion_dir / f"static_clock_{suffix}.txt"
    # Old captures predate clock metadata and were emitted only on A3.
    clock_mhz = float(clock_path.read_text()) if clock_path.exists() else 50.0
    if clock_mhz not in (50.0, 1000.0):
        raise ValueError(f"Unsupported static counter frequency: {clock_mhz}")
    events, counts = [], Counter()
    phases = {7777: "dispatch", 8888: "wait", 9999: "notify"}
    for line in raw_path.read_text().splitlines():
        fields = line.split()
        if len(fields) not in (7, 8):
            raise ValueError(f"Invalid profile record: {line}")
        _, category, name, pid, tid, start, duration = fields[:7]
        op_id, tile_id = map(int, name.split("_"))
        phase = phases.get(tile_id, "kernel")
        op_name = names[op_id]
        counts[phase] += 1
        events.append(
            dict(
                ph="X",
                cat=f"static.{phase}",
                name=f"{'kernel tile=' + str(tile_id) if phase == 'kernel' else phase} | {op_name}_{op_id}",
                cname=OP_COLORS[op_id % len(OP_COLORS)],
                pid=int(pid),
                tid=int(tid),
                ts=int(start) / clock_mhz,
                dur=int(duration) / clock_mhz,
                args=dict(op_id=op_id, tile_id=tile_id if phase == "kernel" else None,
                          op_name=op_name, event_name=f"{op_id}:{op_name}:{phase}",
                          phase=phase, **({"raw_marker_id": tile_id} if phase != "kernel" else {}),
                          core_type=category,
                          graph_id=int(fields[7]) if len(fields) == 8 else 0),
            )
        )
    if not events:
        raise ValueError(f"No metrics in {raw_path}")
    origin = min(event["ts"] for event in events)
    end = max(event["ts"] + event["dur"] for event in events)
    for event in events:
        event["ts"] -= origin
    lanes = {event["tid"]: event["args"]["core_type"] for event in events}
    events.append(
        dict(ph="M", name="process_name", pid=5678, args=dict(name="Static AICore"))
    )
    lane_width = max(2, len(str(max(lanes))))
    for tid, core_type in sorted(lanes.items()):
        events.append(
            dict(ph="M", name="thread_sort_index", pid=5678, tid=tid,
                 args=dict(sort_index=tid))
        )
        events.append(
            dict(
                ph="M",
                name="thread_name",
                pid=5678,
                tid=tid,
                args=dict(
                    name=f"{'AIC' if core_type == 'aic_op' else 'AIV'} lane {tid:0{lane_width}d}"
                ),
            )
        )
    trace = dict(
        traceEvents=events,
        displayTimeUnit="ms",
        metadata=dict(
            source=str(raw_path),
            clock_mhz=clock_mhz,
            elapsed_us=end - origin,
            phase_counts=dict(counts),
            inline_sync_wait=(
                "Wait runs before op Init in static profile mode"
                if counts["wait"] == counts["kernel"]
                else "Legacy capture: inline wait is included in kernel time"
            ),
        ),
    )
    if structured:
        trace_dir = raw_path.parents[2] / "trace"
        trace_dir.mkdir(parents=True, exist_ok=True)
        output = trace_dir / raw_path.with_suffix(".json").name
    else:
        output = raw_path.with_suffix(".json")
    output.write_text(json.dumps(trace) + "\n")
    print(
        f"{output}: {sum(counts.values())} events, {(end - origin) / 1000:.3f} ms, {dict(counts)}"
    )
    return trace


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    files = sorted(args.directory.rglob("raw_profile_aicore_static_*.data"))
    if not files:
        raise SystemExit("No static raw profile files found")
    for file in files:
        convert(file)
