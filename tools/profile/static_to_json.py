"""Convert host-exported static A3/A5 tile metrics to Chrome/Perfetto traces."""

import argparse
from collections import Counter
import json
from pathlib import Path


def convert(raw_path):
    suffix = raw_path.name.removeprefix("raw_profile_aicore_static_").removesuffix(
        ".data"
    )
    names = raw_path.with_name(f"static_ops_{suffix}.txt").read_text().splitlines()
    clock_path = raw_path.with_name(f"static_clock_{suffix}.txt")
    # Old captures predate clock metadata and were emitted only on A3.
    clock_mhz = float(clock_path.read_text()) if clock_path.exists() else 50.0
    if clock_mhz not in (50.0, 1000.0):
        raise ValueError(f"Unsupported static counter frequency: {clock_mhz}")
    events, counts = [], Counter()
    phases = {7777: "dispatch", 8888: "wait", 9999: "notify"}
    for line in raw_path.read_text().splitlines():
        _, category, name, pid, tid, start, duration = line.split()
        op_id, tile_id = map(int, name.split("_"))
        phase = phases.get(tile_id, "kernel")
        op_name = names[op_id]
        counts[phase] += 1
        events.append(
            dict(
                ph="X",
                cat=f"static.{phase}",
                name=f"{op_id}:{op_name}:{phase}",
                pid=int(pid),
                tid=int(tid),
                ts=int(start) / clock_mhz,
                dur=int(duration) / clock_mhz,
                args=dict(op_id=op_id, tile_id=tile_id, core_type=category),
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
    for tid, core_type in sorted(lanes.items()):
        events.append(
            dict(
                ph="M",
                name="thread_name",
                pid=5678,
                tid=tid,
                args=dict(
                    name=f"{'AIC' if core_type == 'aic_op' else 'AIV'} lane {tid}"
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
    files = sorted(args.directory.glob("raw_profile_aicore_static_*.data"))
    if not files:
        raise SystemExit("No static raw profile files found")
    for file in files:
        convert(file)
