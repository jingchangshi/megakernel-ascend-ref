"""Warm single-token scheduling benchmark; accuracy is checked separately."""

import json
import os
from pathlib import Path
import statistics
import time


def benchmark_forward(forward, stream, config, acl, tuning_status=None):
    # The production entry already captured SCHEDULING_MODE. One process uses
    # one policy; launch separate dynamic/static runs for mode comparisons.
    mode = config["scheduling_mode"]
    modes = [mode]
    warmup = int(os.environ.get("BENCH_WARMUP", "5"))
    iterations = int(os.environ.get("BENCH_ITERS", "20"))
    rounds = int(os.environ.get("BENCH_ROUNDS", "3"))
    if warmup < 1 or iterations < 2 or rounds < 1:
        raise ValueError("Require BENCH_WARMUP>=1, BENCH_ITERS>=2, BENCH_ROUNDS>=1")

    def sync():
        ret = acl.rt.synchronize_stream(stream)
        if ret:
            raise RuntimeError(f"Benchmark stream failed: {ret}")

    def sample():
        sync()
        start = time.perf_counter_ns()
        forward(None, synchronize=False)
        submitted = time.perf_counter_ns()
        sync()
        done = time.perf_counter_ns()
        return dict(
            host_call_ms=(submitted - start) / 1e6,
            sync_wait_ms=(done - submitted) / 1e6,
            end_to_end_ms=(done - start) / 1e6,
        )

    result = dict(
        config=config,
        warmup=warmup,
        iterations=iterations,
        rounds=rounds,
        accuracy_checked=False,
        samples={mode: [] for mode in modes},
        cold={},
    )
    result["static_tuning"] = {}

    result["cold"][mode] = sample()
    if mode == "static" and tuning_status is not None:
        result["static_tuning"][mode] = tuning_status()
        print(f"[TUNING] {mode}: {result['static_tuning'][mode]}", flush=True)
    print(f"[COLD] {mode}: {result['cold'][mode]}", flush=True)
    for _ in range(warmup):
        sample()
    for round_id in range(rounds):
        batch = [sample() for _ in range(iterations)]
        result["samples"][mode].extend(batch)
        print(
            f"[ROUND {round_id}] {mode}: "
            f"median={statistics.median(item['end_to_end_ms'] for item in batch):.3f} ms",
            flush=True,
        )
    result["summary"] = {}
    for mode, samples in result["samples"].items():
        summary = {}
        for field in samples[0]:
            values = [sample[field] for sample in samples]
            summary[field] = dict(
                mean=statistics.mean(values),
                median=statistics.median(values),
                p95=statistics.quantiles(values, n=100, method="inclusive")[94],
                minimum=min(values),
                maximum=max(values),
            )
        result["summary"][mode] = summary
        print(f"[BENCH] {mode}: {json.dumps(summary)}", flush=True)
    path = Path(os.environ.get("BENCH_OUTPUT", "logs/qwen3-scheduling-benchmark.json"))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(f"BENCHMARK COMPLETE: {path} (accuracy checked separately)", flush=True)
    return result
