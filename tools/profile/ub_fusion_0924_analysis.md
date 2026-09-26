# GLM5.2 W4A8 UB fusion performance diagnosis

Inputs:

- Previous path: `data/TRITON_0924_V0/trace/mk_profile_device0_20260924T135439Z.json`, op names from `/mnt/share/x00464572/sglang_npu/log.924.2`.
- UB fusion: `data/TRITON_0923_V0/trace/mk_profile_device0_20260924T141223Z.json`, op names from `/mnt/share/x00464572/sglang_npu/log.924.3`.

The previous captured graph has 1988 operators and 75 routed MoE blocks; the fused graph has 1913 operators and 75 routed MoE blocks. Registration messages alone do not establish which implementation ran; these names come from captured `DumpOpHandles` entries.

## Comparable region

Use the last AICPU `work` interval in each trace. For each routed MoE block, measure earliest tile start to latest tile end across Cube and Vector events. Include gate/up, down, and the independent finalize in the previous path; include both fused operators in the UB path. Exclude tile IDs 7777, 8888, 9999 (instrumentation markers). Sum of per-block spans is not total model latency and may include waits/overlap with other work.

| Metric | Previous path | UB fusion |
| --- | ---: | ---: |
| Complete MoE blocks | 75 | 75 |
| Median full MoE span | 96.89 us | 99.26 us |
| Sum of full MoE spans | 7152.27 us | 7780.60 us |
| Last AICPU work interval | 29.206 ms | 27.100 ms |

The sum of MoE spans regresses by 8.8%. The different whole-graph intervals must not be interpreted as a fusion speedup: operator 24 alone contains approximately 8.15 ms versus 5.12 ms of elapsed time. Its preceding operator is fused all-reduce/norm/quant, and inline dependency waiting is included in the elapsed tile interval. This trace does not separate that wait from execution.

For Cube-only statistics, restrict to thread IDs 0..31; the trace also labels events on thread 32 as `aic_op`, which otherwise adds duplicate tile IDs. In the same last interval:

| Median across MoE layers | Previous | UB |
| --- | ---: | ---: |
| Gate/up operator span | 48.86 us | 56.15 us |
| Gate/up median tile duration | 25.25 us | 32.49 us |
| Down operator span | 53.42 us | 65.06 us |
| Down median tile duration | 21.80 us | 53.20 us |
| Down max tile / median tile duration | 2.27 | 1.10 |

Down includes finalize only in the UB path; these per-operator columns are diagnostic, not a like-for-like speedup measurement. Elapsed tile durations include inline waits. More uniform durations have not translated into lower latency.

## Implementation causes and next experiments

Update, September 25: inspecting tile-to-core assignments confirms a scheduler
defect that must be addressed before attributing the regression to GEMM layout.
In the final fused interval, operator 123 has 32 tiles on only 30 Cube cores:
cores 29 and 30 each execute two tiles, while cores 9 and 10 execute none of
this operator. Tiles 30 and 31 start at +62.24/+62.86 us, after the first wave,
and finish near +95 us. Operator 297 likewise uses only 31 distinct cores.
These are assignments of this operator, not evidence that the other cores were
globally idle. Instantaneous load balancing does not guarantee unique cores
for a full-width operator, even with paired Vector load included.

The scheduler now excludes groups already used by each full-width MIX operator
in the current normal-mode forward. Masks are private to each scheduler's
disjoint core range and reset each replay. Once its share is exhausted, a
scheduler leaves remaining tiles in the shared queue for the other owners.
This prevents an extra wave caused by duplicate core selection without a
global core barrier. Host randomized selection tests and AICPU compilation
pass; device profiling is still needed to establish the latency benefit.
Dependency/dispatch waits can remain, so this is not a claim of zero bubbles.

The UB down kernel assigns `(token, N block)` to each lane and performs top-k GEMMs serially with M=1. It saves the intermediate GM tensor but sacrifices grouping multiple rows of the same expert, and repeats weight unpacking/loading for each token. All-producer dependencies also prevent the previous expert-level gate/up-to-down overlap. Gate/up performs two GEMM calls per paired N block followed by a Cube/Vector handoff.

First isolate gate/up-only and down/finalize-only with identical workloads. Keep the UB switches off for the established performance path. Do not change the accumulation order or BF16 rounding to obtain speed. Candidate improvements require measurement: batch rows by expert again for down, preserve explicit intermediate storage when required for efficient ordered routing reduction, and tune N granularity separately for gate/up and down. A larger N tile needs a fresh UB/prologue memory-layout audit; changing the constant alone is unsafe. Avoid adding a global in-kernel barrier.

No performance improvement is claimed or enabled by this analysis. All eight NPUs were occupied by SGLang when inspected, so no concurrent microbenchmark was launched.
