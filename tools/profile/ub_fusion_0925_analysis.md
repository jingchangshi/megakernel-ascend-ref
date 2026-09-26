# September 25 V1 / V2 profiling comparison

## Inputs and method

- V1 baseline: `data/TRITON_0925_V1/trace/mk_profile_device0_20260925T044742Z.json`; captured operator names from `/mnt/share/x00464572/sglang_npu/log.925.2`.
- V2 fused + scheduler change: `data/TRITON_0925_V2/trace/mk_profile_device0_20260925T045923Z.json`; names from `/mnt/share/x00464572/sglang_npu/log.925.3`.
- V1 full graph contains 1988 operators, including 75 gate/up, 75 down and 75 independent finalize operators. V2 has 1913 operators including 75 UB gate/up and 75 UB down/finalize operators.
- Merge overlapping AICPU `work` intervals (two scheduler threads per execution). Each file has eight executions; executions 2, 4, 6, 8 are the four full-model graphs analyzed here. Do not combine numeric operator IDs from the smaller intervening graphs with the full graph.
- Full MoE span is earliest gate/up tile start to latest finalize completion, across Cube and Vector events. Exclude marker tile IDs 7777/8888/9999. Count Cube assignments by `tid < 32` to avoid the old trace's first-Vector categorization issue. These are instrumented elapsed spans, not isolated compute timings.

## Scheduler fix

Across all four full-model executions, all 600 fused operator instances (75 layers x 2 operators x 4 executions) assign their 32 Cube tiles to 32 distinct Cube cores. No duplicate-core second wave remains. Baseline also has no repeated Cube assignment in its full-width grouped operators in these captures.

This proves unique assignment, not simultaneous starts or zero waits. V2's median per-layer Cube start spread is about 6.2 us for gate/up and 25.0–25.4 us for down. These spans overlap upstream execution. The last down tile starts about 1.6–2.3 us after the last gate/up completion (median across layers); the entire 25 us must not be counted as additional critical-path delay.

## Complete MoE comparison

Each row sums complete MoE spans over 75 layers, including V1's independent finalize. Such sums are not additive to other operator totals when spans overlap.

| Full-model execution | V1 MoE sum (ms) | V2 MoE sum (ms) | V2 change |
| --- | ---: | ---: | ---: |
| 1 | 6.820 | 6.660 | -2.35% |
| 2 | 6.805 | 6.934 | +1.90% |
| 3 | 6.804 | 6.666 | -2.03% |
| 4 | 6.808 | 6.965 | +2.30% |
| Mean | 6.809 | 6.806 | -0.05% |

There is no meaningful average complete-MoE gain in this sample. Per-layer medians improve from approximately 96.1–96.3 us to 92.2–94.2 us, but this does not represent the total across layers. V2 alternates between approximately 6.66 ms and 6.95 ms totals, with much of that difference also visible in gate/up spans; neither identical routing nor identical input work has been established by these traces.

Gate/up span medians: V1 55.7–56.1 us, V2 55.9–57.3 us. Down span medians: V1 52.3–52.8 us, V2 60.8–61.6 us, but V2 includes finalize and all-producer waiting. The interval from gate/up completion to final MoE output falls from roughly 40 us to 37 us. Eliminating separate finalize saves only a few microseconds, rather than its entire standalone elapsed duration, because execution and dependencies overlap.

## Whole-graph differences

| Full-model execution | V1 work (ms) | V2 work (ms) | V1 op23 span (ms) | V2 op23 span (ms) | V1 tail after op24 (ms) | V2 tail after op24 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 23.873 | 26.050 | 3.129 | 6.139 | 20.602 | 19.770 |
| 2 | 20.601 | 25.001 | 0.027 | 4.763 | 20.432 | 20.104 |
| 3 | 20.476 | 24.169 | 0.027 | 4.286 | 20.309 | 19.746 |
| 4 | 21.462 | 23.453 | 1.020 | 3.235 | 20.302 | 20.071 |

Operator 23 is fused all-reduce/add/RMSNorm/MX quant, and op24 is its dependent matmul. Their millisecond spans overlap: never add them together. The extra early elapsed time is larger than the observed whole-graph regression; the tail after op24 is actually 0.23–0.83 ms shorter in V2. This localizes the major end-to-end difference to the early collective/dependency region, but rank-0-only data cannot establish whether the underlying cause is rank skew, preceding speculative work, communication, or another synchronization delay. The shorter tail is not proof that MoE fusion alone accelerated the model.

## Next experiments

1. Capture ranks 0–7 over matching replay/input sequences, aligning entry and exit of the first fused all-reduce and the preceding graph. Resolve the millisecond discrepancy before attributing total latency to the MoE kernels.
2. On the same scheduler build, compare UB gate/up-only, UB down/finalize-only, both, and neither. V1 versus V2 changes two implementations at once and cannot isolate either one's benefit.
3. Separate dependency wait from compute in the fused wrappers before tuning away apparent bubbles. They currently call `MK_SYNC_WAIT` inside the timed kernel interval. Keep the unique-core fix; its target regression is gone. Further scheduling work should target the remaining late first dispatches, measured as critical-path delay, rather than simply forcing all cores to start together.
4. The down kernel's M=1/top-k serial strategy and gate/up handoff frequency remain optimization candidates, not proven causes from this trace. Do not change precision boundaries based on elapsed-bar appearance alone.

This analysis changes no kernel or scheduler code and claims no new measured speedup.
