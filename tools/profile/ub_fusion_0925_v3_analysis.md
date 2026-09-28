# September 25 V3 profiling analysis

## Sources and scope

- V1: `data/TRITON_0925_V1/trace/mk_profile_device0_20260925T044742Z.json`, names from `/mnt/share/x00464572/sglang_npu/log.925.2`.
- V2: `data/TRITON_0925_V2/trace/mk_profile_device0_20260925T045923Z.json`, names from `/mnt/share/x00464572/sglang_npu/log.925.3`.
- V3: `data/TRITON_0925_V3/trace/mk_profile_device0_20260925T060601Z.json`, names from `/mnt/share/x00464572/sglang_npu/log.925.5`.

Merge overlapping scheduler-thread `work` intervals into executions. Compare
the four full-model executions (interval indices 1, 3, 5, 7), each containing
75 routed MoE blocks. V1 has independent finalize operators; V2/V3 have two
UB-fused operators per block. Full MoE span includes all three V1 stages or
both V2/V3 stages, from first start to final completion, across Cube/Vector.
Exclude marker tile IDs 7777/8888/9999; Cube assignment uses thread IDs 0–31.

As requested, the early rank-skew/profiling wait is excluded from performance
interpretation. The comparable graph tail starts after operator 24 completes;
it is a measured region, not the latency of a profiling-disabled full model.

## Results

Sum of complete MoE spans over 75 layers, ms:

| Full-model execution | V1 | V2 | V3 |
| --- | ---: | ---: | ---: |
| 1 | 6.820 | 6.660 | 6.437 |
| 2 | 6.805 | 6.934 | 6.432 |
| 3 | 6.804 | 6.666 | 6.587 |
| 4 | 6.808 | 6.965 | 6.490 |
| Mean | 6.809 | 6.806 | 6.487 |

V3 improves each captured full-model execution versus V2. On the four-run
mean it saves 319.5 us per 75-layer MoE sequence (4.69%); versus V1 it saves
322.6 us (4.74%). Matching layers by MoE order, 65 of 75 layers improve on
their four-run mean. Routing/input equality across runs is not established,
so do not attribute every individual layer difference to the kernel change.

| Four-run statistic | V2 | V3 | Interpretation |
| --- | ---: | ---: | --- |
| Sum of gate/up spans, mean | 3.988 ms | 4.004 ms | Essentially unchanged (+0.4%) |
| Sum of down/finalize spans, mean | 4.554 ms | 4.142 ms | Down 9.1%; includes overlapped waits |
| Gate/up complete → final output, average of layer medians | 37.13 us | 32.83 us | About 4.30 us less critical-path tail |
| Down max/median Cube duration, average of layer ratios' medians | 1.106 | 1.086 | No new duration imbalance |
| Last down Cube start relative to gate/up completion, average of medians | +1.91 us | +2.49 us | Remaining late dispatch, not an improvement |
| Comparable graph tail after op24, mean | 19.923 ms | 19.563 ms | Saves 0.360 ms (1.80%) |

V1's comparable graph tail averages 20.411 ms; V3 is 0.848 ms (4.15%) shorter.
The tail covers other operators as well, so this is not an isolated fusion
speedup. Gate/up and down spans overlap and must not be added together; the
complete-MoE result above is the relevant combined metric.

## Scheduling and remaining bottleneck

All 600 V3 fused operator instances in the four full-model executions use
32 distinct Cube cores for their 32 tiles. Duplicate-core second waves remain
eliminated. Median start spreads are approximately 6.3 us for gate/up and
24.5 us for down. Much of down's start spread overlaps gate/up execution;
it is not 24.5 us of additional idle time on the critical path.

The net gain is concentrated in down/finalize, consistent with the wider
down tile and pipeline optimization. This trace cannot separately attribute
the gain to buffering versus tile size because both changed together.
Gate/up spans account for approximately 62% of complete-MoE elapsed spans;
there is no demonstrated gate/up improvement yet. The remaining down start
lag is around 2.5 us at the median, smaller than gate/up's current cost.

Priority for further work: inspect gate/up input reuse between its two GEMMs,
weight-unpack/epilogue competition, and variation in active-expert tasks per
lane. Keep the measured N256 gate/up default until an alternative wins on
matched inputs. The previous N128 microbenchmark was slower. Any further
dispatch change should preserve one tile per core group and avoid introducing
a global barrier. These are next investigation targets, not measured gains.

The earlier synthetic single-card timing improved by about 7%; this model
trace demonstrates approximately 4.7% for complete MoE. The workloads and
measurement scopes differ. No additional kernel changes were made for this
analysis, and trace timing alone does not revalidate numerical precision.
