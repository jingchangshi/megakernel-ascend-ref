# UB fusion pipeline and tile tuning, September 25

Both fused operators remain enabled. The full-width MIX scheduling fix is
unchanged by this update.

## Implementation

- Two result slots in UB; Cube waits for a slot only before reusing it.
- Vector prefetches up to two K blocks of the next GEMM before consuming the
  previous result. The existing Catlass NZ unpack/copy routines are reused;
  their UB region does not overlap epilogue results or scratch.
- Separate ready/consumed flags for each slot; final outstanding results and
  flags are drained before returning. Zero-work and one-work tiles are handled.
- BF16 Fixpipe conversion, SwiGLU/quant helpers and ordered top-k reduction
  are unchanged. Optional dump stores finish before a result slot is reused.
- Gate/up stays at N256. Down selects N512 only for complete, balanced waves
  across 32 cores, N without a tail, and K fitting two K128 weight slots.
  Otherwise it retains N256. N512 uses K128 and one L0B buffer to fit hardware
  capacity. UB and unpack-buffer bounds are checked at compile time.
- Serial depth 1 and explicit N tile overrides remain available through the
  test's capture attributes. Production needs no additional environment flags.

## Device timing

Single Ascend950, synthetic packed W4A8 weights, hidden=6144, intermediate=256,
top-k=8. Eight dependent MoE blocks per MegaKernel DAG amortize host launch
cost. Device events measure repeated DAG runs with profiling and intermediate
dump stores disabled; all returned times are per complete MoE block, including
MegaKernel scheduling. Each process also compares all intermediates/output
against the established non-UB path. The existing SGLang service was not stopped.
These short runs reuse weights and do not establish eight-card model latency.

| Tokens / experts | Configuration | Device us / MoE |
| --- | --- | ---: |
| 8 / 64 | UB serial, gate N256 / down N256 | 108.30 |
| 8 / 64 | UB pipeline, gate N256 / down N256 | 106.45 |
| 8 / 64 | UB pipeline, gate N256 / down N512 | 100.81 |
| 8 / 64 | UB pipeline, gate N128 / down N512 | 106.07 |
| 8 / 256 | UB serial, gate N256 / down N256 | 115.13 |
| 8 / 256 | UB pipeline, gate N256 / down N512 | 106.59 |
| 8 / 256 | UB pipeline, production automatic tiling, repeat run | 106.88 |

For 256 experts, the previous serial UB configuration to explicit pipelined
N512 comparison reduces elapsed time by 7.4%. The established non-UB baseline
was 124.26 us in the N512 process and 124.16 us in the automatic-tiling process.
No model-level throughput improvement or dataset score is claimed here.

## Validation and reproduction

The A5 device kernel and host registration compile. Host schema/ABI tests
cover pipeline depths 1/2, valid N specializations, rejected invalid values,
dump/skip flags, and producer dependencies. CPU tests cover automatic tiling
fallback for small/uneven task counts, N tails and long K; runtime contract
tests pass.

Device coverage includes multiple jobs per tile, empty lanes, one-job lanes,
top-k=1/8/16, intermediate=320 tails, and six replays with alternating activation
signs. The test compares intermediate GEMM, SwiGLU origin, FP8 payload/scales,
down and final outputs; it additionally checks the non-dump graph output when
benchmarking. See the operator README for the commands. Use `--down-n 256
--pipeline-depth 1` for the prior serial UB control, and omit these overrides
for the production selector. The three existing fusion environment switches
remain the deployment interface.

End-to-end dataset accuracy and model profiling still require a rebuilt model
run. Rebuild device objects and host registration together because the fused
tiling ABI now includes pipeline depth and N tile size.
