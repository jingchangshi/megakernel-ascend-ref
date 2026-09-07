# MoE experts per tile

Set `MK_MOE_EXPERTS_PER_TILE` before starting the process / capturing a graph:

```bash
MK_MOE_EXPERTS_PER_TILE=4 bash examples/models/glm_5_2/run_tp2.sh 0 1 2 3 4 5 6 7
```

The positive integer applies to W4A8 gate/up, grouped SwiGLU+MX quantization,
and W4A8 down. Default: 1 (existing behavior). Values above the expert count
are clamped, including the single shared expert. Direct C++ graph callers
can supply the `experts_per_tile` op attribute; use the same value throughout
the routed up/SwiGLU/down chain.

For E experts and width G, each operator has ceil(E/G) scheduler tiles.
With 256 experts, G=4 reduces the three operators from 768 to 192 static tiles.
Each tile owns consecutive expert IDs. GMM preserves each expert's individual
weight and scale offsets; SwiGLU processes the contiguous row range because
activation and quantization are row-local. Partial final groups are supported.
Expert dependency tiles use the same ranges as computation tiles.

At G=1 the existing compact-active-expert callback remains enabled. At G>1
this chain uses ordinary graph dispatch: the old callback assumes one tile
per expert and must not intercept grouped tiles. Empty GMM experts return
without computation; a completely empty SwiGLU group returns immediately.
Consequently fewer static tiles do not guarantee lower latency, particularly
when only a few experts are active. Larger groups also reduce parallelism.
Benchmark G=1,2,4,8 using the same inputs and weights before selecting a value.

The device argument ABI has changed. Rebuild and install matching host and
device artifacts using the repository's A5 build/install workflow before use;
do not mix old kernel objects with new host tiling. Restart the process after
changing the setting, since already captured graphs retain their tiling.

CPU regression tests (after building the two registration targets):

```bash
python3 -m unittest discover -s tests/unit -p test_moe_tiling_config.py
g++ -std=c++17 -O0 -Iblade/builder/include -Iblade/runtime/include \
  -Iexamples/operators -I"$ASCEND_TOOLKIT_HOME/include" \
  tests/unit/test_moe_expert_tiles.cpp \
  build/examples/operators/register_grouped_matmul_w4a8.o \
  build/examples/operators/register_swiglu_group_quant.o \
  -Loutput/lib -lmk_system_builder -Wl,-rpath,"$PWD/output/lib" \
  -o /tmp/test_moe_expert_tiles
/tmp/test_moe_expert_tiles "$PWD/output"
```

The C++ test lowers the real three-op graph and checks tile counts, matching
dependency edges, default configuration, non-divisible tails, and invalid
widths. It does not execute the device kernels or validate numerical output.
