# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Megakernel is a Tile-granularity runtime system for Huawei Ascend AI accelerators. It aggregates multiple independent operators into a single giant kernel at compile time and schedules them at the Tile level at runtime, reducing kernel launch overhead and enabling fine-grained inter-operator parallelism via a scoreboard-based dependency mechanism.

The primary language is C++17. Device-side kernels use the CCE (C++ for Compute Engine) dialect compiled with `ccec` (the BiSheng compiler).

## Build Commands

**Prerequisites:** `ASCEND_TOOLKIT_HOME` must be set (e.g., `/usr/local/Ascend/ascend-toolkit/latest`). GCC 10.3 must be installed at `/home/gcc-10.3.0-home/bin/g++` (required for aicpu_manager due to older device-side libc).

```bash
# Full build
cmake -S . -B build
cmake --build build -j
cmake --install build

# Device environment setup (run once after build)
export DEVICE_ID=2          # any available device ID
bash prepare.sh             # configures device, upload aicpu_scheduler + kernel module

# Run the matmul example
./build/examples/matmul
```

**Environment variables for build customization:**
- `ENABLE_PROFILE=ON` — enable profiling instrumentation
- `ENABLE_PROFILE_AICORE=ON` — enable AICore-level profiling
- `ENABLE_PLATFORM_A3=ON` — enable Ascend 910C platform support

**Environment for running:** Source the Ascend toolkit env first:
```bash
export ASCEND_TOOLKIT_HOME=/usr/local/Ascend/ascend-toolkit/latest
. /usr/local/Ascend/ascend-toolkit/set_env.sh
```

## Architecture

### Execution Pipeline

1. User constructs an `OpGraph` via `GraphBuilder` (adds tensors + ops)
2. `LaunchPlanner` compiles the `OpGraph` into a `LaunchPlan`:
   - Op schemas resolve shapes and Tile dependency semantics
   - `TilingFunc` computes per-op Tile sizes and fills `TilingData`
   - Tile Graph Builder creates `TileGraph` (nodes = tiles, edges = dependencies)
   - Memory planner computes buffer reuse and offsets
   - Callback context is serialized
3. `BufferManager` allocates device memory, copies inputs, binds addresses into `OpHandle`s
4. `aclrtLaunchMega()` launches the megakernel on device; callback `.so` drives Tile scheduling via scoreboard

### Key Abstractions

| Abstraction | Purpose | Key File |
|---|---|---|
| `OpGraph` / `GraphBuilder` | Op-level DAG of tensors and operators | `system/include/atrt/graph/graph.h` |
| `TileGraph` | Tile-level dependency DAG; nodes are tiles, edges carry `EdgeOrigin` (Exact vs Conservative) | `system/include/atrt/tiling/tile_graph.h` |
| `LaunchPlan<Ctx>` | Bundles TileGraph, MemoryPlan, OpHandles, serialized callback context | `system/include/atrt/runtime/launch_plan.h` |
| `OpHandle` | Per-op runtime metadata: kernel name, .o path, IO pointers, tiling data | `system/include/atrt/runtime/launch_plan.h` |
| `BufferManager` | Device memory allocation, host↔device copy, external address binding | `system/include/atrt/buffer/buffer_manager.h` |
| `CbCtxBase` | Scoreboard, op ranges, tile-to-op mapping for callback scheduling | `system/include/atrt/runtime/cb_ctx.h` |
| `SchemaBuilder` | Declares op input/output shapes, Tile dependency semantics via affine maps | `system/include/atrt/registry/op_builder.h` |
| `AxisMap` | Describes how output tile coordinates map to input tensor regions (Dim, All, Slice, Offset, Affine, DataDependent) | `system/include/atrt/graph/tile_spec.h` |
| `AffineExpr` / `AffineMap` | Symbolic affine expressions for dependency and shape inference | `system/include/atrt/graph/affine.h` |

### Directory Structure

- **`system/src/atrt/`** — Host-side planning and orchestration (graph building, tiling, memory planning, registry, callbacks). Built as `mk_system_atrt` static library.
- **`system/src/core/`** — Device-side runtime: `megakernel.cpp` (the megakernel orchestrator), `aicore.cpp` (AI Core kernel entry), `aicpu_manager.cpp` (AI CPU scheduler). `aicore.cpp` is compiled twice (cube + vec) and linked into `kernel.o`, then embedded as a binary object into `libmega.so`.
- **`operators/`** — Operator definitions. Each subdirectory contains a `register_*.cpp/h` (schema + tiling + registration) and a `kernel/*.cpp` (CCE device kernel). Registered via `MK_DEFINE_OP` macro.
- **`callbacks/`** — Callback shared libraries. Each implements a scheduling `Policy` with optional `opPrepare`/`tileReady`/`opComplete` hooks, registered via `MK_DEFINE_CALLBACK_ENTRY`. Built as `.so` files loaded at runtime.
- **`examples/`** — End-to-end examples. Each is compiled with `ccec` into a standalone executable.
- **`3rdparty/catlass/`** — Catlass library (CUTLASS-like for Ascend), used for matmul kernel implementations.
- **`output/`** — Install destination for operator `.o` files, callback `.so` files, and other artifacts.

### Operator Registration (MK_DECLARE_OP / MK_DEFINE_OP)

- `MK_DECLARE_OP(Name)` in a header generates `ops::Name()` and `ops::NameOut()` wrapper functions
- `MK_DEFINE_OP(Name, TilingData, schemaFunc, tilingFunc, KernelMeta{...})` in a `.cpp` performs static auto-registration
- `TilingData` must be trivially copyable
- `tilingFunc` signature: `std::vector<TileSize>(const OpTilingContext&, TilingData&)`
- `schemaFunc` returns a `SchemaBuilder` that declares inputs, outputs, shapes, and Tile-level read dependencies

### Callback Registration (MK_DEFINE_CALLBACK_ENTRY)

- `MK_DEFINE_CALLBACK_ENTRY(PolicyType, CtxType)` generates the `cbFunc` C entry point
- `PolicyType` is a struct with optional static methods: `opPrepare(opId, ctx)`, `tileReady(ctx, readyTiles, launchTiles, completeTiles)`, `opComplete(opId, ctx)`
- `CtxType` must derive from `CbCtxBase`, be trivially copyable, and implement `serializedSize()`/`serialize()`/`deserialize()`

### Build System Details

- The `mk_add_operator(name cube|vec|mix)` CMake function compiles operator kernels with `ccec` + `ld.lld` and installs the `.o` to `output/`
- The `mk_add_callback(name)` CMake function builds a shared library and installs it to `output/`
- The `mk_add_example(name)` CMake function compiles an example executable with `ccec`, linking against `mk_operators`, `mk_system_atrt`, `libmega`, and Ascend runtime libraries
- `libmega.so` is built in three stages: compile aicore.cpp as cube → compile as vec → link both into kernel.o → embed kernel.o as a binary object → link with megakernel.cpp and Ascend libraries

## Key Conventions

- Operator `.o` paths in `MK_DEFINE_OP` are relative to the working directory at runtime (e.g., `"./output/matmul.o"`)
- External tensors (weights) use `TensorStorageKind::External` and are bound via `BufferManager::updateTensorAddress()`
- `op.coarse()` on a `SchemaBuilder` makes all consumer tiles depend on all producer tiles (fallback when fine-grained semantics are unavailable)
- Tile dependency edges: `EdgeOrigin::Exact` = derived from schema's affine maps; `EdgeOrigin::Conservative` = fallback coarse-grained dependency
