# tests/performance — 性能测试套件

本目录包含 `blade/runtime` 的完整性能测试代码、运行脚本和 profile 解析工具，对应 `docs/runtime_performance_comprehensive_design.md` 中定义的 20 个测试用例。

---

## 目录

- [文件清单](#文件清单)
- [快速开始](#快速开始)
- [Phase 1: x86_64 微基准 (bench_runtime)](#phase-1-x86_64-微基准-bench_runtime)
  - [TC-M1: Ring 队列吞吐](#tc-m1-ring-队列吞吐)
  - [TC-M2: wyhash 性能](#tc-m2-wyhash-性能)
  - [TC-M3: rdtsc 计时精度](#tc-m3-rdtsc-计时精度)
  - [TC-M4: Barrier 同步开销](#tc-m4-barrier-同步开销)
  - [TC-M5: 布局与伪共享验证](#tc-m5-布局与伪共享验证)
- [Phase 2: 端到端测试 (bench_e2e)](#phase-2-端到端测试-bench_e2e)
  - [TC-E1: Tile 规模扩展性](#tc-e1-tile-规模扩展性)
  - [TC-E2: AICore 数量扩展性](#tc-e2-aicore-数量扩展性)
  - [TC-R2: 回归基线](#tc-r2-回归基线)
- [Phase 2: Profile 解析 (parse_profile)](#phase-2-profile-解析-parse_profile)
  - [TC-S1: checkComplete 延迟分解](#tc-s1-checkcomplete-延迟分解)
  - [TC-S2: doLaunch 延迟分解](#tc-s2-dolaunch-延迟分解)
  - [TC-S3: Lazy 批量效率](#tc-s3-lazy-批量效率)
  - [TC-A3: AICore 执行延迟基线](#tc-a3-aicore-执行延迟基线)
- [用例-指标-阈值速查表](#用例-指标-阈值速查表)
- [CI 集成建议](#ci-集成建议)

---

## 文件清单

| 文件 | 类型 | 依赖 Ascend 设备 | 说明 |
|------|------|:---:|------|
| `bench_runtime.cpp` | C++ 基准测试 | 否 | Phase 1 微基准: TC-M1~M5 |
| `run_bench_runtime.sh` | Bash 脚本 | 否 | 编译并运行 bench_runtime |
| `bench_e2e.cpp` | C++ 基准测试 | **是** | Phase 2 E2E: TC-E1/E2/R2 |
| `run_bench_e2e.sh` | Bash 脚本 | **是** | 编译并运行 bench_e2e |
| `parse_profile.py` | Python 解析器 | 否 | 解析 AICPU/AICore profile 数据: TC-S1/S2/S3/A3 |
| `run_profile_parse.sh` | Bash 脚本 | 否 | 运行 profile 解析 (需先产生 profile 数据) |

---

## 快速开始

### 1. Phase 1 微基准 (x86_64, 无设备依赖)

```bash
# 完整运行 (约 30 秒)
./tests/performance/run_bench_runtime.sh

# 快速冒烟测试 (10x 减少迭代次数, 约 3 秒)
./tests/performance/run_bench_runtime.sh --quick
```

输出示例:
```
========================================
 blade/runtime Performance Benchmark Suite
 Phase 1: TC-M1 ~ TC-M5 (x86_64 microbenchmarks)
========================================
  ...
 Benchmark Results: 15 passed, 0 failed
========================================
```

### 2. Phase 2 E2E 测试 (需 Ascend 设备)

**前置条件**: 完整 MegaKernel 构建 (libmega.so, mk_operators, print_callback.so)

```bash
# 编译项目
cmake -S . -B build && cmake --build build -j

# 设置环境
export MEGA_KERNEL_HOME=$(pwd)/output
export DEVICE_ID=0

# TC-E1: Tile 规模扩展性
./tests/performance/run_bench_e2e.sh --mode=e1

# TC-E2: AICore 数量扩展性
./tests/performance/run_bench_e2e.sh --mode=e2

# TC-R2: 保存回归基线
./tests/performance/run_bench_e2e.sh --mode=r2 --save-baseline=/tmp/baseline.json

# TC-R2: 对比回归基线
./tests/performance/run_bench_e2e.sh --mode=r2 --compare-baseline=/tmp/baseline.json
```

### 3. Profile 解析 (需先生成 profile 数据)

```bash
# 1. 正常构建（profiling 打点始终包含在产物中）
cmake -S . -B build
cmake --build build -j

# 2. 运行时开启 profiling 并生成数据
ENABLE_PROFILE=ON ENABLE_PROFILE_AICORE=ON PROFILE_FILTER_LEVEL=3 \
  MEGA_KERNEL_HOME=$(pwd)/output DEVICE_ID=0 ./build/examples/operators/matmul_exe

# 3. 解析所有 profile
./tests/performance/run_profile_parse.sh

# 4. 仅运行 TC-S1
./tests/performance/run_profile_parse.sh --test=s1

# 5. 输出 Chrome trace 可视化
./tests/performance/run_profile_parse.sh --chrome=/tmp/trace.json
# 然后在 Chrome 中打开 chrome://tracing 加载 trace.json
```

---

## Phase 1: x86_64 微基准 (bench_runtime)

**源文件**: `bench_runtime.cpp`
**运行脚本**: `run_bench_runtime.sh`
**设备要求**: 无 (纯 x86_64 软件基准)

### TC-M1: Ring 队列吞吐

| 项目 | 内容 |
|------|------|
| **设计文档引用** | `docs/runtime_performance_comprehensive_design.md` TC-M1 |
| **被测对象** | `rte_ring` 无锁队列 (ring.h)，SP/SC 和 MP/MC 两种同步模式 |
| **测试方法** | 单线程 enqueue 1M 次 (变参 ring_size: 64/128/256/1024/4096)；2P+2C 多线程并发；4P+4C 多线程并发 |
| **关键指标** | **T5** (enqueue ops/s), P99 enqueue 延迟 (ns) |
| **通过标准** | SP/SC 吞吐 > 10M ops/s; MP/MC 全部消费无丢失 |

**输出解读**:
```
=== TC-M1: Ring Queue Throughput Benchmark ===
  ring_size=1024 mode=SP/SC
  enqueue: 1000000 ops in 12345678 ns => 81.0 M ops/s        ← T5 指标
  latency ns: mean=12 p50=11 p95=18 p99=25 min=8 max=120     ← P50/P95/P99
  [PASS] SP/SC throughput 81.0 M ops/s (expected >10M)
```

### TC-M2: wyhash 性能

| 项目 | 内容 |
|------|------|
| **设计文档引用** | `docs/runtime_performance_comprehensive_design.md` TC-M2 |
| **被测对象** | `wyhash()` (ring.h) vs `std::hash<std::string>` |
| **测试方法** | 对 8B/64B/256B/1KB 数据各 hash 1M 次，对比两种实现 |
| **关键指标** | ns/hash, ops/s, wyhash/std::hash 加速比 |
| **通过标准** | 8B wyhash < 50ns/hash |

**输出解读**:
```
=== TC-M2: wyhash Performance Benchmark ===
  8B     8B  wyhash:   12.3 ns/hash      81.3 M ops/s  |  std::hash:   45.6 ns/hash      21.9 M ops/s  |  ratio 3.7x
  [PASS] wyhash 8B < 50ns (got 12.3 ns)
```

### TC-M3: rdtsc 计时精度

| 项目 | 内容 |
|------|------|
| **设计文档引用** | `docs/runtime_performance_comprehensive_design.md` TC-M3 |
| **被测对象** | `rdtsc()` / `rdtsc_elapsed_ns()` / `rdtsc_init()` (tracer.h) |
| **测试方法** | 1M 连续 rdtsc 调用测最小分辨率/开销；sleep(1ms) 100 次测误差；sleep(10ms) 验证长间隔精度；边界条件 (after<before) |
| **关键指标** | rdtsc 自身开销 (ns), sleep(1ms) 误差 (%), sleep(10ms) 误差 (%) |
| **通过标准** | 开销 < 20ns; 1ms 误差 < 15%; 10ms 误差 < 5%; 倒序输入返回 0 |

**输出解读**:
```
=== TC-M3: rdtsc Timing Precision ===
  rdtsc frequency: 2500000000 Hz (2.50 GHz)
  rdtsc overhead: min=8 cycles (3 ns), avg=12 cycles (5 ns)
  [PASS] rdtsc overhead < 20ns (got 3 ns)
  sleep(1ms): mean=1002345 ns, p50=1001200 ns, p99=1010500 ns, error=0.23%
  [PASS] sleep(1ms) error < 15% (got 0.23%)
  sleep(10ms): measured=10012345 ns, error=0.12%
  [PASS] sleep(10ms) error < 5% (got 0.12%)
  [PASS] rdtsc_elapsed_ns(after,before)==0
```

### TC-M4: Barrier 同步开销

| 项目 | 内容 |
|------|------|
| **设计文档引用** | `docs/runtime_performance_comprehensive_design.md` TC-M4 |
| **被测对象** | `MegaKernelBarrier` (aicpu_manager.h)，底层为 `pthread_barrier` |
| **测试方法** | 分别 init(2/4/6/8)，每线程 barrier.wait() × 10000，计时 |
| **关键指标** | per-barrier latency (ns) |
| **通过标准** | 2 线程 < 20µs; 6 线程 < 60µs |

**输出解读**:
```
=== TC-M4: MegaKernelBarrier Synchronization Overhead ===
  threads=2
  2 threads x 10000 barriers: total=15234000 ns, per-barrier=1523 ns
  [PASS] 2-thread barrier < 20us (got 1523 ns)
```

### TC-M5: 布局与伪共享验证

| 项目 | 内容 |
|------|------|
| **设计文档引用** | `docs/runtime_performance_comprehensive_design.md` TC-M5 |
| **被测对象** | `TaskEle` / `PreloadTaskInfo` / `AicLocal` / `OpCtx` 等数据结构 |
| **测试方法** | `static_assert` 编译期验证 sizeof/alignof；运行时 cacheline 分布验证；时序对比检测 false sharing (相邻 64B 对齐 vs 同 cacheline) |
| **关键指标** | cache miss rate (间接测量), false sharing 减速比 |
| **通过标准** | sizeof(TaskEle)==64; alignof==64; 64B 对齐版本快于同 cacheline 版本 |
| **覆盖热点** | **H3** (缓存一致性) |

---

## Phase 2: 端到端测试 (bench_e2e)

**源文件**: `bench_e2e.cpp`
**运行脚本**: `run_bench_e2e.sh`
**设备要求**: Ascend NPU + 完整 MegaKernel 构建

### 命令行参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--mode=e1\|e2\|r2` | e1 | 测试模式 |
| `--blockDim=N` | 24 | AICore 数量 |
| `--aicpuBlockDim=N` | 1 | AICPU 调度线程数 |
| `--reps=N` | 5 | 每个配置的重复次数 |
| `--device=N` | 0 | Ascend 设备 ID |
| `--save-baseline=FILE` | - | 保存回归基线 JSON |
| `--compare-baseline=FILE` | - | 对比回归基线 |
| `--mega-kernel-home=DIR` | `$MEGA_KERNEL_HOME` | MegaKernel 输出目录 |

### TC-E1: Tile 规模扩展性

| 项目 | 内容 |
|------|------|
| **设计文档引用** | `docs/runtime_performance_comprehensive_design.md` TC-E1 |
| **测试方法** | 固定单 matmul op，变矩阵尺寸 (M×N×K) 产生不同 tile 数: ~4 → ~16 → ~64 → ~256 → ~1024 tile；每配置重复 5 次 |
| **关键指标** | **T1** (K tiles/s), **L1** (launch µs P50/P95/P99), **L12** (E2E µs P50/P95/P99) |
| **通过标准** | 吞吐随 tile 数上升后趋平；P99 尾部增长可控 |
| **覆盖热点** | **H5**, **H6**, **H9** |

**输出解读**:
```
=== TC-E1: Tile Scale Scalability ===
  [small  (~4 tiles)] M=128 N=128 K=256 blockDim=24 reps=5
    tiles=4 ops=1 blockDim=24 launchL1=120.5 us totalE2E=350.2 us throughput=11.4 K tiles/s
  Summary: tiles=4 T1=11.42 K tiles/s
    L1 launch: mean=120.5 p50=118.3 p95=135.2 p99=140.1 us        ← L1 指标
    L12 E2E:   mean=350.2 p50=345.1 p95=380.5 p99=395.3 us         ← L12 指标
```

### TC-E2: AICore 数量扩展性

| 项目 | 内容 |
|------|------|
| **设计文档引用** | `docs/runtime_performance_comprehensive_design.md` TC-E2 |
| **测试方法** | 固定 ~256 tile (M=1024,N=1024,K=256)，变 `blockDim` (1/4/8/16/24)；每配置重复 5 次 |
| **关键指标** | **T1** (K tiles/s), **T2** (K tiles/s/core), **U1** (利用率估算) |
| **通过标准** | 吞吐随 core 数线性增长，16 核后边际递减 |
| **覆盖热点** | **H5**, **H6** |

**输出解读**:
```
=== TC-E2: AICore Count Scalability ===
  blockDim=24 reps=5
    tiles=256 ops=1 blockDim=24 launchL1=130.2 us totalE2E=2400.5 us throughput=106.6 K tiles/s
  Summary: tiles=256 T1=106.64 K tiles/s T2=4.44 K tiles/s/core
```

### TC-R2: 回归基线

| 项目 | 内容 |
|------|------|
| **设计文档引用** | `docs/runtime_performance_comprehensive_design.md` TC-R2 |
| **测试方法** | 固定 workload: matmul 1024×1024×256, blockDim=24, reps≥10 |
| **关键指标** | **T1** (K tiles/s), **L1** (µs P50/P95/P99), **L12** (µs P50/P95/P99), 回归率 (%) |
| **通过标准** | T1/L1/L12 回归均 ≤ 5% |

**保存基线**:
```bash
./tests/performance/run_bench_e2e.sh --mode=r2 --save-baseline=/tmp/baseline.json
```
输出 JSON 格式:
```json
{
  "test": "TC-R2",
  "workload": "matmul_1024x1024x256",
  "blockDim": 24,
  "aicpuBlockDim": 1,
  "tileCount": 256,
  "reps": 10,
  "metrics": {
    "T1_ktiles_per_s": 106.64,
    "L1_launch_us_mean": 130.2,
    "L1_launch_us_p50": 128.3,
    "L1_launch_us_p95": 145.2,
    "L1_launch_us_p99": 150.1,
    "L12_e2e_us_mean": 2400.5,
    "L12_e2e_us_p50": 2380.1,
    "L12_e2e_us_p95": 2550.5,
    "L12_e2e_us_p99": 2600.3
  }
}
```

**对比基线**:
```bash
./tests/performance/run_bench_e2e.sh --mode=r2 --compare-baseline=/tmp/baseline.json
```
输出:
```
  Comparison vs baseline:
    T1:  current=106.64 base=100.00 regression=+6.64% [REGRESSION]   ← >5% 标红
    L1:  current=130.2  base=128.0  regression=+1.72% [OK]
    L12: current=2400.5 base=2350.0 regression=+2.15% [OK]
```

---

## Phase 2: Profile 解析 (parse_profile)

**源文件**: `parse_profile.py`
**运行脚本**: `run_profile_parse.sh`
**设备要求**: 否 (仅解析已生成的数据文件)

### 输入文件

| 文件模式 | 来源 | 内容 |
|----------|------|------|
| `/tmp/raw_profile_{tid}.data` | 运行时设置 `ENABLE_PROFILE=ON` | AICPU trace event (每行: `phase cat name pid tid ts dur`) |
| `/tmp/raw_profile_aicore_{tid}.data` | +`ENABLE_PROFILE_AICORE` | AICore per-tile 执行指标 |

### 命令行参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--aicpu-dir=DIR` | /tmp | raw_profile_*.data 所在目录 |
| `--aicore-dir=DIR` | /tmp | raw_profile_aicore_*.data 所在目录 |
| `--test=s1\|s2\|s3\|a3\|all` | all | 运行指定测试 |
| `--chrome=FILE` | - | 输出 Chrome trace JSON |

### TC-S1: checkComplete 延迟分解

| 项目 | 内容 |
|------|------|
| **设计文档引用** | `docs/runtime_performance_comprehensive_design.md` TC-S1 |
| **解析目标** | `readCond` / `getTileTask` / `updateCheckCtx` 三个阶段的 trace event |
| **关键指标** | **L10** 分解: 各阶段 mean/P50/P95/P99 (ns), 占比 (%) |
| **数据要求** | `PROFILE_FILTER_LEVEL >= 2` (LEVEL_2 采集 checkComplete 内部事件) |
| **覆盖热点** | **H6** (逐核读 COND) |

**输出解读**:
```
=== TC-S1: checkComplete Latency Decomposition ===
  Stage                Count   Mean(ns)    P50(ns)    P95(ns)    P99(ns)   Min(ns)   Max(ns)
  ------------------------------------------------------------------------------------------
  readCond              7680        320        300        450        600        250       1500
  getTileTask           5120        180        160        280        400        120       2000
  updateCheckCtx        5120         45         40         60         90         30        500

  Total checkComplete mean: 545 ns
  readCond:      58.7%  ← MMIO 读 COND 寄存器占主导
  getTileTask:   33.0%
  updateCheckCtx: 8.3%
```

### TC-S2: doLaunch 延迟分解

| 项目 | 内容 |
|------|------|
| **设计文档引用** | `docs/runtime_performance_comprehensive_design.md` TC-S2 |
| **解析目标** | `writeTask` (含 `dc civac`) / `updateDMB` (含 `dsb sy` + `stnp`) / `computeCID` / `enqueueAIC` / `enqueueAIV` |
| **关键指标** | **L7** 分解: writeTask vs updateDMB 占比 (%), 各阶段 P50/P95/P99 (ns) |
| **数据要求** | `PROFILE_FILTER_LEVEL >= 3` |
| **覆盖热点** | **H2** (dsb sy), **H3** (dc civac) |

**输出解读**:
```
=== TC-S2: doLaunch Latency Decomposition ===
  Stage                Count   Mean(ns)   P50(ns)    P95(ns)    P99(ns)
  ----------------------------------------------------------------------
  writeTask             5120        180        160        280        400
  updateDMB             5120        350        320        500        700
  computeCID            5120         45         40         60         90

  Total doLaunch mean: 530 ns
  writeTask (dc civac):  34.0% (180 ns)
  updateDMB (dsb sy):    66.0% (350 ns)    ← dsb sy 是主要开销
  [PASS] updateDMB (dsb sy) > writeTask (cache flush) as expected
```

### TC-S3: Lazy 批量效率

| 项目 | 内容 |
|------|------|
| **设计文档引用** | `docs/runtime_performance_comprehensive_design.md` TC-S3 |
| **解析目标** | lazyTileLaunch/lazyTileEnque 事件的批次大小分布 |
| **关键指标** | **Q2** (批量大小直方图), mean batch size, 各 bin 占比 |
| **数据要求** | `PROFILE_FILTER_LEVEL >= 0` |
| **覆盖热点** | **H9** (lazy 阈值硬编码) |

**输出解读**:
```
=== TC-S3: Lazy Batch Efficiency ===
  Total batches: 512
  Mean batch size: 9.2

  Bin        Count        %
  ------------------------------
  0-1            8      1.6%
  2-4           23      4.5%
  5-9           89     17.4% #
  10-19        342     66.8% ######    ← 多数 batch=10 (接近 LAZY_MIN)
  20-49         45      8.8% #
  50+            5      1.0%
```

### TC-A3: AICore 执行延迟基线

| 项目 | 内容 |
|------|------|
| **设计文档引用** | `docs/runtime_performance_comprehensive_design.md` TC-A3 |
| **解析目标** | aic_op / aiv_op 的 per-tile execStart→execEnd 耗时 |
| **关键指标** | **L9** 分布 (P50/P95/P99 per op type), **U1** (利用率估算) |
| **数据要求** | `ENABLE_PROFILE_AICORE` |
| **覆盖热点** | L9 基线 (所有 E2E 对比的分母) |

**输出解读**:
```
=== TC-A3: AICore Execution Latency Baseline ===
  By core type:
  Type           Count   Mean(ns)   P50(ns)    P95(ns)    P99(ns)
  ----------------------------------------------------------------
  aic_op          4096       3200      3000       4500       5500
  aiv_op          8192       1500      1400       2200       3000

  By opId:
  op0             4096       3200 ns mean, P50=3000 P95=4500 P99=5500 ns

  U1 (AICore utilization estimate): 78.5%
```

---

## 用例-指标-阈值速查表

| 用例 | 运行命令 | 关键指标 | 通过阈值 | 需设备 |
|------|----------|----------|----------|:---:|
| **TC-M1** | `run_bench_runtime.sh` | T5 (ops/s) | SP/SC > 10M ops/s | 否 |
| **TC-M2** | `run_bench_runtime.sh` | ns/hash | 8B wyhash < 50ns | 否 |
| **TC-M3** | `run_bench_runtime.sh` | 开销 ns, 误差 % | 开销 < 20ns; 1ms < 15%; 10ms < 5% | 否 |
| **TC-M4** | `run_bench_runtime.sh` | per-barrier ns | 2线程 < 20µs; 6线程 < 60µs | 否 |
| **TC-M5** | `run_bench_runtime.sh` | sizeof/align, 减速比 | TaskEle==64B; 对齐快于同cacheline | 否 |
| **TC-E1** | `run_bench_e2e.sh --mode=e1` | T1, L1/L12 P50/P95/P99 | 吞吐趋平, 尾部可控 | **是** |
| **TC-E2** | `run_bench_e2e.sh --mode=e2` | T1, T2, U1 | 线性扩展, 边际递减 | **是** |
| **TC-R2** | `run_bench_e2e.sh --mode=r2 --save/compare` | T1/L1/L12 回归率 | ≤ 5% 回归 | **是** |
| **TC-S1** | `run_profile_parse.sh --test=s1` | L10 分解 (ns, %) | readCond 占主导 | 否 |
| **TC-S2** | `run_profile_parse.sh --test=s2` | L7 分解 (ns, %) | updateDMB > writeTask | 否 |
| **TC-S3** | `run_profile_parse.sh --test=s3` | Q2 批量分布 | mean ≈ LAZY_MIN | 否 |
| **TC-A3** | `run_profile_parse.sh --test=a3` | L9 P50/P95/P99, U1 | U1 > 70% | 否 |

> **注意**: TC-S1/S2/S3/A3 虽不需设备运行解析脚本，但需要先在 Ascend 设备上设置 `ENABLE_PROFILE=ON` 运行 workload，以生成 `/tmp/raw_profile_*.data` 文件。

---

## CI 集成建议

### 推荐 CI 流水线

```
Stage 1 (PR 门禁, x86_64, 2 min)
  └── run_bench_runtime.sh --quick
        ✓ 全部 PASS 才允许合入

Stage 2 (Nightly, Ascend 设备, 30 min)
  ├── run_bench_e2e.sh --mode=r2 --compare-baseline=baseline.json
  │     ✓ 回归 ≤ 5%
  ├── run_bench_e2e.sh --mode=e1
  │     └── 吞吐和延迟趋势归档
  └── run_bench_e2e.sh --mode=e2
        └── 扩展性趋势归档

Stage 3 (Weekly, Ascend 设备 + PROFILE, 60 min)
  └── 正常构建一次
        ├── ENABLE_PROFILE=ON PROFILE_FILTER_LEVEL=3 运行 matmul workload
        ├── run_profile_parse.sh (TC-S1/S2/S3)
        └── ENABLE_PROFILE=ON ENABLE_PROFILE_AICORE=ON 运行 workload
              ├── 运行 matmul workload
              └── run_profile_parse.sh --test=a3
```

### 退出码

| 退出码 | 含义 |
|--------|------|
| 0 | 全部通过 |
| 1 | 有 FAIL (bench_runtime) 或回归 > 5% (bench_e2e --compare) |
| 非 0 | 脚本/编译/运行时错误 |

### 基准数据归档

建议将 TC-R2 基线 JSON 纳入版本管理:
```
tests/performance/baselines/
  ├── device_a3_baseline.json
  └── device_a5_baseline.json
```
