# megakernel

## About

Megakernel 是一种面向 Tile 粒度的运行时系统，用于在更细粒度上挖掘算子间并行性并提升整体执行效率。该系统在编译阶段将子网或整网中的多个独立算子聚合为单个巨型 Kernel，并在运行时统一调度执行，可以显著降低算子下发开销。

用户提供 Op 级计算图后，Megakernel 可基于算子依赖语义自动构建 Tile Graph。通过在运行时解除算子级硬同步，并利用计分板机制维护 Tile 间依赖关系，Megakernel 能够形成类似 MPMD 的执行模式。

在此基础上，Megakernel 可自动构建 Tile 粒度流水线，有效降低 Kernel launch 开销，从而降低端到端时延。

### 计算模型

Megakernel 的调度粒度为 **MK Tile**——它介于整 Tensor 与 AICore 内部基本计算 Tile 之间。运行时将每个 MK Tile 下发到特定 AICore 执行，由 Callback 机制决定调度顺序。

引入 MK Tile 粒度的核心目的在于：使单个 AICore 内部可以循环执行 `copyIn → compute → copyOut`，实现数据搬移与计算的流水重叠，避免二者纯串行。若严格以 计算Tile 为调度单位，由于 Tile 调度的动态性，无法确定下一个要执行的 Tile，无法做到数据预取，导致 AICore 只能串行完成当前 Tile 的数据搬入再计算，无法挖掘片上流水并行。

在算子开发层面，MK Tile 的计算逻辑面向单个 AICore 编写，与常规 AscendC 算子的单核计算逻辑无异。区别在于：

- **调度方式**：Megakernel 以 MK Tile 为单位将任务映射到 AICore，不存在 `blockIdx`/`blockDim` 等多核索引概念。
- **入参接口**：算子接收的仍然是 Op 级的完整 Tensor 地址与 TilingData，开发者需根据当前 TileId 在计算逻辑内自行计算所需的数据地址与偏移。
- **计算逻辑**：单个 AICore 内部的计算过程与常规算子一致，无需额外适配。

## Key Features

- 将多个独立算子聚合为单个巨型 Kernel，降低 Kernel launch 开销。
- 基于算子依赖语义自动构建 Tile Graph。
- 通过 Scoreboard 管理 Tile 级依赖与同步。
- 自动构建 Tile 粒度流水线，以提升端到端效率。
- 以 MK Tile 为调度粒度，使单 AICore 内部实现数据搬移与计算的流水重叠。
- 提供 Callback 机制以支持用户自定义调度策略。
- 支持显存复用以及外部 Tensor 地址绑定。

## Architecture Overview

Megakernel 的核心执行流程如下：

1. 用户提供 Op 级计算图。
2. 系统基于依赖语义和 Tiling 信息生成 Tile Graph。
3. `LaunchPlanner` 基于 `OpGraph` 构建 `LaunchPlan`。
4. `BufferManager` 根据 `memory plan` 完成显存分配、地址绑定与数据拷贝。
5. Runtime 基于 `Callback Logic` 调度 Tile 的执行与依赖传播。

其中，几个关键抽象如下：

| 抽象 | 说明 | 关键源码 |
|---|---|---|
| `OpGraph` | 描述算子级拓扑结构及输入输出关系 | [`graph.h`](system/include/atrt/graph/graph.h) |
| `TileGraph` | 描述 Tile 级依赖关系，是运行时调度的基础 | [`tile_graph.h`](system/include/atrt/tiling/tile_graph.h) |
| `TileGraphBuilder` | 基于依赖语义和 Tiling 信息，构建 Tile 级精确依赖边；当语义缺失或边数超限时退化为保守依赖 | [`tile_graph_builder.cpp`](system/src/atrt/tiling/tile_graph_builder.cpp) |
| `LaunchPlan` | 封装运行时所需的核心元信息，包括 Tile Graph、Scoreboard、OpHandle、Callback Context 以及 Memory Plan 等 | [`launch_plan.h`](system/include/atrt/launcher/launch_plan.h) |
| `BufferManager` | 负责显存分配、数据拷贝、外部地址绑定以及 `OpHandle` 地址更新 | [`buffer_manager.h`](system/include/atrt/buffer/buffer_manager.h) |
| `Callback` | 提供可扩展调度机制，用于在 Tile 就绪、Op 开始或 Op 完成等时机插入用户自定义逻辑 | [`cb_ctx.h`](system/include/atrt/launcher/cb_ctx.h) |

## Requirements

当前版本主要面向内测环境使用，运行前需要满足以下条件：

- 已具备可用的编译环境与运行时环境。
- 可正常执行 `cmake`、`make` 以及相关设备运行时接口。
- 已完成设备侧基础环境准备。
- 已安装 `git-lfs`（`whl/` 下的 `triton_ascend` wheel 通过 Git LFS 管理）。首次 clone 后请执行 `git lfs install && git lfs pull --include="whl/*.whl"`；若遗漏，`source set_env.sh` 会自动检测到 LFS 指针文件并打印对应发行版的安装命令。

> 当前内测环境下，仍需执行额外的设备初始化步骤；理论上在产品化后不再需要用户手动执行该流程。

AICPU manager 和 callback 默认使用 CANN 自带的 HCC 编译器及 sysroot，
不再要求安装 `/home/gcc-10.3.0-home/`。Host 库使用 CMake 选择的普通 C++ 编译器。
从旧构建目录升级时请执行一次 `bash build.sh -c -p A3`，清除缓存的旧编译器与 callback 产物。
工具链约定见 [调度设计与构建说明](docs/static_schedule.md#构建与工具链)。

## Quick Start

### 编译

```bash
# 设置 Ascend 工具链环境，当前仅测试了9.0.0环境(其余环境算子内打印功能、头文件路径不同)
source /home/cann/9.0.0/cann/set_env.sh

# 编译与安装
cmake -S . -B build
cmake --build build -j
cmake --install build
```

### 环境准备

```bash
export DEVICE_ID=2 # 任意设备号均可
bash prepare.sh    # 配置设备，通常仅需执行一次；若配置被其他用户覆盖，则需要重新执行
```

### 执行样例

该样例由两个 Matmul 算子组成：`(A * B) * W = C`，并测试了不同权重复用同一子网的功能；

```bash
./build/examples/matmul
```

若程序正常执行，预期可看到类似如下输出：

```text
TileGraph: nodes=48 edges=128
Op summary: op0=16 op1=32
Nodes:
  id=0 op=0 tile=0
  id=1 op=0 tile=1
  ...
  id=16 op=1 tile=0
  id=17 op=1 tile=1
  ...
Edges (max 200):
  0 -> 16 origin=exact
  1 -> 16 origin=exact
  ...
open op: ./operators/matmul/matmul.o # Megakernel 日志信息
Succeeded # 第一次子网，测试通过
Succeeded # 子网权重更新后，测试通过
```

输出说明如下：

- `Nodes`：表示每个 Op 被拆分后的 Tile 集合。
- `Edges`：表示 Tile 之间的依赖关系。
- `0 -> 16 origin=exact`：表示编号为 `16` 的 Tile 依赖编号为 `0` 的 Tile。

`exact` 表示该依赖是基于依赖语义构建出的精确依赖关系。若缺少依赖语义信息，系统将退化为 Op 级粗粒度依赖，用`cons`表示，即消费者 Op 依赖生产者 Op 的所有 Tile。

## End-to-End Example

以下以一个由两个 Matmul 构成的子网为例，展示 Megakernel 的完整使用流程：

```text
(A * B) * W = Result
```

完整代码见 [`examples/matmul.cpp`](examples/matmul.cpp)。

### 1. Runtime 初始化

通过 ACL 接口初始化设备与流，推荐使用 `CHECK_ACL` 宏进行错误检查：

```cpp
const char* devIdEnv = std::getenv("DEVICE_ID");
int32_t deviceId = devIdEnv ? std::stoi(devIdEnv) : 0;
aclrtStream stm = nullptr;

MK_ASSERT(ACL_ERROR_NONE == aclInit(nullptr));
MK_ASSERT(ACL_ERROR_NONE == aclrtSetDevice(deviceId));
MK_ASSERT(ACL_ERROR_NONE == aclrtCreateStream(&stm));
```

### 2. 构建 OpGraph

子图由 `Tensor` 和 `OpNode` 两类核心对象构成：

- `Tensor`：由 `name` 和 `TensorDesc` 组成，用于描述张量的形状、数据类型、Layout 等信息。
- `OpNode`：由 `name`、`type`、`inputs` 和 `outputs` 组成，其中 `type` 表示算子类型，例如 `matmul`。

子网组装由 `GraphBuilder` 负责，主要接口如下：

- `GraphBuilder.addTensor("tensor_name", TensorDesc)`：添加 Tensor。
- `GraphBuilder.buildOpGraph()`：生成 `OpGraph`，供后续阶段使用。
- `ops::OpType(gb, inputs)`：添加算子，如`ops::Matmul(gb, {aId, bId});`，该接口会自动创建`output`。
- `ops::OpType(gb, inputs, outputs)`：添加算子，如`ops::MatmulOu(gb, {aId, bId}, {cId})`，由用户自己指定`output`。

注：[算子注册](#operator-development)

### [TODO:tensorDesc:调用torch的tensor]
### [TODO:graph 的 cache 和 update]

```cpp
GraphBuilder gb;
TensorDesc inputA = TensorDesc::make({128, 256}, DType::BF16);
TensorDesc inputB = TensorDesc::make({256, 128}, DType::BF16);
TensorDesc weight = TensorDesc::make({128, 256}, DType::BF16).storage(TensorStorageKind::External);

int aId = gb.addTensor("A", inputA);
int bId = gb.addTensor("B", inputB);
int weightId = gb.addTensor("weight", weight);

auto mm1 = ops::Matmul(gb, {aId, bId});
auto mm1Out = mm1.output();

auto mm2 = ops::Matmul(gb, {mm1Out, weightId});
auto result = mm2.output();

OpGraph graph = gb.buildOpGraph();
```

### 3. 生成 LaunchPlan

该步骤由 `LaunchPlanner` 基于 `OpGraph` 生成 `LaunchPlan`，其主要内容包括：

- `tile graph`：记录 Tile 间依赖关系。
- `scoreboard`：管理 Tile 间同步。
- `callback ctx`：序列化后的 Tile Graph、Scoreboard 以及调度元信息。
- `OpHandle`：封装指令队列、参数信息等运行时元数据。
- `memory plan`：管理 `OpGraph` 的显存复用关系，通过偏移描述复用布局，此时尚未分配实际地址。
- 其他运行时元数据。

注：[Callback注册](#callback-development)

### [TODO:plan名字修改，考虑rtInfo等等]

```cpp
LaunchPlanner planner;
auto plan = planner.buildLaunchPlan<mk::callbacks::PrintCtx>(graph);

// 可选：打印 Tile Graph 信息用于调试
TileGraphDumpOptions opts;
opts.maxEdges = 200;
mk::dumpTileGraph(plan.tileGraph, std::cout, opts);

// 填充自定义 Context 字段（BaseCtx 字段由系统自动填充）
plan.ctx.totalTiles = 0;
```

也可以将默认已完成 Tile Graph 优化的 `plan.tileGraph` 按 Op 粒度导出为
Graphviz DOT：

```cpp
#include <fstream>

// 保留 opGraph 可在节点上同时显示 Op 的 name/type。
auto opGraph = graph;
auto plan = planner.buildLaunchPlan<mk::callbacks::PrintCtx>(opGraph);

std::ofstream dotFile("tile_graph.dot");
mk::TileGraphDotOptions dotOpts;
dotOpts.showHiddenEdges = true;
mk::dumpTileGraphDot(opGraph, plan.tileGraph, dotFile, dotOpts);
```

```bash
dot -Tsvg tile_graph.dot -o tile_graph.svg
```

DOT 视图会将普通 Tile 按 `opId` 聚合，节点上显示 `opName` ，
并在边上标识 `precision`、`conservative` 和 `hidden` 语义及被聚合的
Tile 边数。
虚节点不按其共同的 `UINT16_MAX` opId 聚合，而是使用 Tile Graph 中的全局
node index 作为实例标识，因此多个虚节点及其连边会分别展示。若只有
`LaunchPlan`，也可调用 `mk::dumpTileGraphDot(plan.tileGraph, dotFile, dotOpts)`，
此时节点仅显示 opId 和 Tile 数。

### 4. 准备数据与显存管理

显存管理由 `BufferManager` 负责，包括显存分配、数据拷贝与地址更新等操作，主要接口如下：

- `allocate()`：根据 `memory plan` 分配显存。
- `copyToTensor(id/name, hostPtr)`：将 Host 侧输入数据拷贝到 Megakernel 管理的对应 Tensor 地址。
- `updateTensorAddress(id/name, devPtr)`：将外部管理的设备地址绑定到 Megakernel 的对应 Tensor。
- `bindOpHandles()`：将实际地址信息绑定到 `OpHandle` 中。

对于标记为 `External` 的 Tensor（如权重），需先在设备侧分配内存并拷入数据，再通过 `updateTensorAddress` 绑定：

```cpp
// 准备 Host 侧数据
std::vector<bfloat16> hostA(128 * 256), hostB(256 * 128), hostWeight(128 * 256), hostResult(128 * 256);
for (int i = 0; i < 128 * 256; i++) {
    hostA[i] = (bfloat16)1;
    hostB[i] = (bfloat16)2;
    hostWeight[i] = (bfloat16)1;
}

// 为外部 Tensor 在设备侧分配内存并拷入数据
void *weightPtr;
MK_ASSERT(ACL_ERROR_NONE == aclrtMalloc(&weightPtr, 256 * 128 * 2, ACL_MEM_MALLOC_HUGE_FIRST));
MK_ASSERT(ACL_ERROR_NONE == aclrtMemcpy(weightPtr, 256 * 128 * 2, hostWeight.data(), 256 * 128 * 2,
                       aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));

// 显存管理
BufferManager bufferManager(plan);
bufferManager.allocate();                        // 分配显存
bufferManager.copyToTensor("A", hostA.data());   // 提供输入
bufferManager.copyToTensor("B", hostB.data());   // 提供输入
// A * B = tmpTensor, 中间结果由框架自动管理，无需用户显式处理
bufferManager.updateTensorAddress("weight", weightPtr); // 绑定外部地址
bufferManager.bindOpHandles();                   // 将地址绑定到 OpHandle
```

### 5. 启动执行并获取结果

通过 `aclrtLaunchMega` 启动 Megakernel 执行。该接口的关键参数包括：

- `opHandles`：运行时 Op 元数据数组。
- `blockDim`：使用的 AICore 数量。
- `aicpuBlockDim`：AICPU 调度器使用的 CPU 数量。
- `aicpuStream`：执行流。
- `cb`：Callback 动态链接库路径，需包含 `cbFunc` 作为入口函数名。
- `cbCtx` / `cbCtxSize`：传给 `cbFunc` 的序列化上下文数据。

```cpp
MK_ASSERT(ACL_ERROR_NONE == aclrtLaunchMega(plan.opHandles.data(), plan.opHandles.size(), 24, 1, stm,
        "./output/libprint_callback.so",
        plan.serializedCbCtx.data(), plan.serializedCbCtx.size(), 0));

MK_ASSERT(ACL_ERROR_NONE == aclrtSynchronizeStream(stm));

bufferManager.copyFromTensor(result, hostResult.data()); // 获取输出
```

### 6. 子网复用

Megakernel 支持在同一个 `LaunchPlan` 上更新外部 Tensor 的地址，从而复用已构建的子网。仅需重新绑定外部地址并更新 `OpHandle`：

```cpp
// 准备新权重
std::vector<bfloat16> hostWeight1(128 * 256);
for (int i = 0; i < 128 * 256; i++) {
    hostWeight1[i] = (bfloat16)0.5;
}

void *weight1Ptr;
MK_ASSERT(ACL_ERROR_NONE == aclrtMalloc(&weight1Ptr, 256 * 128 * 2, ACL_MEM_MALLOC_HUGE_FIRST));
MK_ASSERT(ACL_ERROR_NONE == aclrtMemcpy(weight1Ptr, 256 * 128 * 2, hostWeight1.data(), 256 * 128 * 2,
                       aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));

// 更新权重地址并重新绑定
bufferManager.updateTensorAddress("weight", weight1Ptr);
bufferManager.bindOpHandles();

// 再次执行
MK_ASSERT(ACL_ERROR_NONE == aclrtLaunchMega(plan.opHandles.data(), plan.opHandles.size(), 24, 1, stm,
        "./output/libprint_callback.so",
        plan.serializedCbCtx.data(), plan.serializedCbCtx.size(), 0));

MK_ASSERT(ACL_ERROR_NONE == aclrtSynchronizeStream(stm));

bufferManager.copyFromTensor(result, hostResult.data());
```

### 7. 清理

```cpp
MK_ASSERT(ACL_ERROR_NONE == aclrtDestroyStream(stm));
MK_ASSERT(ACL_ERROR_NONE == aclrtResetDevice(deviceId));
aclFinalize();
```

## Extension Guide

### Operator Development

算子应存放在 `operators` 目录下。

一个标准的算子目录结构示例如下（完整示例见 [`operators/matmul/`](operators/matmul/)）：

```text
matmul/
├── CMakeLists.txt
├── kernel
│   ├── matmul.cpp       # Tile Op 的计算逻辑实现
│   └── matmul.h
├── register_matmul.cpp  # Op 的 TilingFunc 与依赖语义实现
└── register_matmul.h    # TilingData 定义与注册接口
```

#### `register_matmul.h`

完整代码见 [`operators/matmul/register_matmul.h`](operators/matmul/register_matmul.h)。

```cpp
namespace mk::operators {

struct MatmulOpArgs {
    uint64_t M, N, K; // 输入/输出张量形状
    uint64_t TM, TN;  // 输出 Tile 的形状
};

} // namespace mk::operators

MK_DECLARE_OP(Matmul);
```

#### `register_matmul.cpp`

完整代码见 [`operators/matmul/register_matmul.cpp`](operators/matmul/register_matmul.cpp)。

##### 依赖语义描述

依赖语义的描述基于 `AxisMap` 机制（定义见 [`tile_spec.h`](system/include/atrt/graph/tile_spec.h)）：通过为每个输出 Tile 的每个输入轴声明一个映射，系统可以推导出 Tile 级的精确依赖关系。`AxisMap` 支持以下映射类型：

| 映射类型 | 工厂函数 | 语义 |
|---|---|---|
| **Dim** | `axismap::dim("name")` | 该输入轴与输出 Tile 的某个 `tileDim` 同步划分。Tile `(m, n)` 在该轴上只读取第 `name` 维对应的那个分片 |
| **All** | `axismap::all()` | 该输入轴整条被读取，不随 Tile 坐标变化。所有 Tile 在该轴上读取相同数据 |
| **Slice** | `axismap::slice(lo, hi)` | 该输入轴读取固定的区间 `[lo, hi)`，不随 Tile 坐标变化 |
| **Offset** | `axismap::offset("name", off)` | 类似 Dim，但在 Tile 索引基础上增加一个常量偏移 `off`。适用于输入与输出的 Tile 划分不对齐但有固定偏移的场景 |
| **Affine** | `axismap::affine(expr)` | 通用仿射表达式映射（定义见 [`affine.h`](system/include/atrt/graph/affine.h)），`expr` 由 `dim(i)`、`sym(i)`、`cst(v)`、`add()`、`mul()`、`floordiv()`、`mod()` 组合而成，可描述任意线性划分关系 |
| **Affine（双表达式）** | `axismap::affine(loExpr, hiExpr)` | 用两个仿射表达式分别描述读取区间的下界与上界 |
| **DataDependent** | `axismap::dataDep()` | 数据依赖的索引方式（如 Gather），无法静态确定读取范围。系统会退化为保守依赖 |

如果某个算子的依赖语义无法通过上述方式表达，或者在调试阶段暂不考虑构建细粒度 Tile 依赖，可以调用 `op.coarse()` 描述粗粒度依赖。在这种模式下，系统默认令消费者 Op 依赖其前序生产者 Op 的所有 Tile，以保证结果正确性。

```cpp
mk::SchemaBuilder defineMatmulSchema() {
    using namespace mk;
    auto op = schemaBuilder("Matmul").inputs("A", "B").outputs("C");
    op.output("C").like(op.input("A")).shape({dim("A", 0), dim("B", 1)});
    // op.coarse();
    op.outputTile("C")
        .tileDims("m", "n")
        .reads("A", {axismap::dim("m"), axismap::all()})
        .reads("B", {axismap::all(), axismap::dim("n")});
    return op;
}
```

上述代码通过 `SchemaBuilder` 描述了 `Matmul` 算子的完整语义，可分为三个部分：

**1. 输入输出声明与形状推导**

```cpp
auto op = schemaBuilder("Matmul").inputs("A", "B").outputs("C");
op.output("C").like(op.input("A")).shape({dim("A", 0), dim("B", 1)});
```

- `inputs("A", "B")` / `outputs("C")`：声明算子有两个输入 `A`、`B` 和一个输出 `C`。
- `op.output("C").like(op.input("A"))`：输出 `C` 继承输入 `A` 的 dtype 和 layout。
- `.shape({dim("A", 0), dim("B", 1)})`：声明 `C` 的形状为 `[A.shape[0], B.shape[1]]`，即 `[M, N]`。`dim("A", 0)` 是一个符号表达式，在 LaunchPlanner 处理时根据实际 TensorDesc 求值。

**2. 输出 Tile 划分**

```cpp
op.outputTile("C")
    .tileDims("m", "n")
```

声明输出 `C` 沿两个维度进行 Tile 划分，分别命名为 `m` 和 `n`。结合 `TilingFunc` 返回的 TileSize，系统将确定每个维度的 Tile 数量。例如 `C` 形状为 `[128, 128]`，TileSize 为 `[32, 32]`，则 `m` 方向有 4 个 Tile，`n` 方向有 4 个 Tile，共 16 个 Tile。

**3. Tile 级依赖语义**

```cpp
    .reads("A", {axismap::dim("m"), axismap::all()})
    .reads("B", {axismap::all(), axismap::dim("n")});
```

声明每个 Tile 对输入的读取范围，即 Tile 间的依赖关系：

- `reads("A", {axismap::dim("m"), axismap::all()})`：位置为 `(m, n)` 的 Tile 需要读取输入 `A` 的第 `m` 行（沿第 0 维按 Tile 索引 `m` 划分）、所有列（`axismap::all()` 表示整条轴）。这意味着 `A` 的第 `m` 行只会被 `m` 相同的 Tile 依赖。
- `reads("B", {axismap::all(), axismap::dim("n")})`：位置为 `(m, n)` 的 Tile 需要读取输入 `B` 的所有行、第 `n` 列。`B` 的第 `n` 列只会被 `n` 相同的 Tile 依赖。

基于上述声明，`TileGraphBuilder`（[`tile_graph_builder.cpp`](system/src/atrt/tiling/tile_graph_builder.cpp)）会计算每个生产者 Tile 的写入区间与消费者 Tile 的读取区间，仅当两者在所有轴上存在重叠时才建立依赖边（`EdgeOrigin::Exact`）。例如，当 `Matmul` 作为生产者 Op 时，其输出 Tile `(m, n)` 只会使依赖同一 `m` 或同一 `n` 的下游 Tile 就绪，而非使下游 Op 的所有 Tile 就绪。若算子未声明依赖语义（调用了 `op.coarse()`）或精确边数超过上限，系统将退化为保守依赖（`EdgeOrigin::Conservative`），即消费者 Op 依赖生产者 Op 的所有 Tile。

##### `TilingFunc` 定义

`TilingFunc` 根据输入输出张量的 `shape`、`dtype`、`layout` 等信息计算合适的 Tiling 参数。

`TilingFunc` 的入参需要符合固定接口约定，即必须由 `OpTilingContext` 和 `TilingData` 构成：

- `TilingData`：由用户结合具体算子实现自定义的数据结构，并由 `TilingFunc` 负责填充。
- `OpTilingContext`：由系统自动构建的上下文信息，包含算子类型、输入输出张量信息（`inputs` / `outputs`）以及用户自定义属性接口（`attrs`）。

返回值类型为 `std::vector<mk::TileSize>`，每个元素对应一个输出的 Tile 划分。`TileSize` 的定义如下：

```cpp
struct TileSize {
    std::string outputName;  // 对应的输出名称，需与 schema 中声明的输出名一致
    std::variant<
        std::vector<int64_t>,              // Regular: 所有 Tile 尺寸相同
        std::vector<std::vector<int64_t>>  // Irregular: 每个 Tile 尺寸可不同
    > sizes;
};
```

其中 `sizes` 支持两种模式：

- **Regular**（`vector<int64_t>`）：每个 Tile 维度对应一个固定尺寸，所有 Tile 大小相同。例如 `sizes = {32, 32}` 表示所有 Tile 在 `m` 方向为 32、`n` 方向为 32。系统按 `dimExtent / tileSize` 计算每个维度的 Tile 数量，最后一个 Tile 若不足一个完整 Tile 则自动截断。

- **Irregular**（`vector<vector<int64_t>>`）：每个 Tile 维度下显式列出每个 Tile 的大小，适用于各 Tile 尺寸不一致的场景。`sizes` 的外层 `vector` 对应输出 Tensor 的各个维度，内层 `vector` 列出该维度下从低地址到高地址依次排列的 Tile 大小。系统会按用户指定的顺序依次分配偏移量，构建每个 Tile 的 `TileSpan{offset, extent}`。

该信息将被 `LaunchPlanner` 用于后续的 Tile Graph 构建。

**Regular 示例**

```cpp
std::vector<mk::TileSize> MatmulTilingFunc(
    const OpTilingContext &ctx,
    MatmulOpArgs &tilingData) {
    tilingData.M = ctx.inputs[0].shape[0];
    tilingData.N = ctx.inputs[1].shape[1];
    tilingData.K = ctx.inputs[1].shape[0];
    tilingData.TM = 32;
    tilingData.TN = 32;
    std::vector<int64_t> sizes = {tilingData.TM, tilingData.TN};

    return {{"C", sizes}};
}
```

**Irregular 示例**

当输出形状不能被 Tile 尺寸整除时，可使用 Irregular 模式显式指定每个 Tile 的大小。以下示例中，输出 `C` 形状为 `[100, 100]`，`m` 和 `n` 方向各有 4 个 Tile，前 3 个为 32，最后一个为 4：

```cpp
std::vector<mk::TileSize> MatmulTilingFunc(
    const OpTilingContext &ctx,
    MatmulOpArgs &tilingData) {
    tilingData.M = ctx.inputs[0].shape[0]; // 100
    tilingData.N = ctx.inputs[1].shape[1]; // 100

    // m 方向: [32, 32, 32, 4]，共 4 个 Tile
    // n 方向: [32, 32, 32, 4]，共 4 个 Tile
    // 合计 4 × 4 = 16 个 Tile
    std::vector<std::vector<int64_t>> sizes = {
        {32, 32, 32, 4},
        {32, 32, 32, 4}
    };

    return {{"C", sizes}};
}
```

Irregular 模式下，依赖构建同样基于每个 Tile 的实际 `TileSpan` 做区间重叠判定，因此边缘 Tile 虽然尺寸较小，依赖关系仍然精确。

#### 算子注册

算子注册分为声明与定义两步（宏定义见 [`op_macros.h`](system/include/atrt/registry/op_macros.h)）：

**声明（`MK_DECLARE_OP`）**

在头文件中调用 `MK_DECLARE_OP(Name)`，该宏会在 `mk::ops` 命名空间下生成两个内联函数：

- `ops::Name(gb, inputs, name, attrs)`：添加算子并自动创建输出 Tensor。
- `ops::Name(gb, inputs, outputs, name, attrs)`：添加算子并由用户指定输出 Tensor。

入参说明：

| 参数 | 类型 | 说明 |
|---|---|---|
| `Name` | 标识符 | 算子名称，如 `Matmul`。必须与 `MK_DEFINE_OP` 的 `Name` 严格一致 |

生成的函数入参：

| 参数 | 类型 | 说明 |
|---|---|---|
| `gb` | `GraphBuilder&` | 图构建器引用 |
| `inputs` | `const vector<int>&` | 输入 Tensor ID 列表 |
| `outputs` | `const vector<int>&` | 输出 Tensor ID 列表 |
| `name` | `const string&` | 算子实例名，默认为 `#Name` |
| `attrs` | `const OpAttributes&` | 算子属性，默认为空 |

```cpp
MK_DECLARE_OP(Matmul);
// 等价于在 mk::ops 命名空间下声明了:
//   OpResult Matmul(GraphBuilder& gb, const vector<int>& inputs, ...);
//   OpResult Matmul(GraphBuilder& gb, const vector<int>& inputs, const vector<int>& outputs, ...);
```

**定义（`MK_DEFINE_OP`）**

在 `.cpp` 文件中调用 `MK_DEFINE_OP` 完成算子的静态注册，入参如下：

| 参数 | 类型 | 说明 |
|---|---|---|
| `Name` | 标识符 | 算子名称，必须与 `MK_DECLARE_OP` 的 `Name` 严格一致 |
| `TilingData` | 类型 | 用户自定义的 Tiling 数据结构，必须满足 trivially copyable 约束 |
| `schemaFunc` | 函数 | 返回 `SchemaBuilder` 的无参函数，定义算子的输入输出、形状推导与依赖语义 |
| `tilingFunc` | 函数 | 签名为 `vector<TileSize>(const OpTilingContext&, TilingData&)` 的 Tiling 函数 |
| `KernelMeta{...}` | 花括号初始化 | 设备侧内核元信息，包含以下字段：`kernelName`（内核名称）、`libraryPath`（`.o` 文件路径）、`tileOpType`（`TileOpTypeCube` / `TileOpTypeVector` / `TileOpTypeMix`） |

### [TODO:.o自动填写]

### [TODO:tiled_matmul这个名字不能重复,callback需要管理的]

```cpp
MK_DEFINE_OP(Matmul, 
    mk::operators::MatmulOpArgs, 
    mk::operators::defineMatmulSchema, 
    mk::operators::MatmulTilingFunc, 
    {
        "tiled_matmul",           // kernelName: 设备侧内核函数名
        "./output/matmul.o",      // libraryPath: 编译后的 .o 文件路径
        mk::TileOpTypeCube,       // tileOpType: 算子计算类型
    }
);
```

> 注意：`MK_DEFINE_OP` 必须放置在任何命名空间之外（文件作用域），以保证静态注册的正确执行。


### Callback Development

`Callback` 开发分为两部分：

- `Callback Logic`：用户自定义的调度逻辑。
- `Callback Context`：用户自定义调度逻辑所需的上下文数据。

#### `Callback Logic`

`Callback` 调度逻辑支持以下三个自定义接口：

完整示例见 [`callbacks/print_callback.cpp`](callbacks/print_callback.cpp) 与 [`callbacks/default_callback.cpp`](callbacks/default_callback.cpp)。

- `opPrepare`：在某个 `Op` 开始下发 Tile 之前执行，每个 `Op` 仅调用一次。
  - `opId`：当前 Op 的索引。用户可结合内置元数据，通过 `opId` 获取 Op 类型等信息。
  - `callbackCtx`：默认上下文对象。

- `tileReady`：在某个 Tile 就绪时执行，每个 Tile 仅调用一次。
  - `callbackCtx`：默认上下文对象。
  - `std::vector<mk::Tile>& readyTiles`：基于依赖关系判定为已就绪的 Tile 集合（输入）。
  - `std::vector<mk::Tile>& launchTiles`：基于自定义调度逻辑选定的待下发 Tile 集合（输出）。
  - `std::vector<mk::Tile>& completeTiles`：基于自定义调度逻辑判定为无需执行、但需要传播依赖的 Tile 集合（输出）。这些 Tile 无需提交给计算单元执行，可直接执行解依赖操作。

- `opComplete`：在某个 `Op` 的所有 Tile 执行完成后调用，每个 `Op` 仅调用一次。
  - `opId`：当前 Op 的索引。
  - `callbackCtx`：默认上下文对象。

#### `Callback Context`

`Callback Context` 用于保存自定义调度逻辑所需的数据。用户定义的 Context 必须继承 `CbCtxBase`，并在此基础上扩展额外字段。

完整示例见 [`callbacks/print_callback.h`](callbacks/print_callback.h)。

```cpp
struct PrintCtx: CbCtxBase {
    uint32_t totalTiles{0};

    size_t serializedSize() const {
        size_t cursor = CbCtxBase::serializedSize();
        cursor += sizeof(uint32_t);
        return cursor;
    }

    std::vector<uint8_t> serialize() const {
        std::vector<uint8_t> blob = CbCtxBase::serialize();
        size_t cursor = CbCtxBase::serializedSize();
        blob.resize(serializedSize(), 0);
        std::memcpy(blob.data() + cursor, &totalTiles, sizeof(uint32_t));
        return blob;
    }

    bool deserialize(const void *rawCtx) {
        if (!CbCtxBase::deserialize(rawCtx)) {
            return false;
        }
        const auto *bytes = static_cast<const uint8_t*>(rawCtx);
        size_t cursor = CbCtxBase::serializedSize();
        totalTiles = *reinterpret_cast<const uint32_t*>(bytes + cursor);
        return true;
    }
};
```

用户定义的 Context 必须提供以下三个成员函数：

- `serializedSize()`：返回序列化后的总大小。
- `serialize()`：将 Context 序列化为字节数组，用于从 Host 侧传输到 Device 侧。
- `deserialize(const void* rawCtx)`：从原始字节流中恢复 Context 内容。

上述接口用于支持 Callback Context 在 Host 与 Device 之间的拷贝与重建。

## TODOs

### README TODO
- 补充计算逻辑开发中的命名规范，例如 `__global__ kernel()`、`kernel_impl(...)` 等约定。

### FRAMEWORK TODO
- 评估是否将 `bindOpHandles()` 自动集成到 `allocate()` 和 `updateTensorAddress()` 中。
- 评估是否对 `aclrtLaunchMega` 提供更高层封装。


## PROFILE

# 1. 正常编译一次（profiling 打点始终包含在产物中）
bash build.sh -c

# 2. 运行 workload 时开启 profiling
ENABLE_PROFILE=ON ENABLE_PROFILE_AICORE=ON PROFILE_FILTER_LEVEL=3 <workload command>

# 3. 在 host 代码中（megakernel.cpp 已有打点，无需额外修改）
#    如需新增打点：
#    HOST_PROF_BEGIN_L(my_stage, 2)
#    ... code ...
#    HOST_PROF_END_L(my_stage, 2)

# 4. 程序入口处初始化、退出处 dump（aclrtLaunchMega 已自动处理）
#    HOST_PROF_INIT(1000000)  // 1M events ~ 88MB
#    ...
#    HOST_PROF_DUMP()

# 5. 运行后解析
bash tools/profile/mega_profile.sh
或
python3 tools/profile/host_to_json.py --data_path /tmp --analyze

# 6. 用 MindStudio / Perfetto / chrome://tracing 打开 mk_host_profile_*.json


# 运行megakernel

## 一，跑单算子

### 1，确认A3还是A5环境
build.sh中
A3环境：PLATFORM="${PLATFORM:-A3}"
A5环境：PLATFORM="${PLATFORM:-A5}"

A5 141.61.33.153容器：  glm5.1-xp

### 2，编译
source ./set_env.sh 
bash ./build.sh -c

编译有问题：
set_env.sh中改一下SHMEM_HOME_PATH="${SHMEM_HOME_PATH:-/home/l00586294/shmem/install}"

### 3，将编好的包上传到cann中
bash ./install.sh 

### 4，运行
./build/examples/operators/gather_v2_exe

## 二，跑megakernel整网
python examples/models/glm_5_2/test_forward.py device_id=1
或
python examples/models/qwen3-30B/test_forward.py


## 三，跑数据统计
bash ci/pipeline.sh tp=4 deviceid=12,13,14,15 build
export SGLANG_NPU_DIR = /home/../sglang
bash ci/pipeline.sh tp=4 deviceid=12,13,14,15 perf
