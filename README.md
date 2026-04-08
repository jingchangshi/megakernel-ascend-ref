# megakernel

## About

Megakernel 是一种面向 Tile 粒度的运行时系统，用于在更细粒度上挖掘算子间并行性并提升整体执行效率。该系统在编译阶段将子网或整网中的多个独立算子聚合为单个巨型 Kernel，并在运行时统一调度执行。

用户提供 Op 级计算图后，Megakernel 可基于算子依赖语义自动构建 Tile Graph。通过在运行时解除算子级硬同步，并利用计分板机制维护 Tile 间依赖关系，Megakernel 能够形成类似 MPMD 的执行模式。

在此基础上，Megakernel 可自动构建 Tile 粒度流水线，有效降低 Kernel launch 开销，从而降低端到端时延。

## Key Features

- 将多个独立算子聚合为单个巨型 Kernel，降低 Kernel launch 开销。
- 基于算子依赖语义自动构建 Tile Graph。
- 通过 Scoreboard 管理 Tile 级依赖与同步。
- 自动构建 Tile 粒度流水线，以提升端到端效率。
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

- `OpGraph`：描述算子级拓扑结构及输入输出关系。
- `TileGraph`：描述 Tile 级依赖关系，是运行时调度的基础。
- `LaunchPlan`：封装运行时所需的核心元信息，包括 Tile Graph、Scoreboard、OpHandle、Callback Context 以及 Memory Plan 等。
- `BufferManager`：负责显存分配、数据拷贝、外部地址绑定以及 `OpHandle` 地址更新。
- `Callback`：提供可扩展调度机制，用于在 Tile 就绪、Op 开始或 Op 完成等时机插入用户自定义逻辑。

## Requirements

当前版本主要面向内测环境使用，运行前需要满足以下条件：

- 已具备可用的编译环境与运行时环境。
- 可正常执行 `cmake`、`make` 以及相关设备运行时接口。
- 已完成设备侧基础环境准备。

> 当前内测环境下，仍需执行额外的设备初始化步骤；理论上在产品化后不再需要用户手动执行该流程。

## Quick Start

### 编译

```bash
cmake -S . -B build
cmake --build build
cmake --install build
```

### 环境准备

```bash
export DEVICE_ID=2 # 任意设备号均可
bash prepare.sh    # 配置设备，通常仅需执行一次；若配置被其他用户覆盖，则需要重新执行
```

### 执行样例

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
Succeeded # 结果校验通过
Succeeded # 结果校验通过
```

输出说明如下：

- `Nodes`：表示每个 Op 被拆分后的 Tile 集合。
- `Edges`：表示 Tile 之间的依赖关系。
- `0 -> 16 origin=exact`：表示编号为 `16` 的 Tile 依赖编号为 `0` 的 Tile。

`exact` 表示该依赖是基于依赖语义构建出的精确依赖关系。若缺少依赖语义信息，系统将退化为 Op 级粗粒度依赖，即消费者 Op 依赖生产者 Op 的所有 Tile。

## End-to-End Example

以下以一个由两个 Matmul 构成的子网为例，展示 Megakernel 的完整使用流程：

```text
(A * B) * W = Result
```

### Runtime 初始化

```cpp
const char* devIdEnv = std::getenv("DEVICE_ID");
int32_t deviceId = devIdEnv ? std::stoi(devIdEnv) : 0;
aclInit(nullptr);
aclrtSetDevice(deviceId);
aclrtStream stm = nullptr;
aclrtCreateStream(&stm);
```

### 注册算子

```cpp
mk::operators::registerMatmulOp();
```

### 构建 OpGraph

子图由 `Tensor` 和 `OpNode` 两类核心对象构成：

- `Tensor`：由 `name` 和 `TensorDesc` 组成，用于描述张量的形状、数据类型、Layout 等信息。
- `OpNode`：由 `name`、`type`、`inputs` 和 `outputs` 组成，其中 `type` 表示算子类型，例如 `matmul`。

子网组装由 `GraphBuilder` 负责，主要接口如下：

- `addTensor("tensor_name", TensorDesc)`：添加 Tensor。
- `addOpWithShapeInfer(type, "name", inputs)`：添加 Op，并自动创建输出 Tensor。
- `addOp(type, name, inputs, outputs)`：添加 Op，并显式指定输出 Tensor。
- `getInputFromOpId(opId)` / `getOutputFromOpId(opId)`：获取指定 Op 的输入或输出 Tensor 索引。
- `buildOpGraph()`：生成 `OpGraph`，供后续阶段使用。

```cpp
GraphBuilder gb; // 声明 Op Graph 构建器
TensorDesc inputA = TensorDesc::rowMajor({128, 256}, DType::F16, MemoryPool::Recyclable);
TensorDesc inputB = TensorDesc::rowMajor({256, 128}, DType::F16, MemoryPool::Recyclable);
TensorDesc weight = TensorDesc::externalRowMajor({128, 256}, DType::F16);

int aId = gb.addTensor("A", inputA);
int bId = gb.addTensor("B", inputB);
int weightId = gb.addTensor("weight", weight);

int mm1 = gb.addOpWithShapeInfer("matmul", "mm1", {aId, bId});
int outId = gb.getOutputFromOpId(mm1);

int mm2 = gb.addOpWithShapeInfer("matmul", "mm2", {outId, weightId});
int result = gb.getOutputFromOpId(mm2);

OpGraph graph = gb.buildOpGraph();
```

### 生成 LaunchPlan

该步骤由 `LaunchPlanner` 基于 `OpGraph` 生成 `LaunchPlan`，其主要内容包括：

- `tile graph`：记录 Tile 间依赖关系。
- `scoreboard`：管理 Tile 间同步。
- `callback ctx`：序列化后的 Tile Graph、Scoreboard 以及调度元信息。
- `OpHandle`：封装指令队列、参数信息等运行时元数据。
- `memory plan`：管理 `OpGraph` 的显存复用关系，通过偏移描述复用布局，此时尚未分配实际地址。
- 其他运行时元数据。

```cpp
LaunchPlanner planner;
auto plan = planner.buildLaunchPlan<mk::callbacks::PrintCtx>(graph);
```

### 显存管理与地址绑定

显存管理由 `BufferManager` 负责，包括显存分配、数据拷贝与地址更新等操作，主要接口如下：

- `allocate()`：根据 `memory plan` 分配显存。
- `copyToTensor(id/name, hostPtr)`：将 Host 侧输入数据拷贝到 Megakernel 管理的对应 Tensor 地址。
- `updateTensorAddress(id/name, devPtr)`：将外部管理的设备地址绑定到 Megakernel 的对应 Tensor。
- `bindOpHandles()`：将实际地址信息绑定到 `OpHandle` 中。

```cpp
BufferManager bufferManager(plan); // 创建 BufferManager
bufferManager.allocate(); // 分配显存
bufferManager.copyToTensor("A", hostA.data()); // 提供输入
bufferManager.copyToTensor("B", hostB.data()); // 提供输入
bufferManager.updateTensorAddress("weight", weightPtr); // 提供外部指针
bufferManager.bindOpHandles();
```

### 启动执行并获取结果

```cpp
aclrtLaunchMega(plan.opHandles.data(), plan.opHandles.size(), 24, 1, stm,
        "./callbacks/libprint_callback.so",
        plan.serializedCbCtx.data(), plan.serializedCbCtx.size(), 0);
aclrtSynchronizeStream(stm);

bufferManager.copyFromTensor(result, hostResult.data()); // 获取输出

aclrtDestroyStream(stm);
aclrtResetDevice(deviceId);
aclFinalize();
```

## Extension Guide

### Operator Development

算子应存放在 `operators` 目录下。

一个标准的算子目录结构示例如下：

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

```cpp
namespace mk::operators {

struct MatmulOpArgs {
    uint64_t M, N, K; // 输入/输出张量形状
    uint64_t TM, TN;  // 输出 Tile 的形状
};

void registerMatmulOp();

} // namespace mk::operators
```

#### `register_matmul.cpp`

##### `TilingFunc` 定义

`TilingFunc` 根据输入输出张量的 `shape`、`dtype`、`layout` 等信息计算合适的 Tiling 参数。

```cpp
static std::vector<int64_t> MatmulTilingFunc(
    const OpTilingContext &ctx,
    MatmulOpArgs &tilingData) {
    tilingData.M = ctx.inputs[0].shape[0];
    tilingData.N = ctx.inputs[1].shape[1];
    tilingData.K = ctx.inputs[1].shape[0];
    tilingData.TM = 32;
    tilingData.TN = 32;

    return std::vector<int64_t>{32, 32};
}
```

`TilingFunc` 的入参需要符合固定接口约定，即必须由 `OpTilingContext` 和 `TilingData` 构成：

- `TilingData`：由用户结合具体算子实现自定义的数据结构，并由 `TilingFunc` 负责填充。
- `OpTilingContext`：由系统自动构建的上下文信息，包含算子类型、输入输出张量信息（`inputs` / `outputs`）以及用户自定义属性接口（`attrs`）。

返回值类型为 `std::vector<int64_t>`，表示 Tile Size。该信息将被 `LaunchPlanner` 用于后续的 Tile Graph 构建。

##### 依赖语义描述与算子注册

依赖语义的描述主要基于 `affine map` 和 `iterator` 两个概念：

- `affine map`：支持 `dim`、`cst`、`mul`、`add` 等常见映射操作。
- `iterator`：支持 `Parallel (P)` 和 `Reduce (R)` 两种类型。

如果某个算子的依赖语义无法通过上述方式表达，或者在调试阶段暂不考虑构建细粒度 Tile 依赖，可以调用 `op.coarse()` 描述粗粒度依赖。在这种模式下，系统默认令消费者 Op 依赖其前序生产者 Op 的所有 Tile，以保证结果正确性。

```cpp
void registerMatmulOp() {
    static std::once_flag once;
    std::call_once(once, [] {
        using namespace mk;
        // 为 "matmul" 算子注册依赖语义
        auto op = schemaBuilder("matmul").inputs("A", "B").outputs("C");
        op.output("C")
          .like(op.input("A"))
          .shape({dim("A", 0), dim("B", 1)});
        op.tileOp()
          .loops(P("m"), P("n"), R("k"))
          .read(op.input("A"), {"m", "k"})
          .read(op.input("B"), {"k", "n"})
          .write(op.output("C"), {"m", "n"});

        registerOp<MatmulOpArgs>(
            OpDefinition<MatmulOpArgs>{
                std::move(op),
                "tiled_matmul",
                "./operators/matmul/matmul.o",
                TileOpTypeCube,
                MatmulTilingFunc
            }
        );
    });
}
```

`registerOp<TilingData>` 仅接受 `OpDefinition<TilingData>` 作为参数。该数据结构包含以下信息：

```cpp
struct OpDefinition {
    SchemaBuilder schema;              // 基于 affine map 和 iterator 构建的 schema
    std::string kernelName;            // Kernel 函数名称
    std::string libraryPath;           // 编译生成的 .o 文件路径，通常对应算子名 .o
    int tileOpType{TileOpTypeCube};    // 算子类型，如 Cube、Vector 或 Mix
    TilingFunc<TilingData> tilingFunc; // 用户实现的 TilingFunc
};
```

### Callback Development

`Callback` 开发分为两部分：

- `Callback Logic`：用户自定义的调度逻辑。
- `Callback Context`：用户自定义调度逻辑所需的上下文数据。

#### `Callback Logic`

`Callback` 调度逻辑支持以下三个自定义接口：

- `opPrepare`：在某个 `Op` 开始下发 Tile 之前执行，每个 `Op` 仅调用一次。
  - `opId`：当前 Op 的索引。用户可结合内置元数据，通过 `opId` 获取 Op 类型等信息。
  - `callbackCtx`：默认上下文对象。

- `tileReady`：在某个 Tile 就绪时执行，每个 Tile 仅调用一次。
  - `callbackCtx`：默认上下文对象。
  - `std::vector<mk::TileRef>& readyTiles`：基于依赖关系判定为已就绪的 Tile 集合（输入）。
  - `std::vector<mk::TileRef>& launchTiles`：基于自定义调度逻辑选定的待下发 Tile 集合（输出）。
  - `std::vector<mk::TileRef>& completeTiles`：基于自定义调度逻辑判定为无需执行、但需要传播依赖的 Tile 集合（输出）。这些 Tile 无需提交给计算单元执行，可直接执行解依赖操作。

- `opComplete`：在某个 `Op` 的所有 Tile 执行完成后调用，每个 `Op` 仅调用一次。
  - `opId`：当前 Op 的索引。
  - `callbackCtx`：默认上下文对象。

#### `Callback Context`

`Callback Context` 用于保存自定义调度逻辑所需的数据。用户定义的 Context 必须继承 `CbCtxBase`，并在此基础上扩展额外字段。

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
- 补充更复杂的依赖语义配置说明，例如多迭代空间、物理单输入但逻辑多输入等场景。
- 补充计算逻辑开发中的命名规范，例如 `__global__ kernel()`、`kernel_impl(...)` 等约定。

### FRAMEWORK TODO
- 评估是否将 `bindOpHandles()` 自动集成到 `allocate()` 和 `updateTensorAddress()` 中。
- 评估是否对 `aclrtLaunchMega` 提供更高层封装。
