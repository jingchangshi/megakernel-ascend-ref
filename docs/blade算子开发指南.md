# Blade 算子开发规范

> 本文档用于规范 Blade 算子的开发方式。文档按开发流程重新组织：先说明一个算子的整体组成，再分别描述 Host 注册侧、Kernel 实现侧、Host-Kernel 契约，最后给出工程约定、Checklist 和 Matmul 示例。

---

## 1. 总览

### 1.1 规范目标

Blade 算子开发规范用于指导开发者将一个底层 tile-level kernel 暴露为前端可调用算子，并向 runtime 提供必要的算子级元信息。

一个 Blade 算子的注册与实现通常需要描述：

1. 算子名称；
2. 输入、输出数量与名称；
3. 输出 shape 推导规则；
4. 输出 tile 划分规则；
5. tile 级依赖语义，或粗粒度依赖语义；
6. kernel 侧运行参数的生成方式；
7. 底层 kernel 名称、源码路径和计算资源类型；
8. kernel 侧如何解析输入输出地址、运行参数以及当前 tile id。

注册层不负责 tile 内部的具体计算，也不强制规定 tile 内部如何计算 GM 地址、layout、stride、mask 或 `tilePtr`。这些逻辑应由 kernel 侧实现根据算子自身语义自行处理。

---

### 1.2 一个 Blade 算子的组成

一个 Blade 算子通常由三部分组成：

```text
一个 Blade 算子 = Host 注册层 + Kernel 实现层 + Host-Kernel 契约
```

#### Host 注册层

Host 注册层通常由如下文件组成：

```text
register_xxx.h
register_xxx.cpp
```

Host 注册层负责：

1. 声明前端可调用算子；
2. 描述算子输入输出；
3. 推导输出 tensor shape；
4. 描述 tile 依赖语义；
5. 定义 tiling 函数；
6. 填充 kernel 侧所需参数；
7. 绑定底层 kernel 文件、kernel 名称和 tile op type。

#### Kernel 实现层

Kernel 实现层通常由如下文件组成：

```text
operators/xxx/op_kernel/xxx.cpp
```

Kernel 实现层负责：

1. 提供 runtime 可识别的 kernel wrapper；
2. 提供固定签名的 tile-level 实现函数；
3. 从 `ios` 中解析输入输出 tensor 地址；
4. 从 `args` 中解析 tiling data 或其他运行参数；
5. 根据 `tId` / `tCnt` 明确当前 tile 任务；
6. 为当前 tile 准备数据访问入口，例如 `tilePtr`、offset、valid range、mask、layout、stride 等；
7. 执行当前 tile 的实际计算。

#### Host-Kernel 契约

Host 注册层和 Kernel 实现层之间需要保持以下契约一致：

1. `ios` 中输入输出 tensor 的顺序；
2. `OpArgs` 的字段布局与 kernel 侧 `args` 解析方式；
3. `TilingFunc` 返回的 `TileSize` 与 kernel 侧 `tId` 解释方式；
4. `MK_DEFINE_OP` 中注册的 tiled kernel 名称与 kernel wrapper 名称；
5. `TileOpType` 与 kernel 实际使用的计算资源类型。

---

### 1.3 推荐目录结构

推荐每个算子采用如下目录结构：

```text
operators/
  xxx/
    register/
      register_xxx.h          # 前端算子声明 + OpArgs 声明
      register_xxx.cpp        # schema 定义 + tiling 函数 + MK_DEFINE_OP 注册
      op_host/
        xxx_tiling.h          # TilingData 结构体定义
      op_kernel/
        xxx.cpp               # kernel wrapper（allreduce_kernel_impl 等）
        xxx.h                 # kernel 内联实现（模板函数、辅助函数）
```

| 文件 | 作用 |
|---|---|
| `register/register_xxx.h` | 对外声明前端算子（`MK_DECLARE_OP`）；声明 `OpArgs` 结构 |
| `register/register_xxx.cpp` | 定义 schema、tiling 函数，并通过 `MK_DEFINE_OP` 注册算子 |
| `register/op_host/xxx_tiling.h` | 定义 `XxxTilingData` 结构体，供 tiling 函数填充、kernel 侧解析 |
| `register/op_kernel/xxx.cpp` | 定义底层 kernel wrapper（`xxx_kernel_impl`）和 tile-level 实现 |
| `register/op_kernel/xxx.h` | kernel 内联辅助函数（模板函数、DMA 封装等），被 `xxx.cpp` include |

> **注意**：`MK_DEFINE_OP` 中的 kernel 源码路径应使用 `./operators/xxx/op_kernel/xxx.cpp` 格式，与实际目录结构一致。

---

## 2. Host 侧注册规范

Host 侧注册规范主要描述 `register_xxx.h` 和 `register_xxx.cpp` 中应该实现的内容。

---

### 2.1 `register_xxx.h`：前端算子声明

`register_xxx.h` 中最核心、必须保留的是前端算子声明宏。
通常还会声明 `OpArgs` 结构并 include `TilingData` 头文件：

```cpp
#pragma once

#include "blade.h"
#include "op_host/xxx_tiling.h"

namespace mk::operators {

struct XxxOpArgs {
    XxxTilingData tilingData;
};

} // namespace mk::operators

MK_DECLARE_OP(xxx, OUTPUT_COUNT);
```

字段含义如下：

| 字段 | 含义 |
|---|---|
| `xxx` | 前端算子名称 |
| `OUTPUT_COUNT` | 算子输出数量 |

示例：

```cpp
MK_DECLARE_OP(Add, 1);
MK_DECLARE_OP(Split, 2);
```

注册后，用户侧可以通过该名称调用算子，例如：

```cpp
auto y = Xxx(x);
auto z = Xxx(a, b);
```

> **说明**：`OpArgs` 声明也可以放在 `register_xxx.cpp` 中，不暴露在 header。
> 但 `MK_DECLARE_OP` 必须在 header 中，供前端链接。

---

### 2.2 `register_xxx.cpp`：注册实现文件

`register_xxx.cpp` 通常包含以下内容：

1. `OpArgs` 参数结构（内含 `TilingData`）；
2. schema 定义函数；
3. tiling 函数；
4. `MK_DEFINE_OP` 注册宏。

典型结构如下：

```cpp
#include "register_xxx.h"
#include "op_host/xxx_tiling.h"
#include "blade.h"

namespace mk::operators {

struct XxxOpArgs {
    XxxTilingData tilingData;
};

mk::SchemaBuilder defineXxxSchema() {
    using namespace mk;
    auto op = schemaBuilder("xxx").inputs("x").outputs("y");
    op.output("y").like(op.input("x"));
    op.coarse();
    return op;
}

std::vector<mk::TileSize> XxxTilingFunc(
    const OpTilingContext &ctx,
    XxxOpArgs &opArgs) {
    const auto &inputShape = ctx.inputs[0].shape;
    uint32_t len = static_cast<uint32_t>(inputShape[0] * inputShape[1]);

    // 从 attrs 读取 Python 侧传递的参数
    uint32_t rank = static_cast<uint32_t>(ctx.attrs.get<int64_t>("rank", 0));

    opArgs.tilingData.len = len;
    opArgs.tilingData.rank = rank;

    return {mk::repeatedTile("y", {inputShape[0], inputShape[1]})};
}

} // namespace mk::operators

MK_DEFINE_OP(xxx,
    mk::operators::XxxOpArgs,
    mk::operators::defineXxxSchema,
    mk::operators::XxxTilingFunc,
    {
        "xxx_kernel", "xxx", "./operators/xxx/op_kernel/xxx.cpp", mk::TileOpTypeVector,
    }
);
```

> **关键模式**：`OpArgs` 内嵌 `TilingData` 结构体。Tiling 函数填充
> `opArgs.tilingData.xxx`，kernel 侧通过 `tiling_ptr->xxx` 读取。
> `TilingData` 结构体定义在 `op_host/xxx_tiling.h` 中。

---

### 2.3 `OpArgs` 与 `TilingData` 参数结构

`OpArgs` 用于保存从 tiling 阶段传递到 kernel 侧的运行参数。
实际代码中有两种常见模式：

**模式 A（Wrapped）**：`OpArgs` 内嵌一个 `TilingData` 结构体（all_reduce、all_gather 等）：

```cpp
// register_xxx.h 或 register_xxx.cpp 中
struct XxxOpArgs {
    XxxTilingData tilingData;
};
```

Tiling 函数通过 `opArgs.tilingData.xxx` 填充字段。
kernel 侧通过 `__gm__ XxxTilingData *tiling_ptr = (__gm__ XxxTilingData *)args;` 解析。

**模式 B（Flat）**：`OpArgs` 直接包含所有字段，不嵌套 `TilingData`（matmul 等）：

```cpp
struct XxxOpArgs {
    uint64_t M, N, K;
    uint64_t TM, TN;
};
```

Tiling 函数通过 `opArgs.M = ...` 直接填充字段。
kernel 侧通过 `__gm__ XxxOpArgs *args_ptr = (__gm__ XxxOpArgs *)args;` 解析。

`TilingData` 结构体定义在 `op_host/xxx_tiling.h` 中，包含 kernel 侧
真正需要的参数：

```cpp
// op_host/xxx_tiling.h
struct XxxTilingData {
    uint32_t len;
    uint32_t rank;
    uint32_t rankSize;
    uint32_t mode = 0;
};
```

TilingData 可以包含：

1. tensor shape（如 `len`、`dim0`、`dim1`）；
2. tile shape；
3. axis；
4. mode / flag；
5. scale；
6. layout 选择；
7. kernel 分支控制参数；
8. 从 Python attrs 传递的参数（如 `rank`、`rankSize`、`useShmem`）。

#### 2.3.1 `OpArgs` 是否必须

`OpArgs` 的概念是必要的，因为 `MK_DEFINE_OP` 需要知道 tiling data 的类型，并将 tiling 函数生成的数据传递给 kernel。

但 `OpArgs` 不一定必须在 header 中声明。它可以只在 `register_xxx.cpp` 中定义。

#### 2.3.2 字段设计要求

`TilingData` 字段应满足：

1. 只保存 kernel 侧真正需要的参数；
2. 优先使用固定宽度类型，例如 `uint64_t`、`int64_t`、`uint32_t`；
3. 字段顺序应与 kernel 侧 `args` 解析逻辑保持一致；
4. 新增字段时，需要同步更新 tiling 函数和 kernel 侧解析逻辑；
5. 如果 kernel 侧按 `uint64_t*` 解析 `args`，应避免结构体 padding 或字段宽度不一致带来的歧义。

> **实际模式**：kernel 侧通常通过 `__gm__ XxxTilingData *tiling_ptr = (__gm__ XxxTilingData *)args;`
> 按结构体方式解析参数，而非逐字段 `uint64_t*` 解析。此时 `TilingData`
> 各字段宽度可以混合使用 `uint32_t` 等，只要结构体布局与 kernel 侧一致即可。

---

### 2.4 `OpTilingContext`

Tiling 函数通过 `OpTilingContext` 获取算子输入、输出和属性信息。

其定义如下：

```cpp
struct OpTilingContext {
    const std::string &type;
    const std::vector<TensorDesc> &inputs;
    const std::vector<TensorDesc> &outputs;
    const OpAttributes &attrs;
};
```

字段含义如下：

| 字段 | 含义 |
|---|---|
| `type` | 当前算子类型名称 |
| `inputs` | 输入 tensor 描述数组 |
| `outputs` | 输出 tensor 描述数组 |
| `attrs` | 算子属性集合 |

#### 2.4.1 输入输出 shape 访问

Tiling 函数可以通过 `ctx.inputs[i].shape[j]` 访问输入 shape：

```cpp
auto dim0 = ctx.inputs[0].shape[0];
auto dim1 = ctx.inputs[0].shape[1];
```

也可以根据需要读取 `ctx.outputs` 中的输出 tensor 信息。

#### 2.4.2 attrs 访问规范

属性集合定义如下：

```cpp
using AttrValue = std::variant<
    int64_t,
    double,
    std::string,
    std::vector<int64_t>
>;

struct OpAttributes {
    std::unordered_map<std::string, AttrValue> items;

    template <typename T>
    T get(const std::string &key, const T &def) const {
        auto it = items.find(key);
        if (it == items.end())
            return def;
        if (auto v = std::get_if<T>(&it->second))
            return *v;
        return def;
    }
};
```

Tiling 函数可以通过 `ctx.attrs.get<T>(key, default_value)` 读取属性：

```cpp
auto axis = ctx.attrs.get<int64_t>("axis", -1);
auto eps = ctx.attrs.get<double>("eps", 1e-5);
auto mode = ctx.attrs.get<std::string>("mode", "default");
auto tile = ctx.attrs.get<std::vector<int64_t>>("tile", {64});
```

规范要求：

1. 属性读取必须提供默认值；
2. 属性类型必须与 `AttrValue` 中支持的类型一致；
3. 如果属性不存在或类型不匹配，`get()` 会返回默认值；
4. tiling 函数不应假设某个属性一定存在，除非上层已经保证。

---

### 2.5 Schema 定义

Schema 用于描述算子的前端语义，包括：

1. 算子名称；
2. 输入 tensor；
3. 输出 tensor；
4. 输出 shape 推导；
5. tile 依赖语义或粗粒度依赖。

通用模板：

```cpp
mk::SchemaBuilder defineXxxSchema() {
    using namespace mk;

    auto op = schemaBuilder("Xxx")
        .inputs("Input0", "Input1")
        .outputs("Output0");

    op.output("Output0")
        .like(op.input("Input0"))
        .shape({
            dim("Input0", 0),
            dim("Input0", 1)
        });

    // Fine-grained dependency or op.coarse()

    return op;
}
```

以下名称应保持一致：

```cpp
schemaBuilder("Xxx")
MK_DECLARE_OP(Xxx, OUTPUT_COUNT)
MK_DEFINE_OP(Xxx, ...)
```

---

### 2.6 输入输出声明

输入输出通过 `.inputs()` 和 `.outputs()` 声明。

单输入单输出示例：

```cpp
auto op = schemaBuilder("Xxx")
    .inputs("X")
    .outputs("Y");
```

双输入单输出示例：

```cpp
auto op = schemaBuilder("Xxx")
    .inputs("A", "B")
    .outputs("C");
```

多输出示例：

```cpp
auto op = schemaBuilder("Xxx")
    .inputs("X")
    .outputs("Y0", "Y1");
```

规范要求：

1. 输入输出名称应稳定、简洁；
2. 名称会被 shape 推导、依赖语义和 tiling 规则引用；
3. 同一个算子内输入输出名称不能重复；
4. `MK_DECLARE_OP` 的 output count 必须与 `.outputs()` 中声明的输出数量一致。

---

### 2.7 输出 shape 推导

每个输出 tensor 都应声明 shape 推导规则。

通用形式：

```cpp
op.output("Y")
    .like(op.input("X"))
    .shape({
        dim("X", 0),
        dim("X", 1)
    });
```

规范要求：

1. 每个输出都应有明确 shape；
2. `.like()` 可用于继承输入 tensor 的 dtype、format 等属性；
3. `.shape()` 描述 tensor 级别输出形状，不描述 tile 内部实现；
4. 如果输出 shape 来自多个输入，应显式引用对应输入维度；
5. reduce、broadcast、reshape 等算子应明确表达输出维度变化。

---

### 2.8 Tile 依赖语义

注册层需要描述输出 tile 对输入数据的逻辑依赖关系。

注意：依赖语义描述的是逻辑读写关系，不是物理 GM 地址计算方式。

#### 2.8.1 细粒度依赖

细粒度依赖通过 `outputTile()` 描述：

```cpp
op.outputTile("Y")
    .tileDims("d0", "d1")
    .reads("X", {
        axismap::dim("d0"),
        axismap::dim("d1")
    });
```

接口含义如下：

| 接口 | 含义 |
|---|---|
| `outputTile("Y")` | 描述输出 `Y` 的 tile |
| `tileDims(...)` | 给输出 tile 的逻辑维度命名 |
| `reads("X", {...})` | 描述该输出 tile 依赖输入 `X` 的哪些区域 |
| `axismap::dim("d0")` | 表示输入对应维度与输出 tile 维度 `d0` 对齐 |
| `axismap::all()` | 表示读取该输入维度的全部范围 |

#### 2.8.2 粗粒度依赖

如果暂时不描述细粒度依赖，可以使用：

```cpp
op.coarse();
```

`op.coarse()` 表示 runtime 将该算子视为粗粒度依赖单元，不理解每个输出 tile 精确依赖哪些输入区域。

适用场景：

1. 初期打通功能；
2. 算子依赖关系复杂，暂时难以表达；
3. 算子存在动态、不规则或数据相关访问；
4. 当前优化不依赖 tile 级调度。

规范要求：

1. 细粒度依赖和 `op.coarse()` 通常二选一；
2. 能准确表达时，优先使用细粒度依赖；
3. 暂时无法表达时，可以使用 `op.coarse()`；
4. `op.coarse()` 不影响 kernel 内部计算正确性，但可能影响 runtime 的调度优化空间。

---

### 2.9 Tiling 函数

Tiling 函数根据 `OpTilingContext` 生成：

1. kernel 侧参数（填充 `opArgs` 或 `opArgs.tilingData`）；
2. 输出 tensor 的 tile size。

通用形式：

```cpp
std::vector<mk::TileSize> XxxTilingFunc(
    const OpTilingContext &ctx,
    XxxOpArgs &opArgs) {
    // 1. Read input/output tensor desc from ctx
    // 2. Read attrs from ctx.attrs if needed
    // 3. Fill opArgs.tilingData
    // 4. Return output tile sizes

    return {
        {"Y", {tileDim0, tileDim1}}
    };
}
```

#### 2.9.1 Tiling 函数职责

Tiling 函数应完成：

1. 从 `ctx.inputs` / `ctx.outputs` 获取 tensor shape；
2. 从 `ctx.attrs` 获取算子属性；
3. 根据 shape、属性和硬件约束选择 tile size；
4. 填充 kernel 侧需要的参数（`opArgs.tilingData` 或 `opArgs` 直接字段）；
5. 返回每个输出 tensor 的 tile size。

#### 2.9.2 返回 `TileSize`

单输出二维 tile 示例：

```cpp
return {
    {"Y", {tile0, tile1}}
};
```

单输出一维 tile 示例：

```cpp
return {
    {"Y", {tileLen}}
};
```

多输出示例：

```cpp
return {
    {"Y0", {tile0, tile1}},
    {"Y1", {tile0}}
};
```

规范要求：

1. 返回的输出名称必须与 schema 中 `.outputs()` 声明的名称一致；
2. tile size 的维度顺序应与 `outputTile().tileDims(...)` 一致；
3. 多输出算子应返回所有需要 tile 化输出的 tile size；
4. tile size 用于 runtime 生成 tile task，并最终影响 kernel 侧的 `tId` / `tCnt`。

---

### 2.10 `MK_DEFINE_OP` 注册

每个算子需要通过 `MK_DEFINE_OP` 完成注册。

通用形式：

```cpp
MK_DEFINE_OP(Xxx,
    XxxOpArgs,
    defineXxxSchema,
    XxxTilingFunc,
    {
        "tiled_xxx",
        "xxx",
        "./operators/xxx/op_kernel/xxx.cpp",
        mk::TileOpTypeCube,
    }
);
```

如果相关类型和函数定义在命名空间中，应使用完整命名空间：

```cpp
MK_DEFINE_OP(Xxx,
    mk::operators::XxxOpArgs,
    mk::operators::defineXxxSchema,
    mk::operators::XxxTilingFunc,
    {
        "tiled_xxx",
        "xxx",
        "./operators/xxx/op_kernel/xxx.cpp",
        mk::TileOpTypeCube,
    }
);
```

字段含义如下：

| 字段 | 含义 |
|---|---|
| `Xxx` | 前端算子名称 |
| `XxxOpArgs` | kernel 侧参数结构体类型 |
| `defineXxxSchema` | schema 构造函数 |
| `XxxTilingFunc` | tiling 函数 |
| `"tiled_xxx"` | 注册到 runtime 的 tiled kernel 名称或 kernel 前缀 |
| `"xxx"` | 算子实现名称或编译标识 |
| kernel path | 底层 kernel 源文件路径 |
| `mk::TileOpTypeCube` | tile op type，表示使用的计算资源类型 |

规范要求：

1. `MK_DEFINE_OP` 的算子名必须与 `MK_DECLARE_OP` 一致；
2. schema 函数和 tiling 函数必须可见；
3. `OpArgs` 类型必须与 tiling 函数第二个参数一致；
4. kernel path 必须指向真实 kernel 源文件；
5. tile op type 必须与 kernel 实际使用资源一致。

---

### 2.11 `TileOpType` 选择

`MK_DEFINE_OP` 中需要声明 tile op type：

```cpp
mk::TileOpTypeCube
```

`TileOpType` 表示该 kernel 主要使用的计算资源类型。

常见分类如下：

| 类型 | 适用场景 |
|---|---|
| Cube 类型 | Matmul、Conv、GEMM 等使用 Cube/AIC 的算子 |
| Vector 类型 | Elementwise、Activation、Norm、部分 Reduce 等使用 Vector/AIV 的算子 |
| Mixed 类型 | 同时涉及 Cube 和 Vector 的融合算子，视 runtime 支持情况而定 |

规范要求：

1. Cube 算子应注册为 Cube 类型；
2. Vector 算子应注册为对应 Vector 类型；
3. 不应错误声明资源类型；
4. `TileOpType` 会影响 runtime 调度、资源分配和 kernel 编译路径。

---

## 3. Kernel 侧实现规范

Kernel 侧实现规范主要描述 `operators/xxx/op_kernel/xxx.cpp` 中应该实现的内容。

---

### 3.1 kernel 文件职责

Kernel 文件负责实现 tile-level kernel 的实际执行逻辑。

Kernel 侧应完成：

1. 定义 runtime 可识别的 wrapper 函数；
2. 定义实际的 tile-level impl 函数；
3. 解析 `ios`，获得输入输出 tensor 的 GM 地址；
4. 解析 `args`，获得 tiling data 或运行参数；
5. 根据 `tId` / `tCnt` 计算当前 tile 的逻辑坐标；
6. 计算当前 tile 的数据范围、边界、mask、offset、stride 或 layout；
7. 执行当前 tile 的实际计算。

Kernel 侧不应承担以下职责：

1. 不负责声明前端算子；
2. 不负责定义 tensor shape 推导；
3. 不负责声明 tile 依赖语义；
4. 不负责注册 `MK_DEFINE_OP`；
5. 不负责决定输出 tensor 的整体 tile size，除非该信息已经通过 `args` 传入。

---

### 3.2 Kernel wrapper 命名

底层 kernel 需要提供一个 runtime 可识别的 wrapper 函数，并在 wrapper 内调用实际实现函数。

示例：

```cpp
extern "C" __attribute__((noinline)) __aicore__
void tiled_xxx_impl(
    __gm__ uint8_t* ios,
    __gm__ uint8_t* args,
    uint16_t tId,
    uint16_t tCnt) {
    // tile-level implementation
}

extern "C" __global__ __aicore__
void tiled_xxx() {
    tiled_xxx_impl(nullptr, nullptr, 0, 0);
}
```

也可以采用其他命名，例如：

```cpp
extern "C" __global__ __aicore__
void tiled_xxx_mk() {
    tiled_xxx_mk_impl(nullptr, nullptr, 0, 0);
}
```

规范要求：

1. wrapper 名称不强制要求带 `_mk` 后缀；
2. wrapper 名称应与 `MK_DEFINE_OP` 中注册的 tiled kernel 名称以及 runtime 命名规则保持一致；
3. wrapper 函数应调用实际实现函数；
4. impl 函数名可根据工程命名约定调整，但其入参必须符合固定签名。

---

### 3.3 Tile-level impl 固定签名

实际 tile-level 实现函数的签名固定为：

```cpp
extern "C" __attribute__((noinline)) __aicore__
void tiled_xxx_impl(
    __gm__ uint8_t* ios,
    __gm__ uint8_t* args,
    uint16_t tId,
    uint16_t tCnt);
```

其中：

| 参数 | 含义 |
|---|---|
| `ios` | 输入输出 tensor 地址表 |
| `args` | `TilingData` / `OpArgs` 结构体指针，含 kernel 侧运行参数 |
| `tId` | 当前 tile task id |
| `tCnt` | 当前 tile task 数量或 runtime 传入的 tile group 信息 |

规范要求：

1. 参数类型必须保持一致；
2. `ios` 和 `args` 的具体布局由 Host-Kernel 契约决定；
3. `tId` / `tCnt` 的具体解释由 runtime 和 tiling 结果共同决定；
4. kernel 侧不能假设未注册或未填充的参数存在。

---

### 3.4 `ios` 地址表解析

kernel 实现函数通过 `ios` 接收输入输出 tensor 的 GM 地址表。

常见解析方式如下：

```cpp
__gm__ uint64_t *ios_ptr = (__gm__ uint64_t*)ios;

__gm__ uint8_t *input0  = (__gm__ uint8_t*)(ios_ptr[0]);
__gm__ uint8_t *input1  = (__gm__ uint8_t*)(ios_ptr[1]);
__gm__ uint8_t *output0 = (__gm__ uint8_t*)(ios_ptr[2]);
```

规范要求：

1. `ios` 中的 tensor 顺序应与 schema 中 inputs / outputs 的约定一致；
2. 通常 inputs 在前，outputs 在后；
3. kernel 侧应根据算子实际输入输出数量解析；
4. 不应访问未定义的 `ios_ptr` 下标。

---

### 3.5 `args` 参数解析

kernel 实现函数通过 `args` 接收 tiling data 或 kernel 侧运行参数。

**推荐方式**：按 `TilingData` 结构体解析（与 Host 侧 `op_host/xxx_tiling.h` 中定义一致）：

```cpp
__gm__ XxxTilingData *tiling_ptr = (__gm__ XxxTilingData *)args;

uint32_t len  = tiling_ptr->len;
uint32_t rank = tiling_ptr->rank;
uint32_t mode = tiling_ptr->mode;
```

**备选方式**：按 `uint64_t*` 逐字段解析：

```cpp
__gm__ uint64_t *args_ptr = (__gm__ uint64_t*)args;

uint64_t dim0  = args_ptr[0];
uint64_t dim1  = args_ptr[1];
uint64_t tile0 = args_ptr[2];
uint64_t tile1 = args_ptr[3];
```

规范要求：

1. `args` 的解析方式应与 `OpArgs` / `TilingData` 的字段布局一致；
2. 推荐使用结构体方式解析，可混合 `uint32_t` 等不同宽度字段；
3. 如果按 `uint64_t*` 解析，则参与顺序解析的字段建议统一为 `uint64_t`，并注意 padding 和对齐；
4. 新增、删除或调整 `TilingData` 字段时，必须同步更新 kernel 侧解析逻辑。

---

### 3.6 `tId` / `tCnt` 语义

`tId` 表示当前 tile task id，`tCnt` 表示 tile task 总数或 runtime 传入的 tile group 信息。

kernel 侧通常需要根据 `tId` 计算当前 tile 的逻辑坐标。例如二维输出 tile：

```cpp
uint64_t numTileN = (N + TN - 1) / TN;
uint64_t tileM = tId / numTileN;
uint64_t tileN = tId % numTileN;
```

规范要求：

1. `tId` 到逻辑 tile 坐标的映射方式应与 `TilingFunc` 返回的 tile size 一致；
2. 如果 runtime 对 tile task 有特殊排序或分组策略，kernel 侧应按照 runtime 约定解释 `tId`；
3. kernel 侧应正确处理最后一个不完整 tile。

---

### 3.7 当前 tile 的数据范围计算

kernel 侧应根据当前 tile 坐标计算实际处理的数据范围。

示例：

```cpp
uint64_t mStart = tileM * TM;
uint64_t nStart = tileN * TN;

uint64_t validM = min(TM, M - mStart);
uint64_t validN = min(TN, N - nStart);
```

对于不同算子，kernel 侧可以自行选择数据访问方式，例如：

```cpp
basePtr + linearOffset
```

或者：

```cpp
layout.GetOffset(...)
```

规范要求：

1. kernel 侧只需要保证访问的数据与 schema 和 tiling 语义一致；
2. 注册层不规定 kernel 内部必须使用哪种寻址方式；
3. kernel 侧应处理边界 tile、mask、layout、stride 等实现细节。

---

### 3.8 边界 tile 与 mask

当 tensor 维度不能被 tile size 整除时，kernel 侧必须正确处理边界 tile。

常见处理方式包括：

1. 计算 `validM`、`validN` 等有效范围；
2. 对 load / store 添加 mask；
3. 对无效区域进行 padding 或跳过；
4. 避免越界访问 GM。

规范要求：

1. 边界处理属于 kernel 侧职责；
2. tiling 函数只负责返回 tile size，不保证所有 tile 都是满 tile；
3. kernel 侧不得假设 tensor 维度一定能被 tile size 整除。

---

### 3.9 kernel 侧计算实现

kernel 侧最终负责执行当前 tile 的实际计算。

不同类型算子的实现方式不同：

| 算子类型 | kernel 侧主要工作 |
|---|---|
| Elementwise | 解析输入输出地址，按 tile 进行向量计算 |
| Matmul / GEMM | 根据 M/N/K 和 tile 坐标搬运数据、执行矩阵计算、写回输出 |
| Reduce | 处理 reduce 维度、局部规约、必要时处理跨 tile 聚合 |
| Fusion | 按融合语义组织多个子计算阶段 |

kernel 侧实现只需要满足：

1. 当前 tile 的读写范围与 schema 依赖语义一致；
2. 当前 tile 的边界处理正确；
3. 输出结果与算子语义一致；
4. 使用的计算资源类型与 `TileOpType` 一致。

---

## 4. Host-Kernel 契约规范

Host-Kernel 契约用于约束注册侧和 kernel 侧之间必须保持一致的接口。

---

### 4.1 `ios` 顺序契约

`ios` 是输入输出 tensor 地址表。

推荐约定：

```text
ios[0 ... input_count - 1]                  -> inputs
ios[input_count ... input_count + output_count - 1] -> outputs
```

例如 schema 中声明：

```cpp
auto op = schemaBuilder("Xxx")
    .inputs("A", "B")
    .outputs("C");
```

则 kernel 侧可以按如下顺序解析：

```cpp
__gm__ uint64_t *ios_ptr = (__gm__ uint64_t*)ios;

__gm__ uint8_t *A = (__gm__ uint8_t*)(ios_ptr[0]);
__gm__ uint8_t *B = (__gm__ uint8_t*)(ios_ptr[1]);
__gm__ uint8_t *C = (__gm__ uint8_t*)(ios_ptr[2]);
```

规范要求：

1. inputs / outputs 顺序必须与 schema 一致；
2. 多输出算子必须明确每个输出的 `ios` 下标；
3. 修改 schema 输入输出顺序时，必须同步修改 kernel 侧解析逻辑。

---

### 4.2 `args` 布局契约

`args` 是 Host 侧 tiling 函数生成并传递给 kernel 的运行参数。

注册侧：

```cpp
struct XxxOpArgs {
    uint64_t dim0;
    uint64_t dim1;
    uint64_t tile0;
    uint64_t tile1;
};
```

kernel 侧：

```cpp
__gm__ uint64_t *args_ptr = (__gm__ uint64_t*)args;

uint64_t dim0  = args_ptr[0];
uint64_t dim1  = args_ptr[1];
uint64_t tile0 = args_ptr[2];
uint64_t tile1 = args_ptr[3];
```

对应关系：

| kernel args index | `OpArgs` 字段 |
|---:|---|
| `args_ptr[0]` | `dim0` |
| `args_ptr[1]` | `dim1` |
| `args_ptr[2]` | `tile0` |
| `args_ptr[3]` | `tile1` |

规范要求：

1. `OpArgs` 字段顺序必须与 kernel 解析顺序一致；
2. 如果 kernel 按 `uint64_t*` 解析，则推荐 `OpArgs` 字段统一为 `uint64_t`；
3. 混用不同宽度字段时，必须明确结构体 padding 和对齐；
4. 不建议 kernel 侧通过隐式结构体布局猜测参数含义。

---

### 4.3 `TileSize` 与 `tId` 映射契约

`TilingFunc` 返回的 `TileSize` 用于 runtime 生成 tile task。

例如：

```cpp
return {
    {"C", {TM, TN}}
};
```

表示输出 `C` 按二维 tile 划分，每个 tile 的逻辑尺寸为 `{TM, TN}`。

kernel 侧需要根据相同的 tile size 解释 `tId`：

```cpp
uint64_t numTileN = (N + TN - 1) / TN;
uint64_t tileM = tId / numTileN;
uint64_t tileN = tId % numTileN;
```

规范要求：

1. `TileSize` 的维度顺序应与 `outputTile().tileDims(...)` 一致；
2. kernel 侧的 `tId` 解析逻辑应与 runtime tile task 生成顺序一致；
3. 如果 runtime 使用特殊 tile 排序策略，需要在契约中明确说明；
4. kernel 侧必须能够处理边界 tile。

---

### 4.4 kernel wrapper 名称契约

`MK_DEFINE_OP` 中注册的 tiled kernel 名称应与 kernel 文件中的 wrapper 名称保持一致。

注册侧：

```cpp
MK_DEFINE_OP(Xxx,
    XxxOpArgs,
    defineXxxSchema,
    XxxTilingFunc,
    {
        "tiled_xxx",
        "xxx",
        "./operators/xxx/op_kernel/xxx.cpp",
        mk::TileOpTypeCube,
    }
);
```

kernel 侧：

```cpp
extern "C" __global__ __aicore__
void tiled_xxx() {
    tiled_xxx_impl(nullptr, nullptr, 0, 0);
}
```

规范要求：

1. wrapper 名称应与 `MK_DEFINE_OP` 中的 tiled kernel 名称一致；
2. 如果使用 `_mk` 后缀，注册侧和 kernel 侧必须同步；
3. kernel path 必须指向真实存在的 kernel 源文件；
4. runtime 查找规则应能够找到该 wrapper。

---

### 4.5 `TileOpType` 与实际资源契约

`TileOpType` 描述该 kernel 使用的计算资源类型。

注册侧声明：

```cpp
mk::TileOpTypeCube
```

kernel 侧应实际使用对应资源。例如：

| `TileOpType` | kernel 侧预期资源 |
|---|---|
| Cube | AIC / Cube 计算资源 |
| Vector | AIV / Vector 计算资源 |
| Mixed | AIC + AIV 混合计算资源 |

规范要求：

1. 不应将 Cube kernel 注册为 Vector 类型；
2. 不应将 Vector kernel 注册为 Cube 类型；
3. Mixed 类型需要根据 runtime 支持情况使用；
4. `TileOpType` 错误可能导致调度、编译或资源分配异常。

---

### 4.6 Schema / Tiling / Kernel 三者关系

三者关系如下：

```text
Schema dependency:
    描述一个输出 tile 逻辑上读取哪些输入区域

TilingFunc:
    描述输出 tensor 如何切成 tile，并生成 kernel args

Kernel impl:
    根据 ios / args / tId / tCnt 执行当前 tile
```

注册层只描述逻辑依赖和 tile 划分，不描述 kernel 内部如何寻址。

例如，注册层可以描述：

```text
输出 tile Y[d0, d1] 读取输入 X[d0, all]
```

但不规定 kernel 里必须使用：

```cpp
layout.GetOffset(...)
```

还是：

```cpp
basePtr + linearOffset
```

kernel 只需要保证当前 tile 访问的数据与 schema 和 tiling 语义一致。

---

## 5. 多输出与工程约定

---

### 5.1 多输出算子规范

多输出算子需要同时满足：

1. `.outputs()` 声明多个输出；
2. 每个输出定义 shape；
3. `MK_DECLARE_OP` 的 output count 与输出数量一致；
4. tiling 函数返回对应输出的 tile size；
5. 如果使用细粒度依赖，应为每个需要 tile 化的输出声明 `outputTile()`；
6. kernel 侧按约定解析多个输出的 `ios` 下标。

示例：

```cpp
auto op = schemaBuilder("Xxx")
    .inputs("X")
    .outputs("Y0", "Y1");

op.output("Y0")
    .like(op.input("X"))
    .shape({dim("X", 0), dim("X", 1)});

op.output("Y1")
    .like(op.input("X"))
    .shape({dim("X", 0)});
```

Tiling 返回：

```cpp
return {
    {"Y0", {tile0, tile1}},
    {"Y1", {tile0}}
};
```

声明宏：

```cpp
MK_DECLARE_OP(Xxx, 2);
```

kernel 侧地址解析示例：

```cpp
__gm__ uint64_t *ios_ptr = (__gm__ uint64_t*)ios;

__gm__ uint8_t *X  = (__gm__ uint8_t*)(ios_ptr[0]);
__gm__ uint8_t *Y0 = (__gm__ uint8_t*)(ios_ptr[1]);
__gm__ uint8_t *Y1 = (__gm__ uint8_t*)(ios_ptr[2]);
```

---

### 5.2 命名建议

推荐使用如下命名方式：

| 对象 | 推荐命名 |
|---|---|
| 前端算子 | `Xxx` |
| header 文件 | `register_xxx.h` |
| cpp 文件 | `register_xxx.cpp` |
| OpArgs | `XxxOpArgs` |
| Schema 函数 | `defineXxxSchema` |
| Tiling 函数 | `XxxTilingFunc` |
| Kernel wrapper | `tiled_xxx` 或 `tiled_xxx_mk` |
| Kernel impl | `tiled_xxx_impl` 或 `tiled_xxx_mk_impl` |
| Kernel 源文件 | `operators/xxx/op_kernel/xxx.cpp` |

注意：`_mk` 后缀不是强制要求。实际命名只需要满足注册侧和 runtime 查找规则一致。

---

### 5.3 header 暴露范围建议

`register_xxx.h` 可以采用两种风格。

#### 最小暴露风格

```cpp
#pragma once

#include "blade.h"

MK_DECLARE_OP(Xxx, 1);
```

适用场景：

1. `OpArgs`、schema 函数、tiling 函数只在 `register_xxx.cpp` 内使用；
2. 不希望对外暴露内部注册细节；
3. 算子实现相对简单。

#### 显式声明风格

```cpp
#pragma once

#include <cstdint>
#include <vector>
#include "blade.h"

namespace mk::operators {

struct XxxOpArgs {
    uint64_t dim0;
    uint64_t dim1;
};

mk::SchemaBuilder defineXxxSchema();

std::vector<mk::TileSize> XxxTilingFunc(
    const OpTilingContext &ctx,
    XxxOpArgs &opArgs);

} // namespace mk::operators

MK_DECLARE_OP(Xxx, 1);
```

适用场景：

1. 需要在测试或其他编译单元中访问 schema / tiling 函数；
2. 需要复用 `OpArgs` 类型；
3. 希望显式暴露注册侧接口。

---

### 5.4 namespace 建议

推荐将注册侧内部类型和函数放入命名空间中，例如：

```cpp
namespace mk::operators {

struct XxxOpArgs {};

mk::SchemaBuilder defineXxxSchema();

std::vector<mk::TileSize> XxxTilingFunc(
    const OpTilingContext &ctx,
    XxxOpArgs &opArgs);

} // namespace mk::operators
```

`MK_DEFINE_OP` 使用完整命名空间引用：

```cpp
MK_DEFINE_OP(Xxx,
    mk::operators::XxxOpArgs,
    mk::operators::defineXxxSchema,
    mk::operators::XxxTilingFunc,
    {
        "tiled_xxx",
        "xxx",
        "./operators/xxx/op_kernel/xxx.cpp",
        mk::TileOpTypeCube,
    }
);
```

规范要求：

1. 命名空间用于避免不同算子的辅助类型重名；
2. `MK_DECLARE_OP` 通常放在命名空间外；
3. `MK_DEFINE_OP` 中应使用完整命名空间，避免宏展开时找不到符号。

---

## 6. Checklist

Checklist 按开发顺序拆分为 Host 注册侧、Host-Kernel 契约和 Kernel 实现侧三组。

---

### 6.1 Host 注册侧 Checklist

| 检查项 | 要求 |
|---|---|
| 是否调用 `MK_DECLARE_OP` | 必须 |
| `MK_DECLARE_OP` 输出数量是否正确 | 必须 |
| 是否定义 schema | 必须 |
| schema 名称是否与注册名一致 | 必须 |
| 是否声明输入输出 | 必须 |
| 每个输出是否定义 shape | 必须 |
| 是否声明依赖语义 | 细粒度依赖或 `op.coarse()` 二选一 |
| 是否定义 tiling 函数 | 必须 |
| tiling 函数是否读取正确的 input/output shape | 必须 |
| tiling 函数是否正确读取 attrs | 如有属性则必须 |
| tiling 函数是否填充 `OpArgs` | kernel 需要参数时必须 |
| tiling 函数是否返回 output tile size | 必须 |
| TileSize 输出名称是否与 schema 一致 | 必须 |
| 是否调用 `MK_DEFINE_OP` | 必须 |
| `MK_DEFINE_OP` 名称是否与 `MK_DECLARE_OP` 一致 | 必须 |
| `OpArgs` 类型是否与 tiling 函数一致 | 必须 |
| kernel 源文件路径是否正确 | 必须 |
| `TileOpType` 是否与实际资源类型一致 | 必须 |

---

### 6.2 Host-Kernel 契约 Checklist

| 检查项 | 要求 |
|---|---|
| `ios` 顺序是否与 schema inputs / outputs 一致 | 必须 |
| inputs 和 outputs 的下标是否明确 | 必须 |
| `OpArgs` 字段顺序是否与 kernel `args` 解析一致 | 必须 |
| 是否避免结构体 padding 歧义 | 建议 |
| `TileSize` 维度顺序是否与 `outputTile().tileDims(...)` 一致 | 必须 |
| kernel 侧 `tId` 解析是否与 tile task 生成顺序一致 | 必须 |
| kernel wrapper 名称是否与注册名匹配 | 必须 |
| kernel path 是否与实际文件一致 | 必须 |
| `TileOpType` 是否与 kernel 实际资源一致 | 必须 |

---

### 6.3 Kernel 实现侧 Checklist

| 检查项 | 要求 |
|---|---|
| 是否提供 `extern "C"` wrapper | 必须 |
| wrapper 名称是否与 `MK_DEFINE_OP` 对齐 | 必须 |
| impl 入参是否为固定签名 | 必须 |
| 是否正确解析 `ios` | 必须 |
| 是否正确解析 `args` | 必须 |
| 是否根据 `tId` 定位当前 tile | 必须 |
| 是否正确处理 `tCnt` 或 tile group 信息 | 如 runtime 需要则必须 |
| 是否计算当前 tile 的有效范围 | 必须 |
| 是否处理边界 tile / mask | 必须 |
| 是否避免越界访问 GM | 必须 |
| kernel 使用资源是否与 `TileOpType` 一致 | 必须 |

---

## 7. 附录：Matmul 完整示例

以下示例仅用于说明开发规范的使用方式。Matmul 不是注册规范本身，其他算子可以根据自身输入输出、依赖语义和 tiling 策略进行调整。

---

### 7.1 Matmul 目录结构

```text
operators/
  matmul/
    register_matmul.h
    register_matmul.cpp
    kernel/
      matmul.cpp
```

---

### 7.2 `register_matmul.h`

最小写法：

```cpp
#pragma once

#include "blade.h"

MK_DECLARE_OP(Matmul, 1);
```

如果希望在 header 中暴露参数类型和函数声明，也可以写成：

```cpp
#pragma once

#include <cstdint>
#include <vector>
#include "blade.h"

namespace mk::operators {

struct MatmulOpArgs {
    uint64_t M, N, K;
    uint64_t TM, TN;
    uint64_t useShmem = 0;
};

mk::SchemaBuilder defineMatmulSchema();

std::vector<mk::TileSize> MatmulTilingFunc(
    const OpTilingContext &ctx,
    MatmulOpArgs &tilingData);

} // namespace mk::operators

MK_DECLARE_OP(Matmul, 1);
```

---

### 7.3 `register_matmul.cpp`

```cpp
#include "register_matmul.h"

#include <cstdint>
#include <vector>
#include "blade.h"

extern "C" {
__attribute__((weak)) void *__dso_handle = nullptr;
}

namespace mk::operators {

struct MatmulOpArgs {
    uint64_t M, N, K;
    uint64_t TM, TN;
    uint64_t useShmem = 0;
};

mk::SchemaBuilder defineMatmulSchema() {
    using namespace mk;

    auto op = schemaBuilder("Matmul")
        .inputs("A", "B")
        .outputs("C");

    op.output("C")
        .like(op.input("A"))
        .shape({
            dim("A", 0),
            dim("B", 1)
        });

    op.outputTile("C")
        .tileDims("m", "n")
        .reads("A", {
            axismap::dim("m"),
            axismap::all()
        })
        .reads("B", {
            axismap::all(),
            axismap::dim("n")
        });

    return op;
}

std::vector<mk::TileSize> MatmulTilingFunc(
    const OpTilingContext &ctx,
    MatmulOpArgs &tilingData) {
    tilingData.M = ctx.inputs[0].shape[0];
    tilingData.N = ctx.inputs[1].shape[1];
    tilingData.K = ctx.inputs[1].shape[0];

    auto tileAttr = ctx.attrs.get<std::vector<int64_t>>("tile", {32, 32});
    tilingData.TM = static_cast<uint64_t>(tileAttr[0]);
    tilingData.TN = static_cast<uint64_t>(tileAttr[1]);
    tilingData.useShmem = 0;

    return {
        {"C", {
            static_cast<int64_t>(tilingData.TM),
            static_cast<int64_t>(tilingData.TN)
        }}
    };
}

} // namespace mk::operators

MK_DEFINE_OP(Matmul,
    mk::operators::MatmulOpArgs,
    mk::operators::defineMatmulSchema,
    mk::operators::MatmulTilingFunc,
    {
        "tiled_matmul",
        "matmul",
        "./operators/matmul/kernel/matmul.cpp",
        mk::TileOpTypeCube,
    }
);
```

---

### 7.4 Matmul 依赖语义说明

Matmul 的输出语义为：

```text
C[M, N] = A[M, K] × B[K, N]
```

因此输出 tile `C[m, n]` 逻辑上依赖：

```text
A[m, all]
B[all, n]
```

对应依赖描述为：

```cpp
op.outputTile("C")
    .tileDims("m", "n")
    .reads("A", {
        axismap::dim("m"),
        axismap::all()
    })
    .reads("B", {
        axismap::all(),
        axismap::dim("n")
    });
```

如果暂时不想描述细粒度依赖，也可以写成：

```cpp
op.coarse();
```

---

### 7.5 Matmul Host-Kernel 参数对齐示例

注册侧：

```cpp
struct MatmulOpArgs {
    uint64_t M, N, K;
    uint64_t TM, TN;
    uint64_t useShmem = 0;
};
```

kernel 侧可以按如下方式解析：

```cpp
__gm__ uint64_t *args_ptr = (__gm__ uint64_t*)args;

unsigned int m  = static_cast<unsigned int>(args_ptr[0]);
unsigned int n  = static_cast<unsigned int>(args_ptr[1]);
unsigned int k  = static_cast<unsigned int>(args_ptr[2]);
unsigned int tm = static_cast<unsigned int>(args_ptr[3]);
unsigned int tn = static_cast<unsigned int>(args_ptr[4]);
unsigned int useShmem = static_cast<unsigned int>(args_ptr[5]);
```

对应关系：

| kernel args index | `OpArgs` 字段 |
|---:|---|
| `args_ptr[0]` | `M` |
| `args_ptr[1]` | `N` |
| `args_ptr[2]` | `K` |
| `args_ptr[3]` | `TM` |
| `args_ptr[4]` | `TN` |
| `args_ptr[5]` | `useShmem` |

这里将 `useShmem` 也定义为 `uint64_t`，是为了避免 kernel 侧按 `uint64_t*` 顺序解析时出现结构体 padding 或字段宽度不一致带来的歧义。

---

### 7.6 Matmul kernel wrapper 示例

> **依赖同步下沉 (MkSyncCtx)**：MegaKernel 把 `syncCounter` 自旋等待下沉到算子
> `_impl` 内部。算子新增第 5 参数 `MkSyncCtx syncCtx`，在 init 头开销（读 tiling /
> 构造对象，仅读 host 元数据）之后、**首次读上游输出 GM 数据之前**调用
> `MK_SYNC_WAIT(syncCtx)`，让头开销与轮询重叠。`syncCtx.myCount==0`（无依赖 /
> skip / fused 子算子传 no-op）时为 no-op。详见 `mk_sync.h`。

```cpp
#include "mk_sync.h"

extern "C" __attribute__((noinline)) __aicore__
void tiled_matmul_impl(
    __gm__ uint8_t* ios,
    __gm__ uint8_t* args,
    uint16_t tId,
    uint16_t tCnt,
    MkSyncCtx syncCtx) {
    __gm__ uint64_t *ios_ptr = (__gm__ uint64_t*)ios;
    __gm__ uint64_t *args_ptr = (__gm__ uint64_t*)args;

    __gm__ uint8_t *A = (__gm__ uint8_t*)(ios_ptr[0]);
    __gm__ uint8_t *B = (__gm__ uint8_t*)(ios_ptr[1]);
    __gm__ uint8_t *C = (__gm__ uint8_t*)(ios_ptr[2]);

    uint64_t M  = args_ptr[0];
    uint64_t N  = args_ptr[1];
    uint64_t K  = args_ptr[2];
    uint64_t TM = args_ptr[3];
    uint64_t TN = args_ptr[4];

    uint64_t numTileN = (N + TN - 1) / TN;
    uint64_t tileM = tId / numTileN;
    uint64_t tileN = tId % numTileN;

    uint64_t mStart = tileM * TM;
    uint64_t nStart = tileN * TN;

    uint64_t validM = min(TM, M - mStart);
    uint64_t validN = min(TN, N - nStart);

    // 1. Prepare tile pointers / offsets (头开销: 仅读 host 元数据, 可与轮询重叠)
    // 2. 首次读上游输出 GM 数据 (A/B) 前等待依赖计数器归零
    MK_SYNC_WAIT(syncCtx);
    // 3. Load A and B tile
    // 4. Compute C tile
    // 5. Store C tile with boundary handling
}

extern "C" __global__ __aicore__
void tiled_matmul() {
    MkSyncCtx noSync{};
    tiled_matmul_impl(nullptr, nullptr, 0, 0, noSync);
}
```

说明：

1. `ios_ptr[0]` 对应输入 `A`；
2. `ios_ptr[1]` 对应输入 `B`；
3. `ios_ptr[2]` 对应输出 `C`；
4. `args_ptr[0:5]` 对应 `MatmulOpArgs` 中的字段；
5. `tId` 被解析为二维 tile 坐标 `(tileM, tileN)`；
6. kernel 侧负责处理边界 tile。

---

## 8. 算子开发流程

从开发者角度，注册一个新算子需要 6 步，每步标注关键接口和产出文件：

```
算子开发者
══════════

  ① 定义 TilingData
  ┌─────────────────────────────────────────────────────────┐
  │ 文件: op_host/xxx_tiling.h                              │
  │ 接口: 无（纯结构体定义）                                 │
  │                                                         │
  │ struct XxxTilingData {                                  │
  │     uint32_t len;                                       │
  │     uint32_t rank;                                      │
  │     uint32_t mode;                                      │
  │ };                                                      │
  └──────────────────────────┬──────────────────────────────┘
                             │
  ② 编写 Kernel 实现         ▼
  ┌─────────────────────────────────────────────────────────┐
  │ 文件: op_kernel/xxx.h                                  │
  │ 接口: 自定义计算函数                                    │
  │   template<typename T>                                  │
  │   inline __aicore__ void xxx_compute(                   │
  │       GM_ADDR in, GM_ADDR out, GM_ADDR shmem,          │
  │       uint32_t len, uint32_t rank, uint32_t tId) {      │
  │       // DMA + 计算，结果写入 out                      │
  │   }                                                     │
  │                                                         │
  │ 文件: op_kernel/xxx.cpp                                 │
  │ 接口: xxx_kernel_impl（固定签名）                       │
  │   extern "C" __attribute__((noinline)) __aicore__      │
  │   void xxx_kernel_impl(                                 │
  │       __gm__ uint8_t *ios,                             │
  │       __gm__ uint8_t *args,                            │
  │       uint16_t tId, uint16_t tCnt) {                    │
  │     ios_ptr[0] → inData                                │
  │     ios_ptr[1] → outData                               │
  │     tiling_ptr->len → len                              │
  │     xxx_compute(inData, outData, ...);                 │
  │   }                                                     │
  │   extern "C" __global__ __aicore__ void xxx_kernel(){  │
  │     xxx_kernel_impl(nullptr, nullptr, 0, 0);           │
  │   }                                                     │
  └──────────────────────────┬──────────────────────────────┘
                             │
  ③ 编写注册文件             ▼
  ┌─────────────────────────────────────────────────────────┐
  │ 文件: register_xxx.h                                   │
  │ 接口: MK_DECLARE_OP                                    │
  │   struct XxxOpArgs { XxxTilingData tilingData; };       │
  │   MK_DECLARE_OP(xxx, 1);                               │
  │                                                         │
  │ 文件: register_xxx.cpp                                  │
  │ 接口: defineXxxSchema + XxxTilingFunc + MK_DEFINE_OP   │
  │   mk::SchemaBuilder defineXxxSchema() {                 │
  │     auto op = schemaBuilder("xxx").inputs("x")          │
  │               .outputs("y");                            │
  │     op.output("y").like(op.input("x"));                │
  │     op.coarse();                                        │
  │     return op;                                          │
  │   }                                                     │
  │   vector<TileSize> XxxTilingFunc(                       │
  │       const OpTilingContext &ctx, XxxOpArgs &opArgs) {  │
  │     ctx.attrs.get<int64_t>("rank")  ◄── Python attrs   │
  │     opArgs.tilingData.len = ...;                        │
  │     return {mk::repeatedTile("y", {dim0, dim1})};       │
  │   }                                                     │
  │   MK_DEFINE_OP(xxx, XxxOpArgs, defineXxxSchema,         │
  │     XxxTilingFunc,                                      │
  │     {"xxx_kernel", "xxx",                               │
  │      "./operators/xxx/op_kernel/xxx.cpp",               │
  │      mk::TileOpTypeVector});                            │
  └──────────────────────────┬──────────────────────────────┘
                             │
  ④ 编写 Python Wrapper     ▼
  ┌─────────────────────────────────────────────────────────┐
  │ 文件: python/blockrt/ops/ascendc/xxx.py                │
  │ 接口: KernelBundle + OpNode.from_capture               │
  │                                                         │
  │   _kernel_bundle = KernelBundle(                        │
  │       kernel_fn=kernel_object_path("xxx"),             │
  │       kernel_name="xxx_kernel",                        │
  │       op_type=OpType.ELEMENTWISE,                      │
  │       kernel_type=KernelType.AscendC_VEC,              │
  │   )                                                     │
  │   def _impl_xxx(x):                                     │
  │       ctx = _get_capture_context()                      │
  │       if ctx is not None:                               │
  │           out = torch.empty_like(x)                     │
  │           OpNode.from_capture(                          │
  │               op_name="xxx", inputs=[x],                │
  │               outputs=[out],                           │
  │               kernel_bundle=_kernel_bundle,            │
  │               attrs={'rank': 0, ...},                  │
  │           )                                             │
  │           return ctx.record(opnode)                     │
  │       return blockrt_ops.xxx(x)  # eager                │
  └──────────────────────────┬──────────────────────────────┘
                             │
  ⑤ 注册到 __init__.py      ▼
  ┌─────────────────────────────────────────────────────────┐
  │ 文件: python/blockrt/ops/ascendc/__init__.py           │
  │ 接口: ascendc_lib.define + ascendc_lib.impl            │
  │                                                         │
  │   ascendc_lib.define("xxx(Tensor x) -> Tensor")        │
  │   from .xxx import _impl_xxx                            │
  │   ascendc_lib.impl("xxx", _impl_xxx, "PrivateUse1")    │
  │   __all__ += ["xxx"]                                    │
  └──────────────────────────┬──────────────────────────────┘
                             │
  ⑥ 编译                    ▼
  ┌─────────────────────────────────────────────────────────┐
  │ 命令:                                                   │
  │   bash build.sh -p A5 -t Debug -c && bash install.sh   │
  │                                                         │
  │ 产出:                                                   │
  │   output/examples/operators/xxx/xxx.o  (ccec 编译)     │
  │   output/lib/blockrt_ops.so           (pybind11 链接)  │
  └─────────────────────────────────────────────────────────┘
```

**Checklist：**

| 步骤 | 文件 | 关键接口 | 产出 |
|------|------|---------|------|
| ① | `op_host/xxx_tiling.h` | 结构体定义 | `XxxTilingData` |
| ② | `op_kernel/xxx.h` | 自定义计算函数 | `xxx_compute()` |
| ② | `op_kernel/xxx.cpp` | 固定签名 wrapper | `xxx_kernel_impl()` + `xxx_kernel()` |
| ③ | `register_xxx.h` | `MK_DECLARE_OP` | 前端算子声明 |
| ③ | `register_xxx.cpp` | `defineXxxSchema` + `XxxTilingFunc` + `MK_DEFINE_OP` | Schema + Tiling + 注册 |
| ④ | `ascendc/xxx.py` | `KernelBundle` + `OpNode.from_capture` | Python wrapper |
| ⑤ | `ascendc/__init__.py` | `ascendc_lib.define` + `impl` | torch.ops 注册 |
| ⑥ | build.sh | `ccec` + `gcc` | `.o` + `blockrt_ops.so` |

> 推荐先用 `op.coarse()` 打通功能，再逐步补充细粒度 tile 依赖语义。

---

## 8.5 模型开发流程

```
模型开发者
══════════

  ① 初始化分布式环境
  ┌─────────────────────────────────────────────────────────┐
  │ 接口: dist.init_process_group + init_shemm             │
  │                                                         │
  │   dist.init_process_group(                              │
  │       backend="hccl",                                  │
  │       init_method="tcp://127.0.0.1:8087",              │
  │       rank=rank, world_size=tp_size)                   │
  │   init_shemm(rank, tp_size)  # 创建 shmem 堆            │
  └──────────────────────────┬──────────────────────────────┘
                             │
  ② 加载权重                 ▼
  ┌─────────────────────────────────────────────────────────┐
  │ 接口: 自定义 weight_loader                              │
  │                                                         │
  │   weights = load_weights(                               │
  │       model_path, tp_size=tp_size,                      │
  │       tp_rank=rank, device=device)                     │
  │   model = MyModel(args, weights,                        │
  │                   tp_size=tp_size, tp_rank=rank)        │
  └──────────────────────────┬──────────────────────────────┘
                             │
  ③ 定义模型 (用算子组网)    ▼
  ┌─────────────────────────────────────────────────────────┐
  │ 接口: torch.ops.mk_ascendc.*                           │
  │                                                         │
  │   class MyModel:                                        │
  │       def forward(self, input_ids, positions, ...):     │
  │           x = embedding(input_ids)                      │
  │           for layer in self.layers:                     │
  │               x = layer(x, ...)                          │
  │           # 层内使用已注册的算子:                        │
  │           #   torch.ops.mk_ascendc.matmul(x, w)        │
  │           #   torch.ops.mk_ascendc.rms_norm(x, gamma)   │
  │           #   torch.ops.mk_ascendc.allreduce(x)         │
  │           #   torch.ops.mk_ascendc.all_gather(x)        │
  │           #   torch.ops.mk_ascendc.swiglu(x)            │
  │           #   ...                                        │
  │           return x                                      │
  └──────────────────────────┬──────────────────────────────┘
                             │
  ④ 捕获 DAG                 ▼
  ┌─────────────────────────────────────────────────────────┐
  │ 接口: DAGCapture (上下文管理器)                          │
  │                                                         │
  │   with DAGCapture() as dag:                             │
  │       output = model.forward(                           │
  │           forward_batch_info,                           │
  │           input_ids, positions, ...)                    │
  │                                                         │
  │   # dag._nodes = [OpNode, OpNode, ...]                 │
  │   # 每个 OpNode 含 inputs/outputs/kernel_bundle/attrs  │
  └──────────────────────────┬──────────────────────────────┘
                             │
  ⑤ 图编译                   ▼
  ┌─────────────────────────────────────────────────────────┐
  │ 接口: dag.build(device_id=N)                            │
  │                                                         │
  │   runtime = dag.build(device_id=device_id)              │
  │   # 内部流程:                                           │
  │   #   MegakernelRuntime.build(dag)                      │
  │   #     1. _compile_and_register_kernels()              │
  │   #        └─ .o 已预编译; Triton 需注册 schema/tiling │
  │   #     2. _extract_session_desc()                      │
  │   #        └─ make_session_op_desc() → set_attrs()     │
  │   #     3. create_session(desc)                         │
  │   #     4. session.build()    ◄── 图编译 (C++)         │
  │   #          ├─ 拓扑排序 OpNode                         │
  │   #          ├─ 逐 op 调用 TilingFunc                   │
  │   #          │    └─ ctx.attrs.get<int64_t>("rank")    │
  │   #          │    └─ opArgs.tilingData.xxx = ...       │
  │   #          ├─ 解析 tile 依赖                           │
  │   #          ├─ 分配 block (aicoreBlockDim)             │
  │   #          └─ 融合 → megakernel binary               │
  └──────────────────────────┬──────────────────────────────┘
                             │
  ⑥ Launch + 执行            ▼
  ┌─────────────────────────────────────────────────────────┐
  │ 接口: runtime.run() → session.run(stream)               │
  │                                                         │
  │   runtime.run()                                         │
  │   # 内部流程:                                           │
  │   #   session.run(stream)        ◄── Launch            │
  │   #     ├─ 启动 megakernel                              │
  │   #     └─ 分发 tile 到各 AICore/AICPU block            │
  │   #          └─ 每个 block 执行:                        │
  │   #             xxx_kernel_impl(ios, args, tId, tCnt)  │
  │   #               ios_ptr[0] → inData                  │
  │   #               tiling_ptr->xxx → 参数               │
  │   #               xxx_compute(in, out, ...)             │
  │   #                 → DMA + 计算                         │
  │   #                 → 结果写入 outData                  │
  │                                                         │
  │   torch.npu.synchronize()  # 等待完成                   │
  └─────────────────────────────────────────────────────────┘
```

**模型开发 Checklist：**

| 步骤 | 关键接口 | 说明 |
|------|---------|------|
| ① | `dist.init_process_group` + `init_shemm` | 初始化 HCCL + shmem 堆 |
| ② | `load_weights` + `MyModel(...)` | 加载 TP 分片权重，创建模型 |
| ③ | `torch.ops.mk_ascendc.*` | 用已注册算子组网 |
| ④ | `with DAGCapture() as dag:` | 捕获前向图为 OpNode 列表 |
| ⑤ | `dag.build(device_id=N)` → `session.build()` | 图编译：拓扑 + Tiling + 融合 |
| ⑥ | `runtime.run()` → `session.run(stream)` | Launch megakernel，分发执行 |

> **attrs 传递路径**：Python `attrs={...}` → `OpNode.from_capture` →
> `make_session_op_desc` → `od.set_attrs(attrs)` →
> C++ TilingFunc `ctx.attrs.get<int64_t>("key")` → `opArgs.tilingData.xxx` →
> Kernel `tiling_ptr->xxx`。
>
> **eager 路径**：无 DAGCapture 时，`blockrt_ops.xxx(x)` (pybind11 直调)
> 跳过 ④⑤⑥ 的 DAG/编译/launch 流程，直接执行 kernel。

---

## 9. Python 侧算子开发

前面章节聚焦于 C++ 侧的 Schema、Tiling、Kernel 实现。本节介绍如何
在 Python 侧编写算子封装（wrapper），将自定义算子注册到
`torch.ops.mk_ascendc.*` 命名空间，并支持 DAG 捕获与 eager 两种执行模式。

### 9.1 整体架构

```
┌─────────────────────────────────────────────────────────┐
│  模型代码 (model layer)                                 │
│    x = torch.ops.mk_ascendc.allreduce(x)                │
│         │                                               │
│         ▼                                               │
│  Python wrapper (allreduce.py)                         │
│    ┌──────────────────────────────────────┐            │
│    │  _get_capture_context()               │            │
│    │  ├─ ctx is None → eager: pybind11 直调│            │
│    │  └─ ctx active → OpNode.from_capture   │            │
│    │                     → ctx.record()     │            │
│    └──────────────────────────────────────┘            │
│         │                                               │
│    ╔═══════════╗                    ╔══════════════╗   │
│    ║ DAGCapture║                    ║ pybind11 .so ║   │
│    ║ _nodes[]  ║                    ║blockrt_ops   ║   │
│    ╚═════╤═════╝                    ╚══════╤═══════╝   │
│         │                                  │            │
│         ▼                                  ▼            │
│  MegakernelRuntime.build(dag)       C++ host wrapper    │
│    → SessionDesc → session.run()     → 直接执行          │
└─────────────────────────────────────────────────────────┘
```

核心设计：**每个算子有两种执行路径**——DAG 捕获模式下记录
`OpNode`（不执行内核），eager 模式下通过 pybind11 直接调用 C++ host
wrapper。

### 9.2 算子注册：`ascendc_lib.define` / `ascendc_lib.impl`

所有算子在 `python/blockrt/ops/ascendc/__init__.py` 中统一注册。

**第一步：声明签名**（`Library.define`）：

```python
from torch.library import Library

ascendc_lib = Library("mk_ascendc", "DEF")

# 签名格式与 torch.library 一致
ascendc_lib.define("allreduce(Tensor x) -> Tensor")
ascendc_lib.define("abs(Tensor x) -> Tensor")
ascendc_lib.define("matmul(Tensor x, Tensor y) -> Tensor")
ascendc_lib.define("all_gather(Tensor x, int dim=0) -> Tensor")
```

**第二步：绑定实现**（`Library.impl`）：

```python
from .abs import _impl_abs
from .allreduce import _impl_allreduce

ascendc_lib.impl("abs", _impl_abs, "PrivateUse1")
ascendc_lib.impl("allreduce", _impl_allreduce, "PrivateUse1")
```

- `"PrivateUse1"` 是 NPU 后端的 dispatch key。
- 每个算子的实现函数（`_impl_*`）定义在独立的 Python 文件中
  （`abs.py`、`allreduce.py` 等）。

### 9.3 Python Wrapper 文件结构

每个算子需要一个独立的 Python 文件，放置在
`python/blockrt/ops/ascendc/` 目录下。

#### 9.3.1 简单算子示例（`abs.py`）

```python
"""``abs`` — AscendC ewise abs.

Under DAG capture records an ``OpNode`` with the pre-compiled kernel bundle.
In eager mode calls the C++ host wrapper directly via pybind11.
"""

import torch
from torch import Tensor

from blockrt.opnode import OpNode
from blockrt.opnode.kernel import KernelBundle
from blockrt.opnode.types import KernelType, OpType
from blockrt.ops.registry import _get_capture_context

from blockrt.ops.ascendc import blockrt_ops
from blockrt.constants import kernel_object_path

# ── 预编译的 AscendC kernel .o 文件路径 ──────────────────────────
_KERNEL_O = kernel_object_path("abs")       # → output/examples/operators/abs/abs.o
_KERNEL_NAME = "abs"                        # 内核名称（与 C++ MK_DEFINE_OP 一致）

# ── KernelBundle：内核描述符 ─────────────────────────────────────
_kernel_bundle = KernelBundle(
    kernel_fn=_KERNEL_O,                    # .o 文件路径
    kernel_name=_KERNEL_NAME,               # 内核唯一名
    op_type=OpType.ELEMENTWISE,            # 算子类型枚举
    kernel_type=KernelType.AscendC_VEC,     # 内核类型（VEC/CUBE/MIX）
)


def _impl_abs(x: Tensor) -> Tensor:
    """捕获感知的 AscendC abs。

    - DAGCapture 活跃时：记录 OpNode，返回 placeholder 输出。
    - eager 模式：通过 pybind11 直接调用 C++ host wrapper。
    """
    ctx = _get_capture_context()
    if ctx is not None:
        # 捕获模式：创建输出张量，记录 OpNode
        out = torch.empty_like(x, dtype=x.dtype, device=x.device)
        opnode = OpNode.from_capture(
            op_name="abs",
            inputs=[x],
            outputs=[out],
            kernel_bundle=_kernel_bundle,
        )
        return ctx.record(opnode)

    # eager 模式：直接调用 C++ pybind11 函数
    return blockrt_ops.abs(x)
```

#### 9.3.2 集合通信算子示例（`allreduce.py`）

集合通信算子需要额外传递 `attrs`（rank、world_size 等）到 C++ 侧：

```python
import torch.distributed as dist
from blockrt.opnode import OpNode
from blockrt.opnode.kernel import KernelBundle
from blockrt.opnode.types import KernelType, OpType
from blockrt.ops.registry import _get_capture_context
from blockrt.ops.ascendc import blockrt_ops
from blockrt.constants import kernel_object_path

_KERNEL_O = kernel_object_path("allreduce_shmem", "allreduce_kernel")
_KERNEL_NAME = "mega_allreduce"

_kernel_bundle = KernelBundle(
    kernel_fn=_KERNEL_O,
    kernel_name=_KERNEL_NAME,
    op_type=OpType.UNKNOWN,
    kernel_type=KernelType.AscendC_VEC,
)


def _impl_allreduce(x: torch.Tensor) -> torch.Tensor:
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    ctx = _get_capture_context()
    if ctx is not None:
        out = torch.empty_like(x)
        opnode = OpNode.from_capture(
            op_name="all_reduce",
            inputs=[x],
            outputs=[out],
            kernel_bundle=_kernel_bundle,
            attrs={'rank': rank, 'rank_size': world_size, 'use_shmem': 1},
        )
        return ctx.record(opnode)

    # eager 模式直调
    return blockrt_ops.allreduce_shmem(x, rank, world_size)
```

### 9.4 核心组件

#### 9.4.1 `KernelBundle` — 内核描述符

`KernelBundle` 是一个 dataclass，描述单个算子对应的内核元数据：

| 字段 | 类型 | 说明 |
|------|------|------|
| `kernel_fn` | `str` | 预编译 `.o` 文件路径（CMake/ccec 产物） |
| `kernel_name` | `str` | 内核唯一名，需与 C++ `MK_DEFINE_OP` 一致 |
| `op_type` | `OpType` | 算子类型枚举（`ELEMENTWISE`、`MATMUL`、`UNKNOWN`…） |
| `kernel_type` | `KernelType` | 内核类型（`AscendC_VEC`、`AscendC_CUBE`、`AscendC_MIX`） |
| `schema_fn` | `Callable` | Triton 算子专用，AscendC 算子不使用 |
| `tiling_fn` | `Callable` | Triton 算子专用，AscendC 算子不使用 |

> **注意**：`schema_fn` 和 `tiling_fn` 仅用于 Triton 内核。AscendC 算子
> 的 Schema 和 Tiling 在 C++ 侧定义（见前面章节），Python 侧不需要
> 设置这两个字段。

`kernel_object_path` 工具函数根据算子名自动拼接 `.o` 路径：

```python
# blockrt/constants.py
def kernel_object_path(op_name: str, object_name: str | None = None) -> str:
    object_name = object_name if object_name is not None else op_name
    return str(MEGA_KERNEL_HOME / "examples" / "operators" / op_name / f"{object_name}.o")
# 示例: kernel_object_path("abs") → "output/examples/operators/abs/abs.o"
# 示例: kernel_object_path("allreduce_shmem", "allreduce_kernel")
#       → "output/examples/operators/allreduce_shmem/allreduce_kernel.o"
```

#### 9.4.2 `OpNode` — 操作节点

`OpNode` 是计算图中的一个操作节点，在 DAG 捕获阶段创建：

```python
@dataclass
class OpNode:
    op_name: str               # 算子名（"all_reduce"、"abs"…）
    inputs: List[Tensor]       # 输入张量引用
    outputs: List[Tensor]      # 输出张量引用
    kernel_bundle: KernelBundle  # 内核元数据
    is_triton: bool = False    # 是否 Triton 内核
    attrs: Dict[str, Any] = {} # 传递给 C++ 的额外属性
    constexprs: dict = {}      # 编译时常量（Triton 专用）
```

**`OpNode.from_capture`** 工厂方法：

```python
opnode = OpNode.from_capture(
    op_name="all_reduce",
    inputs=[x],
    outputs=[out],
    kernel_bundle=_kernel_bundle,
    attrs={'rank': 0, 'rank_size': 2, 'use_shmem': 1},
)
```

`attrs` 字典会通过 `SessionOpDesc.set_attrs()` 转发给 C++ 侧，
在 TilingFunc 中通过 `ctx.attrs.get<T>("key", default)` 读取：

```cpp
// C++ TilingFunc 中读取 attrs
uint32_t rank = static_cast<uint32_t>(ctx.attrs.get<int64_t>("rank", 0));
uint32_t rankSize = static_cast<uint32_t>(ctx.attrs.get<int64_t>("rank_size", 1));
uint32_t useShmem = static_cast<uint32_t>(ctx.attrs.get<int64_t>("use_shmem", 0));
```

> **关键**：Python `attrs` 的值类型为 `int`，C++ 侧以 `int64_t` 读取后
> `static_cast` 到目标类型。

#### 9.4.3 `DAGCapture` — DAG 捕获上下文管理器

`DAGCapture` 拦截 `torch.ops.mk_ascendc.*` 调用，将算子记录为
`OpNode` 而非立即执行：

```python
from blockrt.runtime.tracer import DAGCapture

with DAGCapture() as dag:
    x = torch.ops.mk_ascendc.abs(x)
    x = torch.ops.mk_ascendc.allreduce(x)
    out = torch.ops.mk_ascendc.matmul(x, weight)

# dag._nodes 包含 3 个 OpNode
# 拓扑排序确保执行顺序正确
sorted_nodes = dag.toposort()

# 编译并创建运行时
runtime = dag.build(device_id=0)
runtime.run()
```

`DAGCapture` 使用 `contextvars.ContextVar` 实现线程安全：

```python
# blockrt/ops/registry.py
_capture_ctx: contextvars.ContextVar[DAGCapture | None] = contextvars.ContextVar(
    "dag_capture", default=None
)

def _get_capture_context() -> DAGCapture | None:
    return _capture_ctx.get()
```

`DAGCapture.__enter__` 设置 ContextVar 为自身，`__exit__` 恢复原值。
每个 Python wrapper 通过 `_get_capture_context()` 检查是否处于捕获模式。

### 9.5 attrs 流转全链路

```
Python wrapper                    C++ TilingFunc
─────────────                    ──────────────
attrs={'rank': 0,         ───▶   ctx.attrs.get<int64_t>("rank", 0)
       'rank_size': 2,           ctx.attrs.get<int64_t>("rank_size", 1)
       'use_shmem': 1}           ctx.attrs.get<int64_t>("use_shmem", 0)
       │
       ▼
OpNode.from_capture(attrs=...)   opArgs.tilingData.rank = rank;
       │                         opArgs.tilingData.rankSize = rankSize;
       ▼                         opArgs.tilingData.useShmem = useShmem;
make_session_op_desc()
       │
       ▼
SessionOpDesc.set_attrs(attrs)  ← C++ 侧统一接口
```

`OpNode.make_session_op_desc()` 构建 `SessionOpDesc` 时，
通过 `od.set_attrs(self.attrs)` 将 attrs 传递给 C++ backend：

```python
# opnode.py — make_session_op_desc
od = SessionOpDesc()
od.op_type = self.op_reg_name
od.inputIndices = [tensor_map[...] for t in self.inputs]
od.outputIndices = [tensor_map[...] for t in self.outputs]
if self.attrs:
    od.set_attrs(self.attrs)   # ← attrs 传递点
return od
```

### 9.6 构建与执行流程

`MegakernelRuntime` 负责 DAG → Session → 执行的全流程：

```
DAGCapture                          MegakernelRuntime
──────────                          ─────────────────
with DAGCapture() as dag:
    model_layers()                  build(dag):
    → dag._nodes = [OpNode, ...]      1. _compile_and_register_kernels()
                                        → AscendC .o 已预编译，跳过
                                        → Triton 需 schema/tiling 注册
dag.build(device_id=0)              2. _extract_session_desc()
                                        → 为每个 OpNode 构建 SessionOpDesc
                                        → 收集所有张量 → TensorDesc[]
                                        → attrs → set_attrs()
                                    3. create_session(desc)
                                    4. session.build()

                                    run():
                                        session.run(stream)
```

### 9.7 新增算子 Checklist（Python 侧）

开发一个新 AscendC 算子时，Python 侧需要完成以下步骤：

1. **在 `__init__.py` 中声明签名**：

   ```python
   ascendc_lib.define("my_op(Tensor x, int flag=0) -> Tensor")
   ```

2. **创建 wrapper 文件** `python/blockrt/ops/ascendc/my_op.py`：

   - 定义 `_KERNEL_O`（`.o` 路径）和 `_KERNEL_NAME`
   - 构建 `_kernel_bundle = KernelBundle(...)`
   - 实现 `_impl_my_op(x, flag)` 函数，支持捕获/eager 双模式
   - 捕获模式：`OpNode.from_capture(...)` + `ctx.record(opnode)`
   - eager 模式：`blockrt_ops.my_op(x, flag)`

3. **在 `__init__.py` 中导入并绑定实现**：

   ```python
   from .my_op import _impl_my_op
   ascendc_lib.impl("my_op", _impl_my_op, "PrivateUse1")
   ```

4. **添加到 `__all__`**：

   ```python
   __all__ = [..., "my_op"]
   ```

5. **（如需传递参数）在 C++ TilingFunc 中读取 attrs**：

   ```cpp
   uint32_t flag = static_cast<uint32_t>(ctx.attrs.get<int64_t>("flag", 0));
   opArgs.tilingData.flag = flag;
   ```

### 9.8 Python 侧与 C++ 侧的对应关系

| Python 侧 | C++ 侧 | 说明 |
|-----------|--------|------|
| `ascendc_lib.define("my_op(Tensor x) -> Tensor")` | `MK_DEFINE_OP(my_op, ...)` | 算子注册 |
| `KernelBundle.kernel_name = "mega_my_op"` | `MK_DEFINE_OP` 第 1 参数 | 内核名称 |
| `kernel_object_path("my_op_dir", "my_op_kernel")` | `MK_DEFINE_OP` 中的 kernel path | `.o` 文件 |
| `OpNode.attrs={'rank': 0}` | `ctx.attrs.get<int64_t>("rank")` | 属性传递 |
| `OpNode.inputs/outputs` | `SessionOpDesc.inputIndices/outputIndices` | 张量索引 |
| `DAGCapture._nodes` | `SessionDesc.ops` | 操作列表 |
| `MegakernelRuntime.build(dag)` | `create_session(desc)` + `session.build()` | 会话构建 |
| `MegakernelRuntime.run()` | `session.run(stream)` | 会话执行 |
