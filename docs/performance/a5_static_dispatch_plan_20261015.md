# A5 静态 dispatch 当前实现和优化顺序

后续状态：用户要求开始优化后，第 1 项连续任务布局已实现并完成 A5 静态 AIC/AIV 与 host runtime 编译，本地 SDK 已更新，但未启动测试。详见 [实现与部署记录](a5_static_contiguous_dispatch_20261015.md)。以下“当前路径”保留分析时的旧实现，缓存策略、下一任务预取仍未改动。

这是代码分析与方案，本轮未修改设备 dispatch、任务 ABI 或 SDK，未启动性能测试。

## 当前路径与计时边界

`blade/runtime/core/static_aicore.cpp::RunStaticTaskLoop`：每个 AIC/AIV lane 顺序读取自己的 CSR 队列，取 `tasks[tiles[position++]]`，调用共享 `ExecuteTile`，执行后 `PublishTile`。静态没有 AICPU 在线派发或 ring 握手，队首依赖未就绪时停在该 tile；这个等待计入 wait。

dispatch 的计时从读取 queue/global tile ID 之前开始。共享入口 `aicore_task.h::ExecuteTile` 随后：

1. `dcci(ringEle, SINGLE_CACHE_LINE, CACHELINE_OUT)`；静态虽不是动态 ring，当前仍执行这个共享入口的操作。
2. 从 TaskEle 读取 dependInfo，并 `dc_preload` 当前 CounterSyncInfo。
3. 读取并解码 dispatchHeader、launchMeta，提取 op/tile/count、myCount/depCount、kernel 类型及 inlineSync 等。
4. 读取函数地址、AIV 偏移、args/tiling offset，计算调用参数。
5. profiling 时执行 `pipe_barrier(PIPE_ALL)` 并调用 `AddMetricStatistic`。后者在写部分 GM 记录字段后才取结束 syscounter，因此这部分记录成本也进入 dispatch duration。

随后才开始 A5 wrapper 的依赖 wait，再调用算子。tiling 的具体解析和算子 Init 在后面的 kernel 区间，不应全部算进这里的 dispatch。

注意已有优化：TaskEle 已经是 64 字节对齐、携带函数地址和参数偏移；同步数量已打包进 launchMeta，避免再读 OpCtx 头。不能把“把这些字段搬到 TaskEle”当成尚未实现的新方案。

动态同样进入共享 ExecuteTile，但先等待 AICPU ring 可用，**等待任务到达的时间发生在 dispatch 计时开始之前**。静态的索引查找进入了计时，动态的 AICPU 派发和 ring 到达等待没有全进入这个数值。因而两者 dispatch 均值不能直接代表各自完整调度成本。

## 已有数据

最新静态 TARGET/device 0，六次捕获，排除首通信后的事件：

|阶段|单事件平均 us|P50 us|P90 us|每图全核累计中位数 core-ms|
|---|---:|---:|---:|---:|
|dispatch|0.904710|0.723|1.688|35.005173|
|wait|33.961497|24.847|95.683|1323.782609|
|notify|0.211582|0.195|0.282|7.797925|

历史动态 dispatch 均值约 0.625430 us。差约 0.279280 us，但这不是已证明可回收的每 tile 稳态开销：含计时边界不同、profiling 扰动、两轮输入/队列/缓存状态不同。35 core-ms 是并行 lane 的累计，不能宣称可给整图节省 35 ms，也不能简单除以 96 当作可实现的关键路径收益。

## 优先方案

### 1. 按 lane 队列连续物化静态 TaskEle

prepare 时按实际 schedule.tiles 顺序构建任务描述数组，设备从 `tasks[position]` 连续取任务，减少 `queue → global tile ID → TaskEle` 的间接寻址和分散读取。保留原 global tile ID 映射用于 host 诊断、同步定位和 cost sample 回填，不改变 tileId、tileCnt、函数参数、依赖关系或 MIX 物理组归属。

代价是 MIX 的共享任务描述可能按参与 lane 重复存放，以及额外的一次性 prepare/上传容量；共享的 counter 和依赖信息不能跟随复制出多份逻辑状态。需要同时编译匹配的静态 device 入口和 host runtime，不能只改 host 数组布局。先以这项单独对照，避免同时修改多个机制。

### 2. 静态专用的缓存一致性处理

代码确认 tasks/offsets/tiles 在 prepare 后上传，正常 replay 只 reset counters 并 launch；图 revision、profileMode 等变化会重建状态。因而 task 表在一次 launch 内不可变，没有动态 ring 的在线生产者。

据此评估将“每 tile 的 dcci”改成静态专用的初始化/缓存策略。仍需核对 A5 缓存跨 kernel 的生命周期、地址释放后重用、H2D 上传与 launch 的顺序。不能仅凭“host 数据没变”直接删除所有 dcci；动态 ring 路径应保留。CounterSyncInfo 的不可变元数据与持续变化的 counters 必须分开对待，不能把后者也当可缓存常量。

### 3. 提前预取下一任务，减少无用同步信息读取

当前只在读到当前 dependInfo 后才预取当前同步信息。连续任务布局确定后，可在执行当前 tile 之前发起下一 tile 的描述预取，使其与当前 wait/kernel 重叠；必要时再预取下一同步元数据。注意队尾边界和 A5 间接调用上下文问题，不能跨调用保留曾导致故障的本地 MkSyncCtx。

已精简成 myCount=0 且 depCount=0 的静态 tile，可以评估不预取完全不会使用的同步信息。应先解码 packed launchMeta，再决定需要读取什么；保留 inlineSync 调用 ABI。

### 4. 最后才调整 profiling 自身

dispatch 包含 profiler barrier 与部分 GM 记账。可以后续用独立的受控采样比较其影响，但不直接删除 barrier 或移动结束点来制造更好看的 dispatch。改变计时口径必须记录版本，不能与旧 trace 无条件相减。

稳态判断应同时查看 profiling OFF 的完整 TARGET/DRAFT、decode iteration/TPOT 和交接空档；当前用户要求不启动测试，本轮仅给方案。继续保持 dynamic 开 fusion、static 关 fusion、A5 atomicAdd 和现有正确性修复。
