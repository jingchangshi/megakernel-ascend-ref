# A3 Host 静态调度实现

当前接口与运行方法见 [static_schedule.md](static_schedule.md)，自动校准与缓存见 [static_warmup_cache.md](static_warmup_cache.md)。本文描述已实现的结构，替代早期接口草案。

## 模块分工

| 模块 | 职责 |
|---|---|
| `launch_planner.cpp` | 复用原图生成，静态模式保留完整 wait/notify 元数据，缓存 key 包含调度模式 |
| `launch_plan/static_schedule.h` | 拓扑排序、CUBE/VEC/MIX 分配、CSR 固定队列及合法性校验 |
| `launch_plan/static_tuning.h` | 逐 tile 成本中位数、加权候选及关闭采样的端到端短对照 |
| `launch_plan/static_notify.h` | 在独立同步副本上合并每条队列的重复通知 |
| `runtime/core/megakernel.cpp` | 静态资源缓存、operator 上传、counter 恢复、event 与新 launch 接口 |
| `runtime/core/aicore.cpp` / `static_aicore.cpp` | 独立的动态 ring/握手循环与静态 CSR 循环 |
| `runtime/core/aicore_task.h` | 共享任务解码、依赖等待、算子调用、scoreboard 通知与采样 |
| `runtime/include/static_profile.h` | 轻量 HBM 成本回读与可选完整泳道导出 |
| `Session` / Python runtime | 模式选择、显式 warmup、图实例内的校准缓存与资源释放 |

## 保留的框架契约

图边、虚拟节点、MemoryPlan、计分板、counter 字节偏移和 inlineSync ABI 沿用原设计。静态模式关闭动态 skipPreDispatch 元数据省略，必须为固定 tile 上界保留完整同步信息。空专家的计算 kernel 可以提前返回，但公共 runtime 仍发布完成通知。

虚拟节点只参与拓扑排序，不进入设备任务队列。CUBE 使用 AIC，VEC 使用 AIV，MIX 引用同一个 tile 并参与一个 AIC 和两个 AIV；满宽 MIX 保留唯一核组配对。所有物理队列都沿同一个全局拓扑序，避免 FIFO 顺序引入反向依赖。启动 group 数不能超过常驻硬件能力。

每轮在用户 stream 上 D2D 恢复 countersCopy，再启动独立静态 kernel。静态路径不启动本工程的 AICPU 调度器或 callback，不读动态任务 ring，也不等待 AICPU 退出握手。动态入口和默认行为保留。

## 编排与通知

默认采用稳定 node ID 拓扑顺序及轮转分配。可选成本策略先求反向最长预计路径，再优先下发关键路径就绪节点，选择预计完成时间最早的核；MIX 同时考虑三个 lane。成本只用于 host 准备阶段，执行队列固定。

显式 warmup 用独立 HBM 槽采集 dispatch、kernel、notify 成本，排除等待。每个队列项占一个 64B cacheline，MIX 取三个 lane 的最大值。图实例缓存采样中位数生成的队列和结果；关闭采样的短对照收益超过 1% 才采用候选。普通 forward 不采样、不回读耗时。

静态模式自动使用通知合并，每个 counter 保留每条物理队列上的最后贡献者；MIX 只有三个 lane 都被后续贡献者覆盖时才能删除通知。合并同时更新初值与通知列表，消费者地址和原图边不变。

## 缓存与生命周期

Runtime 按 ACL context 和 graphId 保存静态资源；同一图跨 stream 使用 event 串行化。普通接口比较图、队列、IO 与 tiling 内容；图所有者的内部 bridge 要求调用方在这些内容变化时递增 revision，允许稳态跳过内容比较。refresh 和内部采样状态变化会重新准备资源。

Session 重建前等待并释放旧资源。调用方必须在所属 ACL context 仍有效时销毁 Session ，由内部 bridge 释放。模型图缓存保存实际 runtime 实例，各 shape 独立校准，淘汰后随对象释放。自动与原静态队列共享 Qwen 图缓冲区，切换队列更新 revision。

## 支持边界

当前静态接口支持 A3/A5，拒绝 opPrepare/tileReady、SkipInactive 和语义性自定义 callback；A5 已完成 C310 编译/链接适配，实机验证见 [a5_glm52_static_schedule.md](a5_glm52_static_schedule.md)。MIX 配对有 host 校验，完整通信/SHMEM 多卡、Triton 和 GLM 真实权重场景仍需专门回归。完整 Qwen 48 层精度排查按当前任务安排暂缓，性能测试不代表完整精度已通过。

动态与静态入口分别编译，不再使用 `MK_STATIC_KERNEL` 隔离。二者调用同一组 ExecuteTile/PublishTile 函数；metadata/profiling 模板仅用于专门化执行细节，不互斥调度模式。将来混合入口可复用这些函数，再设计队列仲裁、同步和退出协议；当前尚未实现同一 kernel 内的混合派发。
