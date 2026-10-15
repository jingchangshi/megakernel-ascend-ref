# Host 耗时与关键路径编排

进一步的通知合并的历史对照见 [static_notify.md](static_notify.md)。

自动校准入口见 [static_warmup_cache.md](static_warmup_cache.md)，按缓存图采集 HBM 耗时。

`buildStaticSchedule(ctx, ops, blockDim, vdc, tileCosts)` 支持可选的逐节点耗时提示。省略最后一个参数仍采用原来的拓扑顺序和轮转分配。

提供提示时，host 先反向计算每个节点到图出口的最长预计路径，再对已满足拓扑依赖的节点按路径长度排序。CUBE/VEC 选择预计完成时间最早的核；MIX 同时考虑一组 AIC 和两个 AIV 的可用时间。恰好 blockDim 个 tile 的 MIX 保持 tileId 对应固定核组，避免重新分配破坏算子内部的整组同步契约。

图边、记分板、设备等待和 notify 不变。虚拟节点只传播预计就绪时间。每个核的任务仍为固定队列，执行阶段不读取耗时文件、不使用 AICPU 调度。

耗时提示按 CbCtx 全局节点索引排列，执行节点必须是有限正数，虚拟节点不消耗计算资源。构图拒绝长度不符、非法数值、环路和动态 callback。运行时按同一提示重新生成队列，继续验证拓扑与 MIX 配对。

这是 host C++ 结构的扩展，相关 host 库和调用者需要重新编译；设备参数布局和 callback 序列化布局不变。

## 队列候选与 TP 统一选优

内部 tune 比较轮转 baseline 及四种加权候选：关键路径优先、较早依赖就绪优先（同起跑时间优先生产者物理组）、关键路径优先加空档回填、较早依赖就绪优先加空档回填。空档只在同一 lane 的最近 MIX 之后回填；MIX 仍作为 AIC/AIV 的共同边界，full-width MIX 物理组不变。runtime 验证按 policy 重建预期队列。

所有 TP rank 固定候选数量和顺序，用已有分布式 Store 汇总每次回放的最大主机同步耗时。校准耗时中不包含 Store 通信；选中策略需要比 baseline 快超过 1%。结果包含 `policy`、`candidates_ms`。默认一次性校准共 76 次回放：2 次预热、3 次成本采样、两轮各五种队列的 1 次切换预热与 6 次计时，最后回放一次选中队列；后续正常 forward 不增加回放、计时或 Store 同步。

保留现有 dynamic/static 两种环境配置，static 不开启 fusion。GLM TARGET/MTP 在第一次带真实输入的 forward 校准一次；build-only prewarm 和普通 `run()` 不自动校准。用户已完成服务侧运行与动静态 profiling，当前 TARGET 选中 `earliest_ready_gap_fill`。详见 [交接文档](a5_glm52_debug_handoff.md) 和 [性能分析](performance/a5_bs1_dynamic_static_20261016_0452.md)。

## 自动采样

正式入口使用 [HBM warmup](static_warmup_cache.md) 自动采样并缓存逐 tile 成本，不需要耗时文件或完整 profiling。启动入口设置 `SCHEDULING_MODE=static`；实际图预热时自动校准。

成本属于图实例和代表性输入。不同模型、shape 的缓存图分别校准；MoE 路由变化仍可能改变工作量，因此采用候选前要做关闭采样的端到端对照。默认保留轮转队列，只有候选稳定超过 1% 收益时才采用。

下面保留首次验证加权算法的历史数据。该阶段使用手工 trace 成本；文件加载器及 `static_balanced` 测试模式已移除。当前复现入口是 `SCHEDULING_MODE=static`。

## A3 BS8 实测（2026-10-13）

逻辑卡 6，真实 BF16 权重，TP1、48 层、8 条独立序列、position=0、单 token decode。关闭 profiling，每模式 5 次 warmup，3 轮各 20 次，同一进程交替测量，切换时的 runtime 队列重建不计入稳态计时。

| 模式 | 端到端 median | P95 | host median |
|---|---:|---:|---:|
| 动态 | 19.18635 ms | 19.639762 ms | 2.12765 ms |
| 原静态 | 23.183285 ms | 23.488872 ms | 0.171955 ms |
| 加权静态 | 18.977665 ms | 19.089298 ms | 0.16655 ms |

加权静态比原静态降低 18.14%（约 4.206 ms），P95 降低 18.73%，稳态 host 开销没有增加。三轮原静态中位数 23.148 / 23.139 / 23.330 ms，加权静态 19.020 / 19.032 / 18.878 ms，各轮均有收益。

本轮动态 host 中位数比此前基准的 0.851 ms 高，动态端到端从此前 18.164 ms 变为 19.186 ms。没有隔离系统 CPU 负载变化，因此不据此声称加权静态普遍超越动态。可靠结论是同一进程原静态与加权静态的约 18% 改善，且端到端已接近动态。

成本来自 token 64–71 的历史 trace，本次性能验证也是这组输入，尚未验证跨输入泛化，因此保留为可选策略。此阶段未减少 notify 次数。

验证：本地与服务器 host 单元测试通过；A3 加权 VEC 链与 CUBE→VEC 链共 40 次变更输入重放通过；最终共享图版本的 BS8 单层 3 次重放、8 行 CPU 参考（含 logits、FAI、gate/topk、norm、KV cache）通过。完整 48 层精度问题仍按此前要求暂缓，性能结果不表示完整精度已通过。

服务器日志：

- `logs/host-cost-build-shared-20261013.log`
- `logs/static-cost-smoke-20261013.log`
- `logs/bs8-cost-schedule-shared-layer1-check-20261013.log`
- `logs/bs8-cost-schedule-shared-20261013.log`
