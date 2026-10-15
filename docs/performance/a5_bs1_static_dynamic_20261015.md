# A5 SGLang BS1：static / dynamic profiling 分析

本次只读取已有采集和代码，没有启动服务、推理或测试，没有修改调度实现。

## 数据与口径

用户提到的 mega_profiling 实际定位为 `/mnt/share/x00464572/sglang_npu/mega_profile`。其中两组采集：

- static：PID 3185165–3185172，日志 `sglang_npu/log.10.15.2`，16:52 的 MK profile。
- dynamic：PID 3200030–3200037，日志 `sglang_npu/log.10.15.3`，17:03 的 MK profile。
- 每组 8 卡，每卡 graph 1 两次、graph 2 六次、graph 3 六次；共 224 个设备图采集。graph 2 为 TARGET，graph 1/3 为 DRAFT。后续日志中的 BS4、graph 4/5 不纳入本分析。
- 两组 metadata 均为 clock_mhz=1000、block_dim=32、core_count=96；dynamic 有两个 AICPU scheduler。日志均为 aicore=ON、filter_level=1。
- raw 八列依次为 ph/cat/name/pid/tid/ts/dur/graph_id，core ticks / 1000 得到微秒。tile 7777/8888/9999 分别为 dispatch/wait/notify，其余为 kernel。
- 对每次图计算最早事件开始至最晚事件结束，不把各核重叠 duration 的和当作墙钟时间。最大单核事件数 2831，未触达当前代码的事件容量上限。
- 附件 CSV 是 device 0 每次图的原始时长、首个通信窗口和通信后剩余时间。原始采集保留不动。

## 结论

静态 tune 已执行且生效。主要差距在 TARGET，DRAFT 差距很小。当前证据支持“关闭 fusion 后的更多依赖边界，以及固定队列中的消费者 tile 启动分散”，不支持“所有大算子的计算都变慢”。静态不能自动替代 fusion 的收益。

现有采集同时有很强的 TP 到达时间差。原始 profile 图时长不能直接当作稳定性能，更不能用 static.wait / dynamic.wait 的比值解释性能比例。

## 先排除 TP 到达时间差

第一轮 TARGET：

|模式、rank|图总时长 ms|首个通信 kernel 窗口 ms|首个通信结束后至图结束 ms|
|---|---:|---:|---:|
|static 0|32.879|11.120|21.626|
|static 2|21.768|0.016|21.621|
|static 6|40.911|19.153|21.626|
|dynamic 0|24.046|3.757|20.175|
|dynamic 2|20.307|0.026|20.169|
|dynamic 6|35.357|15.070|20.175|

同一次图不同 rank 在首次通信后剩余时间几乎一致，而首次通信窗口相差十几毫秒，说明图入口存在明显的 rank 到达时间差。该证据来自各设备内部时间差，不要求跨设备 syscounter 绝对对齐。

用户确认首次 AllReduce 延迟通常来自快慢卡，profiling 影响较大。这里按采集扰动造成的 TP 到达差处理，从静态退化的主要归因中排除。当前源码 profiling 路径每次图同步、导出 HBM 并写文件，首次开关切换也涉及状态准备；本次没有 host trace，不进一步把这段到达差唯一归因于某一种 IO 操作，也不据此推断非 profiling 时有同等延迟。

为减少该干扰，比较 device 0 每次图“首个 AllReduce（动态为相应 fused kernel）结束之后”的时间中位数：

|图|static ms|dynamic ms|差值|
|---|---:|---:|---:|
|DRAFT graph 1，2 次|2.1244|2.0678|+0.0566 ms，+2.7%|
|TARGET graph 2，6 次|21.6289|19.8715|+1.7574 ms，+8.8%|
|DRAFT graph 3，6 次|2.5291|2.4773|+0.0518 ms，+2.1%|

这是诊断用的部分图窗口：排除了首个通信及其之前的工作，静态与动态该通信的融合范围也不同，不能作为正式完整图 benchmark。补充交叉检查：每次 TARGET 在八卡中取最小图窗口，再对六次取中位数，static 21.7754 ms、dynamic 20.0038 ms，差距约 1.77 ms，同样指向 TARGET。

## tune 正常，不是未使用优化队列

`log.10.15.2` 中，8 个 rank 的三个 BS1 图均 selected=True，samples=3。device 0：

|图|baseline ms|candidate ms|收益|
|---|---:|---:|---:|
|1|2.24189|2.20673|1.6%|
|2|21.62057|20.66507|4.4%|
|3|2.74330|2.65668|3.2%|

这些是 tune 当时的主机同步测量，与逐事件完整 profiling 的测量开销不同，不能直接相减。

## 差距的来源

### 1. fusion 关闭增加了真实执行和依赖边界

TARGET 静态 2203 ops，动态 1892 ops。差别完全落在以下集合：

|类型|static 个数|dynamic 个数|
|---|---:|---:|
|allreduce_kernel|156|0|
|add_rms_norm|156|0|
|tiled_dynamic_mx_quant_mk|237|82|
|fused_all_reduce_add_rms_norm_dynamic_mx_quant|0|155|
|fused_all_reduce_add_rms_norm|0|1|

即动态把 156 个通信/归一化链（155 个还包括量化）合成 156 个算子，少了 311 个图节点。算子数静态多 16.4%；TARGET raw 事件数约 static 155.3k / dynamic 146.3k，多约 6.1%。

静态队列只消除了运行时派发决策，并不会自动消除独立算子之间的中间张量读写、依赖 counter 更新、tile 重新进入和跨核交接。因此“静态收益与 fusion 完全重复”的假设不成立。

### 2. 固定队列/生产者消费者交接值得优先优化

各取一份图窗口最短的 TARGET，按每个 op 的所有核 kernel 事件计算 `[min(start), max(end)]`，再按同名算子求和：

|算子族|static ms|dynamic ms|
|---|---:|---:|
|tiled_matmulA5_fp8_transB_matmul|3.7343|2.5063|
|matmul_mxfp8|2.9353|2.3834|
|MoE grouped matmul swiglu|2.9057|2.9879|
|MoE grouped matmul finalize|2.2551|2.3087|

两种 matmul 的图节点数相同，但静态单 op 的 tile 执行窗口更宽；MoE 两个大算子却相近。前一种 FP8 matmul 的全核 kernel duration 总和，静态并没有更高。这更符合 tile 启动分散、消费者等待/固定队列排队，而不是矩阵计算本身吞吐下降。fusion 对生产者发布节奏的改变也会影响这些窗口，当前两组图不能把 fusion 与调度算法的贡献严格分离。

注意：这里的窗口和包含并行重叠、核间启动差，**不是墙钟贡献分解，不能把各行差值直接相加成收益预测**。

对应代码：`blade/builder/include/launch_plan/static_schedule.h` 当前采用逆向关键路径 rank、预测可用时间选核、向固定队列尾部追加，full-width MIX 绑定物理 group。执行见 `blade/runtime/core/static_aicore.cpp`，队首 tile 不 ready 时直接等待，不能跳到队后 ready tile。成本见 `aicore_task.h` 和 `static_tuning.h`，三次同输入 tile cost 中位数只覆盖 dispatch/kernel/notify，未建模跨 rank 到达差和后续输入变化。这些是优化方向，单凭现有 profile 尚不能证明某个具体队列位置是唯一瓶颈。

### 3. 不应直接比较 wait 总量

TARGET 跨采集的全核 wait duration 中位数约 static 1891.7 core-ms、dynamic 388.3 core-ms。静态把大量空闲记在队首依赖等待上；动态等待 scheduler 发来任务时，时间落在事件之间，没有独立 wait 事件。动态还把融合内部同步记入 fused kernel。必须把静态 wait、动态无事件空档及融合内部同步一起看，不能声称静态调度等待多了近五倍就慢了近五倍。

## 优化顺序

1. **先改善观测，保持现有两种配置。** 导出缓冲到 session 结束后批量写盘；或由后台线程写独立、生命周期受控的 host 缓冲，避免推理线程逐图写文件。给两种模式补同口径图入口/出口、任务到达/等待标记。最终收益用 profiling OFF 的 TARGET、DRAFT、decode iteration 和 TPOT 评估。仅移动文件 IO 不能保证消除所有 rank skew，也不应拿它当正式性能优化结论。
2. **按用户当前 static 无 fusion 的约束先优化队列。** 优先通信后 quant→matmul 和 MoE 后下一层的关键消费者；从 trace 重建 tile ready/start/finish，区分真实依赖等待和“队首阻塞而队后已有 ready tile”。先做 host 排程模拟与消费者亲和性、通信优先级、可用间隙插入，避免全量改变运行时机制。full-width MIX 组归属与跨 lane 次序必须一起保持，防止同步死锁。若仍有明显阻塞，再考虑受限 ready window；MIX 任务不能让 AIC/AIV 各自独立跳过。
3. **增强 tune 的代表性和候选覆盖。** 不只比较一个加权候选：增加关键通信链优先、消费者亲和、减少队首阻塞的候选。覆盖不同上下文长度和实际 MoE 路由，避免同一输入三次样本决定所有后续请求。TP 参与同一组候选验证，以最慢 rank 的完整图同步时间为准；保留 baseline 回退。不要简单把实测 wait 加入 tile cost，等待含依赖和其他 rank 的工作，直接相加会重复计费。
4. **若目标是让 static 超过当前 dynamic，后续需要隔离 fusion 的贡献。** 在不增加第三种配置的前提下，做内部诊断用的同图对比；如允许静态内部做安全融合，优先 156 条通信→add/rms→quant 链，并验证融合后 tile/物理组同步约束。保持 static 关闭 fusion 时，队列改进必须同时补偿这部分损失，不能保证单靠静态排程就反超。此项是方案，尚未改配置或实现。

先以恢复 TARGET 约 1.5–1.8 ms 的相对差距为观察目标，而非已承诺收益；DRAFT 当前只有约 0.05 ms 差距，优先级低。现有数据不足以给出每项优化可独立兑现的毫秒数或完整端到端加速比例。


## 实现进度

按本报告的队列方向已实现 earliest_ready、gap_fill 候选及 TP 最慢卡评分，保留基线回退；细节与编译产物见 [交接文档](../a5_glm52_debug_handoff.md)。仍保持静态无 fusion。新增代码仅完成编译和静态检查，没有启动测试，不能用本报告的旧数据作为新实现的性能结果。跨上下文校准、异步 profiling 落盘尚未实现。
