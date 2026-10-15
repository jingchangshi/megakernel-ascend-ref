# 第四轮 BS1：重复等待精简没有覆盖 TARGET

本轮仅分析已有采集，没有启动服务或测试，没有修改调度/运行时代码。

数据：`/mnt/share/x00464572/sglang_npu/mega_profile/profile_20261015_192926_217266870/`；日志 `log.10.15.7`；8 卡 PID 3336966–3336973；112 个设备图采集，8 卡自动 trace 均已生成。

## 直接结论

性能基本不变的主要原因已被新 metadata 证实：重复等待精简在 TARGET 上没有命中。不是开关没有生效，也不是采集没加载新库；`static_sync` 字段已存在，而且所有卡统计一致。

|图|每卡原等待项数|每卡删除数|比例|
|---|---:|---:|---:|
|DRAFT graph 1|3086|0|0%|
|TARGET graph 2|56607|0|0%|
|DRAFT graph 3|4038|67|1.66%|

这些值在各图的所有捕获和全部 8 卡上相同。1.66% 是等待项占比，不是 DRAFT 耗时收益，更不是整体性能收益。上轮把重复等待当作下一项可能有收益的优化，预期偏高；本次数据明确否定了其对主要图的收益假设。

TARGET 原通知更新每卡 52278 次，已有通知合并只删除 0–4 次（最高不足 0.008%）；当前任务分配下，按 lane 做等待/通知去重的覆盖率都极低，不应继续在这个局部方向加复杂度。

## 实际设备窗口持平

沿用之前口径，device 0 每次图首个 AllReduce 结束后至图结束的窗口，取本轮/上轮各次采集的中位数。排除首通信的快慢卡等待；这只是部分图诊断窗口，不是完整图 benchmark，也不是严格同场对照。

|图|上轮 ms|本轮 ms|变化|
|---|---:|---:|---:|
|DRAFT graph 1|2.093866|2.098000|+0.20%|
|TARGET graph 2|20.953047|20.961553|+0.04%|
|DRAFT graph 3|2.544012|2.546067|+0.08%|

TARGET 只相差约 8.5 us，而本轮单次剩余窗口在 20.60–21.41 ms 间波动，不能当作可辨识收益或退化。DRAFT graph 3 虽然删除了少量等待项，也没有观测到窗口改善。

TARGET 算子族 kernel 执行窗口累计中位数（各 op 的 min(start) 至 max(end)，包含并行重叠，不能相加为墙钟分解）：

|类型|上轮 ms|本轮 ms|
|---|---:|---:|
|FP8 transB matmul|2.4246|2.4437|
|matmul_mxfp8|2.4260|2.4349|
|MoE swiglu grouped matmul|3.3780|3.3809|
|MoE finalize grouped matmul|2.2818|2.2840|
|dynamic mx quant|1.1092|1.1071|
|add_rms_norm|0.9027|0.9065|

核心计算与量化/归一化窗口均基本持平，没有某个计算算子出现足以解释结果的新退化。原始 AllReduce 窗口含首次通信到达差，因此不把该族累计值下降当作加速证据。

## 为什么没有可删的重复项

`blade/builder/src/launch_planner.cpp` 构造同步元数据时，普通前驱依赖汇总到每个消费者 tile 自己的 counter（offset = 全局 tile ID × COUNTER_INTERVAL），虚拟汇合节点才可能供多个消费者共享同一个 counter。

因此，多次等待不等于重复等待同一个 counter。不同 tile 的独立依赖、不同 lane 的首次观察，以及 MIX 其他 lane 尚未满足的依赖都不能由这次精简删除。TARGET 的 0 命中说明当前队列内没有满足本次严格删除条件的机会；不能据此认为这 56607 项都没有必要。

`coalesceStaticWaits` 的扫描只发生在静态 prepare/cache miss，不在稳态 replay，所以本轮也没有给每次推理加一遍 host 扫描。它会增加一次性准备工作，但无法解释稳态吞吐的明显变化。

## 不要用 tune 数字宣称这次优化成功

本轮 TARGET tune：baseline 22.545735 ms，critical_path 21.711570，earliest_ready 21.531780，gap_fill 21.618985，earliest_ready_gap_fill 21.435780，选组合候选。

上一轮选 earliest_ready（21.584060 ms），baseline 22.769970 ms。两轮 baseline 本身变化，选中的候选也不同；本轮所有 TARGET 等待精简数为 0，不能把 candidate 时间降低归功于重复等待精简。组合/非组合候选差距约 0.10 ms，仍需同场重复测量才能判断稳定性。

## 后续应换优化方向

1. 停止继续堆叠 lane 内重复等待/通知去重和相近队列候选；本次已有清楚的低覆盖证据。保留统计用于诊断，不将这项修改计为已兑现的性能收益。
2. 先做内部同图对照，隔离调度与 fusion 的作用：当前 dynamic 是 1892 ops、static 是 2203 ops，二者并非相同执行图。仅在诊断 driver 中控制同图比较，保持现有生产环境 dynamic/static 两种配置不变、不擅自开启 static fusion。
3. 在保持 static 无 fusion 的约束下，关注图级同步结构：156 条 AllReduce→Add/RMS→Quant 链的真实依赖边、跨核交接和生产者完成到消费者启动的间隔。后续削减必须依据完整 tile/counter 图和所有参与 lane 的完成证明，不能仅因队列有先后就跳过首次跨核等待。
4. 为下一项图级改动导出计数器的读者/贡献者与队列位置，先给出可减少的同步项数量和关键路径覆盖，再改实现。当前 trace 没有 counter identity/完整 DAG，不能用全核 wait 总量推算可回收毫秒数。
5. 新采集缺少同轮 dynamic 基线，profiling 会引入 host 导出和 TP 到达扰动。最终用 profiling OFF 的完整 TARGET、DRAFT、decode iteration、TPOT 验证；目前无法把剩余动静态差距全部归因于 fusion，也不能保证关闭 fusion 的静态必然反超动态。
