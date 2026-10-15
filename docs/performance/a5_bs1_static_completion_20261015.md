# 静态同步：利用已完成生产者精简等待和无读者通知

后续用户实测：22:42 采集中，TARGET 每卡本阶段实际删除 2763–2771 项等待和 2688–2696 次通知，覆盖接近预估；TARGET 部分窗口只改善约 0.31%，不足以确认稳定总体收益。见 [第六轮实测分析](a5_bs1_static_dynamic_20261015_v6.md)。以下保留实现时的机制与验证记录。

这是第五轮分析后的实现记录。用户此前的两轮采集只验证上一版等价 counter 合并；本版尚无新的运行和性能结果。

## 修改

新增 `blade/builder/include/launch_plan/static_completion.h::coalesceStaticCompletedDependencies`，接在现有通知合并、等价 counter 合并、重复等待精简之后。只改静态 prepare 的私有上传镜像，不改原始 DAG、固定队列、任务 ABI、device kernel、atomic 指令或 fusion 配置。dynamic 不调用此处理，正常 revision 缓存命中后的 replay 不扫描图。

此前等待去重只记住“本 lane 曾观察这个 counter 为零”。新阶段逐 lane 维护已证明完成的生产者 tile 集合：

1. 先验证队列覆盖、MIX 的 3 lane / 普通 tile 的 1 lane、同步偏移、初始 counter 与全部 lane 加权通知的精确一致性；初始值和 reset 副本都必须匹配。通知多重性在验证时原样计数。
2. 某个 counter 完整等待后，其所有生产者的 kernel 都已完成；记入当前 lane 的证明集合。若这些生产者之前已经全部完成，则这一项等待可省略。
3. 某个普通单 lane tile 执行后也可记为已完成：共享 `ExecuteTile` 的 AscendC/Triton 分支均在返回、推进队列前执行 `pipe_barrier(PIPE_ALL)`。不把单个 MIX lane 的执行当成整个 MIX 完成。
4. MIX 的等待元数据由三个 lane 共享；只有所有参与 lane 都有先前完成证明，才真正删除该项。不同 lane 的证明独立，不能互相借用。
5. 算出全部保留等待后，统计整个图的剩余读者。只要还有任何消费者读取某 counter，就完整保留其通知及初值；没有读者时才删除全部对应通知，并将 counter 及 reset 副本置零。
6. 所有重写先完整准备，最后统一提交，避免共享 dep-list 输入范围被边读取边覆盖。空生产者条件的等待保守保留。

证明依赖队列内先后及已完成的依赖条件，不依赖测量时间、op 名称、tile 数相同或某个卡先到达。准备阶段的证明集合每次重新建立，不能跨 launch 使用完成状态。每次 launch 原有 counter reset 仍执行。

## 预期覆盖与限制

第五轮真实上传图的离线分析显示，TARGET 每卡还有约 2764–2771 项等待符合此充分条件，之后约 2689–2696 次通知没有读者；主要落在 AllReduce→RMS→Quant 交接。它们分别约占当时剩余等待的 4.9%、通知的 6.75%。

这是旧输入、旧固定队列的离线覆盖，不是当前实现已跑出的统计，也不是预计毫秒收益。本版会影响一次性 cost sampling 和 tune 的候选实测，最终选择的队列也可能变化，所以下轮以实际 metadata 为准。不同时修改静态 dispatch 的缓存策略，以便单独判断本项结果。

## Profiling

原累计删除字段包括新阶段的删除量。增加三个可直接核对的字段：

- `wait_checks_removed_by_completion`：本阶段单独删除的等待项，按参与 lane 加权。
- `notification_updates_removed_without_readers`：本阶段删除的无读者 atomic 更新数，保留原有重复贡献计数。
- `counter_groups_without_readers`：本阶段删除通知的有贡献者 counter 组数。

`files.sync_graph` 仍导出原始图与实际最终上传图，包含修改后的 `wait_after`、`notify_after` 和 `counters_after`。旧字段 `counter_groups_after` 是之前等价合并阶段的结果，不能误读为本次全部处理后的最终 counter 组数。SGLang 转换器不需要为新增 metadata 字段做修改。

## 验证和部署状态

新增 `tests/unit/test_static_completion.cpp`：覆盖同 lane 完成、跨 lane 剩余读者、生产者集合包含关系、MIX 部分完成和全部消费者 lane 的证明、通知多重性、共享 dep-list 范围、与既有三个阶段的组合、重复 reset 及非法元数据拒绝。程序包含小图全部队列交错的检查逻辑。

按照此前不要启动测试的要求，程序只分别以 A5 / A3 的 counter 间隔编译，**未执行**。两份编译通过，仅有既有 `utils.h` 的 unused parameter 警告。A5 host runtime 编译/链接和 `git diff --check` 通过；没有启动 CPU/NPU 测试、推理或服务，没有重编或改动 device 入口/独立算子。不能将编译通过表述为正确性回归或性能通过。

`libmega.so` 已原子同步到 `build/blade/runtime/` 和 `output/lib/`，SHA256：

`c9214a33586c71bb99cceeeeae8e3d8fe1f439bf069cddb18be8a48d69ed9638`

`libbuildGraph.so`、`ascendmk_rt` 未更新。原子替换文件保留运行中旧进程的映射，不干预用户服务；重启服务后才加载新库。

备份：`/tmp/a5-perf/static-queue-opt-sdk/backup_completion_20261015_220856/manifest.json`。
安装清单：`/tmp/a5-perf/static-completion-install.json`。
编译日志：`/tmp/a5-perf/static-completion-opt-build.log`、`static-completion-unit-build.log`、`static-completion-unit-a3-build.log`。

未提交、未推送。
