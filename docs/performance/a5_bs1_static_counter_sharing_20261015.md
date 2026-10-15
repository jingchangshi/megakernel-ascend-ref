# 静态同步优化：合并等价完成条件

后续状态：用户已完成 20:52 / 20:53 两轮测试。真实 TARGET 每卡通知删除约 23.8%，部分图窗口相比上一轮改善约 1.3%–3.0%，仍慢于历史动态。详见 [第五轮实测分析](a5_bs1_static_dynamic_20261015_v5.md)。以下保留实现完成时的机制与验证记录。

## 为什么改这个方向

上一轮采集（19:29，log.10.15.7）确认 TARGET 的 56607 个等待项没有任何一项被 lane 内重复等待精简删除，通知合并每卡也只删除 52278 次中的 0–4 次。继续局部去重没有足够覆盖。

构图代码为普通消费者 tile 分配独立 counter。不同 counter 名称不意味着不同的完成条件：多个消费者的完整生产者集合可能相同。它们仍并行执行，只需要共享一个“生产者均已完成”的条件，而不必让每个生产者逐一通知每个消费者。

例如 A、B 都产生 C、D 所需的数据。原来 A 和 B 各通知 C/D 两个 counter，共 4 次 atomic；若两个 counter 的完整贡献者一致，可以各通知一次公共 counter，共 2 次 atomic。C 和 D 仍各自执行，均须等 A、B 完成。这只是机制示例，**不是实际 GLM 的覆盖数量或收益预测**。

已有 raw trace 没有 counter identity，现有 DOT 汇总了 op 级边，不能据此计算真实精确覆盖率。此次在完整 ctx 和固定队列准备阶段做精确匹配，只有找到完全等价条件才修改；匹配数量记录在下一次 profiling 中。没有将历史数据包装成新优化的验证结果。

## 实现

新增 `blade/builder/include/launch_plan/static_counter.h::coalesceStaticCounters`，顺序为：

1. 按既有算法合并同 lane 的通知贡献。
2. 验证队列覆盖、通知范围和初始计数；为每个 counter 构造贡献者 **全局 tile ID 多重集合**。
3. 对非空、完全相同的多重集合建立一个 canonical counter。哈希仅用于查找，实际比较完整集合；仅初值相同、同 opId 或同物理组不构成等价。
4. 每个生产者保留发往 canonical counter 的原有通知，删除发往别名 counter 的通知；通知重复次数原样保留，不把多重集合当作集合。精简前后 canonical counter 的初始值一致。
5. 将消费者等待指向 canonical counter，同一任务内部映射成同一个条件的项只保留一次；未再使用的别名 counter 初始值置零。
6. 在重定向后应用已有 lane 内重复等待精简。

MIX 的每个贡献节点仍包含全部三个参与 lane：集合使用 producer tile ID，初始计数按该 tile 的 lane 数加权。不能把 MIX 的三次发布当成一次；只有 AIC 或一个 AIV 完成时不能释放消费者。不同 counter 的生产者 tile 集合相同，就意味着它们包含相同的 lane 贡献和重复次数。

所有通知来自生产者算子执行后的 PublishTile。保留 counter 的发布可能早于原来循环中某个别名通知，但此时相关生产者的算子工作已完成；不以发布循环里的先后作为新的数据依赖。

只改准备阶段的私有上传镜像，原始 DAG、固定队列、task/kernel ABI、原子指令及每次 launch 的 counter reset 流程不变。dynamic 不使用这个处理；static 仍关闭 fusion。候选策略和一次性 tune 回放数量不增加。revision 缓存命中后的正常 replay 不增加 host 图扫描。

## 可检查的 profiling 数据

原有 `static_sync` 四个字段仍保留，累计值包括通知合并、等价条件合并及重复等待精简的对应效果。新增：

- `counter_groups_before / counter_groups_after`：等价条件合并前后有贡献者的 counter 数（在既有通知合并之后计算）。
- `notification_updates_removed_by_alias`：本次等价合并单独删除的 atomic 更新数，按实际参与 lane 加权。
- `wait_checks_removed_by_alias`：任务内部因等价映射合并的等待项数，按 lane 加权。
- `wait_checks_removed_by_queue`：重定向后由队列顺序证明可省略的等待项数。

这些是同步工作量，不是毫秒收益，也不是 while 自旋指令计数。先看 TARGET 的实际覆盖，再用 profiling OFF 的完整图、decode iteration 和 TPOT 判断收益。

每个 worker、graph、policy 仅在 profiling 时导出一次：

```text
mk/device_<id>/worker_<pid>/metadata/
  static_sync_<pid>_<device>_<graph>_<policy>.json
```

各次采集 metadata 的 `files.sync_graph` 指向它。包含 graph ID、策略、queue offsets/global tile IDs、原始 successor edges、各 tile 优化前后的 wait/notify counter IDs、counter 初始值。counter ID 按槽位表示；`counter_interval` 给出字节间隔。不含张量内容和进程地址。原始和优化后视图分别来自原始同步镜像及实际上传镜像，可离线复核，避免再次只能凭等待时长猜测。

## 验证状态

新增 `tests/unit/test_static_counter.cpp`，覆盖完整贡献者相等/不等、不同 tile 同初值、MIX 三 lane 完成、通知多重性、多个优化步骤组合、共享 dep-list 输入范围及不一致初值拒绝。C++ 程序已编译，但按此前测试暂停要求没有执行；本轮没有运行 CPU/NPU 测试，没有启动或重启服务。

A5 host runtime 编译/链接及差异检查通过。设备入口和独立算子未变，无需本轮重编；buildGraph/ascendmk_rt 版本不变。新 libmega 已原子同步到 build 和 output/lib，SHA256：

`ddb1399c8989e3acda10a0bd816b3a4d2c7df4393c8b46b65e59760ca1979783`

备份和清单：`/tmp/a5-perf/static-queue-opt-sdk/backup_counter_20261015_195323/manifest.json`；编译日志 `/tmp/a5-perf/static-counter-opt-build.log`。运行中的旧进程继续使用旧映射，重启才生效。未提交、未推送。

**当前不能声称实机正确性通过，也不能承诺加速。实际 GLM 等价条件合并数量仍需新 metadata 确认；若该数量仍小，应据新导出的完整同步图调整方向。**
