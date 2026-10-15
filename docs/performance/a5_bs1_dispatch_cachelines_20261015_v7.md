# 第七轮：连续任务布局后，检查 cacheline、共享和 HBM 访问

本轮只离线分析用户采集、阅读代码和编译期检查。没有启动 CPU/NPU 运行测试、服务或推理，没有修改 SDK 或运行时代码。

## 连续布局生效，但 dispatch 变化很小

采集：`sglang_npu/mega_profile/profile_20261015_230828_002955990/`，日志 `log.10.15.10`，device 0 PID 3576468。112 个设备图、8 个自动 trace；全部静态 metadata 均含 `static_task_layout=lane_contiguous`，确认新布局已加载。

继续排除首个 AllReduce 的快慢卡等待，全部卡部分窗口中位数：

|图，ms|上一轮|本轮|历史动态|
|---|---:|---:|---:|
|DRAFT 1|2.061179|2.083079|2.064357|
|TARGET|20.618883|20.483433|19.871324|
|DRAFT 3|2.480883|2.479243|2.475952|

TARGET 缩短约 0.135 ms / 0.66%，仍在之前的采集波动内。本轮 TARGET 选择 earliest_ready_gap_fill（baseline 21.835285 ms，candidate 20.709830 ms），前轮为 earliest_ready；MoE swiglu 的窗口也由约 3.596 ms 变为 3.465 ms。不能将总体缩短唯一归因于连续布局。

TARGET/device 0，首通信后事件，六次采集汇总：

|dispatch 统计|上一轮|本轮|
|---|---:|---:|
|单事件平均 us|0.904710|0.902660|
|P50 us|0.723|0.694|
|P90 us|1.688|1.735|
|每图全核累计中位数 core-ms|35.005173|34.941525|

平均只变化约 2 ns，不能认为 dispatch 得到清楚的改善。连续布局去掉了一次队列索引访问，但保留 dcci、同步信息预取、字段解码和 profiling barrier/记账。

## 对齐检查

本地 CANN 9.1.0 的 `basic_api/impl/utils/kernel_utils_constants.h` 在 `__NPU_ARCH__ == 3510` 分支将 `CACHE_LINE_SIZE` 定义为 64。以下结构由编译器 `static_assert` 校验，检查文件在 `/tmp/a5-perf/check_dispatch_layout.cpp`，仅 `-fsyntax-only` 编译，没有执行程序：

|数据|sizeof / 步长|对齐及访问方式|
|---|---:|---|
|TaskEle|64 B|类型 alignof=64；连续任务数组每 lane 占独立区间，运行中只读|
|CounterSyncInfo / HostCounterSyncInfo|64 B|类型 alignof=64；序列化段起点按 64 对齐，运行中只读|
|TaskStat|64 B|profiler 每 lane 使用自己的 Metrics 区域|
|Metrics|640064 B|header=64 B，记录段从 offset 64 开始，整个 stride 是 64 的整数倍|
|StaticTileCost|64 B|类型 alignof=64，每个队列位置独立写入|
|counters|4 B|A5 COUNTER_INTERVAL=4；一条 64 B line 可容纳 16 项，多核 atomic 更新|
|offsets / counterDepList|4 B 元素|打包只读数组，不保证每个元素/列表独占一行；offsets 每 lane 启动时读取|

TaskEle 和 profile buffer 使用独立 aclrtMalloc 分配；同步 blob 上传后，CounterSyncInfo 的相对段偏移也按 64 对齐。因此在分配接口约定下，device 结构起点和步长均对齐。官方 [aclrtMalloc 文档](https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/910beta3/API/runtimeapi/aclcppdevg_03_0095.html)规定返回首地址 64 字节对齐；不能把“申请 size 向上取 32 字节”误读为首地址只保证 32 字节。

原始 metadata 没有实际设备指针，本次没有附加设备运行来读取地址；结论是源码布局、编译期结构和分配接口合同的核对，不是新采集了地址日志。普通只读列表的紧凑存放也不等于伪共享。

## 哪些共享值得怀疑

### dispatch 的任务描述已按 lane 分开

连续布局已按每个 lane 的任务出现次数物化描述，MIX 的三个参与 lane 各有自己的 TaskEle 副本，counter/依赖关系仍共用。因每条描述恰好 64 B，lane 区间交界也是 cacheline 边界。继续复制全图成 96 份不会消除已经不存在的 TaskEle 写共享，反而增加工作集和上传量。

CounterSyncInfo 在 MIX 参与者之间仍可共享，但它只读。共享只读 cacheline 不会产生通常所说的“不同核写不同字段导致 line 反复争夺”的伪共享。可能存在共享缓存/访存端口争用、标量访问延迟或缓存维护成本，但仅凭同地址读取不能认定瓶颈。

### counters 同时有潜在伪共享与真实共享

从本轮 device 0 TARGET 实际上传同步图，按 slot ID×4/64 分组，并逐 lane 扫描保留的 notify：

- 2041 个有通知贡献的 counter，分布在 421 条 cacheline。
- 其中 212 条 line 包含多个活跃 counter，且涉及多个写入 lane：存在不同地址写入同 line 的潜在争用布局。
- 1772 个 counter 本身有多个写入 lane，是对同一地址的真实共享。150 个 counter 各有来自 96 个 lane 的通知贡献。

这些统计不包含发生时刻，不能证明这些更新实际同时发生，也不能证明 A5 atomic 按整条 line 串行化。需要受控测量才能确认代价。

将每个 counter 改为独占 64 B 只能隔离不同 counter，不能解决同一个 counter 的多生产者 atomic 归约。而且 counter 更新发生在 notify、轮询在 wait；它们可以间接改变下游交接，但不是 dispatch 头部的 TaskEle 读取本身。

## HBM 与每核复制的判断

96 个 lane 并发访问 HBM 是正常执行方式，不能据并发核数推断性能差。当前 task 描述约 2.5 MB/次 TARGET，20 ms 量级下仅按描述有效字节折算约 0.12 GB/s，这个子流量本身不支持“dispatch 已把 HBM 带宽打满”的结论。该计算不含 cacheline 重取、profiler 写入、counter 自旋或模型算子数据；也没有硬件带宽、cache miss、atomic stall 指标，不能据此排除全图其它流量的竞争。

把只读数据复制到每核独立的 **HBM** 地址，仍需要读取 HBM，不会自动变成本地 SRAM 速度；还可能损失共享缓存复用。若做元数据私有化，应只复制每 lane 实际需要的同步描述/小列表，并验证是否减少 miss/延迟。task 描述这一层已经完成私有化。

共享 counter 不能直接复制成每核各一份后让消费者只看自己那份：它必须知道全部生产者完成。若所有生产者更新所有副本，会增加通知扇出；若改为每核独立贡献再归约，需要新的完整同步设计，不能只 memcpy 几份并修改指针。

## 后续优先级

1. 优先核对静态不可变任务表的 dcci 策略，并提前预取下一任务；在确认跨 launch 可见性后做单独修改。现有证据不支持继续扩大 TaskEle 副本。
2. 如果进一步尝试同步描述私有化，只复制当前 lane 使用的只读 metadata，保持共享 counter 地址与 MIX 条件不变，分别判断结果。它仍是待验证的访问局部性假设。
3. 若专门验证 counter 伪共享，静态路径可考虑对活跃 counter 重新编号并隔离 cacheline，保持动态原实现；记录额外 reset 容量和真实共享残留。不要全局把 A5 COUNTER_INTERVAL 从 4 改 64 并将结果归于 dispatch。所有全局槽位一律 64 B 会使计数器容量与 reset 字节数增至 16 倍。
4. profiler barrier 与部分 GM 记账仍计入 dispatch，不通过移动计时结束点制造收益。最终仍看 profiling OFF 的完整图和端到端性能。

附件 `a5_bs1_static_dynamic_20261015_v7_captures.csv` 含六组共 672 个设备图记录。中间结果 `/tmp/a5-perf/round7-bs1-stats.json`、`round7-phase-latencies.json`、`round7-counter-cachelines.json`。本轮未提交或推送。
