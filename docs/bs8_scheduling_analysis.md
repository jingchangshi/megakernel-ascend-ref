# BS8 动静态性能差异分析（优化前，2026-10-13）

本文保留加权编排和通知合并之前的分析证据。当前实现及最新结果见 [static_warmup_cache.md](static_warmup_cache.md)。文中代码引用以函数为准，历史行号不再保留。

该阶段结论：轮转静态版本省下了 host 调度开销，但固定队列的负载分配、依赖等待，以及额外的记分板通知抵消了收益。优先优化 host 编排和通知拓扑；单独缩短一次原子加的收益有限。现有数据尚不能把全部差距按原因精确分摊。

## 基准

A3，逻辑卡 6，同一进程，Qwen3-30B-A3B BF16、TP1、48 层、BS8、单 token decode；输入 64–71，position=0，每条序列独立 KV page。关闭 profiling，5 次 warmup，3 轮各 20 次。

| 模式 | 端到端 median | host median | 同步等待 median |
|---|---:|---:|---:|
| 动态 | 18.16352 ms | 0.85093 ms | 17.29617 ms |
| 静态，原 counter 读取 | 23.768745 ms | 0.15959 ms | 23.60022 ms |
| 静态，优化 counter 读取 | 23.022545 ms | 0.15940 ms | 22.861715 ms |

静态比动态慢 26.75%，相比原静态快 3.14%。host 少约 0.69 ms，同步等待多约 5.57 ms。同步等待包含设备执行和同步开销，并非纯 kernel 时间；各项 median 不能精确相加。

数据：`logs/qwen3_perf/bs8_card6_valid_20261013/benchmark.json`。

## 泳道证据

额外抓取完整 48 层 native AICore trace：静态卡 6，动态卡 4，分析各自最后一次 forward。两卡型号一致，但这不是同卡成对的因果实验。

| 指标 | 静态 | 动态 |
|---|---:|---:|
| kernel 事件数（包含 MIX 的各核） | 29,702 | 29,702 |
| notify 事件数 | 29,680 | 22,480 |
| notify 累计核时间 | 54.58 core-ms | 15.89 core-ms |
| GMM up 每层最忙核计算时间 / 平均核计算时间，48 层均值 | 4.05 | 3.09 |
| GMM down 同上 | 3.67 | 3.09 |

GMM 非 inline sync，负载指标取 kernel 段，按执行过该算子的 24 个 AIC 核累计计算时间；包含空 expert 的快速返回。它反映实测负载分布，不代表输入路由在全部 48 层完全一致。

### 1. 固定 tile 数分配不能平衡 MoE 的真实计算量

`blade/builder/include/launch_plan/static_schedule.h` 用最小节点编号做拓扑排序，对应分配逻辑 将 CUBE tile 按全局轮转分给 24 个核。每个核的队列在 launch 前固定；`blade/runtime/core/aicore.cpp` 只取自己的下一项，随后等待依赖，没有跳过未就绪任务或迁移任务的机制。

MoE 每层 up/down 各有 128 个 expert tile。BS8 × top8 只有 64 条路由，expert token 数不均匀；空 expert 很快返回，有 token 的 expert 要执行矩阵乘。静态分配平衡的是 tile 数，动态 `blade/runtime/core/aicpu_manager.cpp` 根据当前在途任务数选择核，能随任务完成调整分配。

第一层两种 trace 的 up/down 都有相同的 20 个耗时超过 10 µs 的 expert tile（以耗时作非空代理，非直接读取 groupList）。静态 up 最忙核累计 203.16 µs，动态 111.98 µs；该层 up→down 完成的时间窗约 257.16 / 190.92 µs。这提供了比单纯统计 tile 数更直接的负载拖尾证据。

48 层 up→down 时间窗之和约 9.224 / 8.429 ms，仅能作为 profiling 下的阶段比较，不能解释全部基准差距。实际路由由中间计算决定，精度问题尚未完成排查，不能假定所有层工作量完全相同。

### 2. 队首等待会放大拖尾，但并非所有等待都能消除

静态队列内前一个 tile 未完成或未就绪时，后续 tile 即使依赖满足也不能先执行。全局按节点编号排列没有按预计耗时、就绪时间或关键路径平衡各核。

从同 expert 的 SwiGLU 完成，到 down kernel 开始：全部 tile 的间隔中位数静态 15.78 µs、动态 8.83 µs，P95 115.62 / 86.96 µs。但其中大量是空 expert；仅看 down 耗时 >10 µs 的 tile，中位数静态反而更低（0.48 / 2.88 µs），P95 为 68.82 / 49.24 µs。因此证据支持检查长尾，不能声称静态每个有效 expert 都启动更晚。

up、SwiGLU、down 在两种模式均有重叠，现有静态实现不是简单的每算子全局 barrier。固定队列问题是丢失局部调度自由度。

### 3. notify 慢既有次数问题，也有共享 counter 的访问成本

`blade/builder/src/launch_planner.cpp` 静态模式关闭 skipPreDispatch；对应分配逻辑 和 对应分配逻辑 只有动态会省略指向 skipPreDispatch 算子的 counter 通知，相关就绪判断由 AICPU 管理。

两种 trace 的 notify 次数差正好 7,200：静态额外包含 6,144 个 GMM down notify 和 1,056 个 moe_compute_expert_tokens notify。静态 GMM down notify 累计 13.18 core-ms，中位数 1.92 µs；静态 QKV notify 中位数 5.55 µs，动态 2.93 µs。counter 轮询与多生产者访问可能带来竞争，具体占比需要单独实验验证。

`blade/runtime/core/aicore.cpp` 的 A3 notify 已采用 `set_atomic_add/s32 + st_atomic + dcci`。因此继续替换同义原子写法不会消除额外通知、共享 counter 的扇入/扇出，或者队首等待。之前批量 store 后再 flush 的实验也未观察到稳定收益。

累计 core-ms 是并行核时间之和，不能直接当作端到端毫秒；54.58−15.89 不能用于解释 4.86 ms 的差距。

## 测量边界

静态 profiling 将 inline sync 的等待提前到算子 Init 前，再单独记录 wait；动态仍保留算子内等待。这会改变重叠，动态 inline kernel 段还包含等待。因此 QKV、FAI、SwiGLU 的两种 kernel duration 不能直接用于判断算子计算是否变慢。

静态 trace span 24.384 ms，动态 AICore trace span 17.312 ms；两者都仅作泳道定位。动态 profiling 的 host 导出也很重，开启 profiling 后的端到端时间不能替代上述关闭 profiling 的基准。静态累计 wait 很大也不等于全部等待可以优化。

## 优化顺序

1. 在 host 静态编排中加入 tile 耗时/关键路径估计，首先处理 expert tile 的最忙核拖尾，同时保持 MIX 配对与依赖正确性。不能只换一个轮转起点。
2. 检查静态额外 notify 的具体 counter 拓扑，优先减少重复的扇出通知、降低共享 counter 竞争。保持原图语义，不能直接照搬动态 skipPreDispatch：静态没有 AICPU 代替它保障就绪。
3. 对等待和 notify 的读取/写回再做指令级优化；以关闭 profiling、同卡同输入的成对基准判定是否保留。

若 host 无法预知运行时 expert 路由，严格静态分配不能保证所有输入都均衡。用历史耗时只能优化代表性输入，应覆盖多组 token。运行时抢任务属于额外调度机制，需要另行决定是否符合静态版本目标。

服务器与本地均保存：

- `logs/qwen3_perf/bs8_static_analysis_20261013/`：静态原始数据与泳道。
- `logs/qwen3_perf/bs8_dynamic_analysis_20261013/`：动态原始数据；服务器另有 capture1 完整导出。
- `logs/qwen3_perf/bs8_analysis_20261013/`：分析脚本、summary.json、动态最后一次 forward 泳道。
