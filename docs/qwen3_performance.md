# Qwen3 A3 动静态性能与静态 profiling

## 优化前基线

环境：192.168.45.21 的 xp_mk，A3 逻辑卡 12，真实 BF16 权重
`/home/weights/Qwen3-30B-A3B`，48 层、TP=1、batch=1、单 token、position=0。
2026-10-12 的每种模式预热 5 次，3 轮各 20 个有效样本；轮次交替模式顺序。
排除权重加载、图首次构建、模式切换、debug 输出拷贝和 CPU 精度参考；关闭 profiling。

| 指标 | 动态 | 静态 |
| --- | ---: | ---: |
| 完整 forward 中位延迟 | 15.101 ms | 16.615 ms |
| 完整 forward P95 | 15.650 ms | 16.664 ms |
| host 调用中位耗时 | 0.937 ms | 0.752 ms |

当前静态端到端慢约 **10.0%**，host 调用少约 **19.8%**。这些数字是单 token
forward 的墙钟耗时，不包含采样或完整生成流程。`sync_wait_ms` 是提交后等待 stream
完成的时间，不能当作纯 kernel 时间。首次调用在 JSON 的 `cold` 字段单独记录，
两种模式共用一个进程，不能作为独立冷启动对比。精度验证与性能测试分开进行，
当前完整模型精度问题仍待处理。

原始结果在服务器仓库的 `logs/qwen3_perf/baseline_card12/benchmark.json`。

## 2026-10-13 Host 优化阶段

该阶段保留两项 host 改进：外部地址未变时跳过全量 IO 重绑；Qwen3 用版本化静态
入口在 plan/绑定未变时跳过每次的 op、tiling、同步 blob 和队列内容比较。
图生成、记分板、tile 分配和设备 kernel 保持原设计。

卡 12、真实 BF16、完整 48 层、单 token、TP=1、同一进程、每种模式 60 个样本：

| 指标 | 原行为 | 优化后 | 降幅 |
| --- | ---: | ---: | ---: |
| 静态 host 中位耗时 | 0.757 ms | 0.171 ms | 77.4% |
| 静态端到端中位延迟 | 16.763 ms | 16.241 ms | 3.1% |
| 静态端到端 P95 | 16.874 ms | 16.326 ms | 3.2% |
| 动态端到端中位延迟 | 15.770 ms | 15.667 ms | 0.7% |

优化后静态仍比动态慢约 3.7%。本轮收益来自 host，未确认设备 kernel 提速。
测试使用固定外部 buffer 地址；如果真实 decode 每步换地址，仍需要重绑和更新版本，
不能直接套用上述稳态收益。原位更新输入内容可以复用绑定。
结果在 `logs/qwen3_perf/versioned_launch_ab_20261013/benchmark.json`。

上述原行为对照来自清理前的实验开关；强制重绑开关已删除，历史 JSON 保留。
历史阶段使用了独立版本化入口；当前版本处理已收回内部，public API 只保留 `aclrtLaunchMegaStatic`。
Qwen3 在 build 或成功的外部地址变更后更新 revision；profiling 切换与 refresh
仍可强制重建。版本为零的调用者继续走完整校验。

VEC 链、CUBE→VEC 的原接口/版本化接口均通过 20 次变化输入回归，覆盖 IO 重绑、
强制刷新及跨 stream 重用。Python Session 静态/动态回归通过。8 层真实模型的
3 次 replay 更换输入地址并清零旧缓冲区，CPU 对照全部通过；完整模型精度继续暂放。

另外尝试了按 op 固定 lane 和 task 元数据缓存。同进程分别表现为约 0.7% 回退与
约 0.03% 差异，未确认收益，因此都已撤回。

## AICore 原子通知与依赖轮询

`MK_ATOMIC_ADD_S32` 用 `set_atomic_none/add/s32 → st_atomic → dcci → set_atomic_none`
替换 A5 条件通知的通用 atomicAdd，以及 A5 downstream 通知；AIC/AIV 的 C310
编译检查通过，当前服务器没有 A5 硬件，未测 A5 性能。
A3 downstream 原先已经使用这个标量原子写法，条件通知则使用 COND 寄存器。

A3 额外优化的是 runtime 等待路径：直接用 `ReadGmByPassDCache`（CANN 的 ld_dev）
读取计数器，减少每次轮询的 dcci。当前由静态模式自动启用，动态保留原轮询。计数器、发布顺序和 notify 刷新均保持原设计。
仅非内联算子使用该提示，保留已有内联 kernel 的参数 ABI 和同步实现。

卡 12、完整 48 层、同一进程、每种模式 60 个样本，静态中位延迟从 **16.354 ms**
降到 **16.298 ms**（约 0.34%）；P95 从 16.412 降到 16.365 ms。三个轮次的静态
中位数均略有改善。动态没有确认稳定收益，因此未默认启用。数据在
`logs/qwen3_perf/sync_bypass_ab_20261013/benchmark.json`。

8 层同进程泳道对照中，notify 中位时长为 0.52/0.54 us，累计约 3.034/3.056
core-ms，没有确认 notify 提速。notify 段包含原子发布与 cache 刷新，累计核时间
不能当成整图 wall time。数据及泳道 JSON 在
`logs/qwen3_perf/sync_bypass_trace8_20261013/`，`summary.json` 标明两种模式对应文件。
也测试过先写入多项原子通知再逐项刷新，notify 与端到端都未确认收益，已经撤回。

该轮旧/新轮询对照是历史实验，专用 benchmark 模式已删除。

新轮询通过原/版本化接口的 20 次变化输入、IO 重绑、强制刷新、跨 stream，以及
Python 静态/动态 Session 回归。8 层真实权重换地址且清零旧输入的 3 次 replay 与
CPU 对照全部通过；开启 profiling 后也成功导出泳道数据。

## BS=8 测试

2026-10-13，12/14 卡被 VLLM 占用，改在空闲 A3 逻辑卡 **6** 上测试。真实 BF16、
48 层、TP=1，8 个独立序列各 decode 1 个 token，KV 长度均为 1、position=0，
输入 token ID 为 64–71。同一进程每种模式预热 5 次、3 轮各 20 个有效样本，
关闭 profiling；数据在 `logs/qwen3_perf/bs8_card6_valid_20261013/benchmark.json`。

| 模式 | 中位延迟 | P95 | 合计 token/s（按中位延迟） |
| --- | ---: | ---: | ---: |
| 动态 | 18.164 ms | 18.693 ms | 440.4 |
| 旧静态轮询 | 23.769 ms | 23.913 ms | 336.6 |
| 新静态轮询 | 23.023 ms | 23.554 ms | 347.5 |

新静态比旧静态改善约 3.14%，但仍比动态慢约 26.75%。吞吐按每次 forward 输出
8 个 token 换算，不包括采样、请求处理或长上下文生成；也不能直接与不同卡上的
BS=1 结果作严格对比。

测试脚本现在支持 batch：各序列用独立 KV page，slot=i*128，位置均为 0。
FAI 在设备端按实际 KV 长度重算 block table stride，因此测试按实际长度紧凑排列
表，而非按最大位置长度。单层 BS=8 的 3 次静态 replay 和 8 个样本的独立 CPU
参考全部通过，涵盖 FAI、gate/topk、final norm、logits 及每个样本的 KV cache。
完整 48 层本次仅测性能，未重新验证完整精度。

宿主机复测（先确认卡 6 空闲）：

```bash
BATCH_SIZE=8 BENCH_DEVICE=6 SCHEDULING_MODE=static \
  bash /home/x00464572/test_megakernel.sh qwen-perf
```

## 重启后的直接入口

在服务器宿主机执行，脚本会启动已停止的 xp_mk，并加载容器内开发环境：

```bash
bash /home/x00464572/test_megakernel.sh qwen-perf
bash /home/x00464572/test_megakernel.sh qwen-profile
bash /home/x00464572/test_megakernel.sh qwen-msprof
```

默认卡 12、完整 48 层。可以用 `BENCH_DEVICE=14` 切卡；需要小模型诊断时用
`NUM_LAYERS=8`。完整 BF16 模型约需 60 GB 显存，运行前确认所选卡没有其他任务。
性能参数可通过 `BENCH_WARMUP`、`BENCH_ITERS`、`BENCH_ROUNDS` 和
`SCHEDULING_MODE=dynamic|static` 设置。profiling 入口固定为短采集，避免大量输出。

入口统一使用 `SCHEDULING_MODE`，启动读取一次。静态预热自动校准，复用图缓存；当前 benchmark 每个进程测试一种模式，历史 JSON 保留原标签。

物理机重启后，需要重新检查自定义算子免验签。2026-10-13 已在物理机对 NPU 6、7
执行工程 install.sh，查询两颗 chip 均为 `Custom-op-secverify-enable=True`、
`Custom-op-secverify-mode=0`。后续手动安装卡 12 时，在物理机执行：

```bash
source /home/x00464572/megakernel_dev/env.sh >/dev/null
export DEVICE_ID=12 NPU_ID=6
cd /home/x00464572/megakernel
bash install.sh
```

已经进入容器时：

```bash
cd /home/x00464572/megakernel
BENCH_DEVICE=12 bash examples/models/qwen3-30B/run_qwen3_benchmark.sh bench
BENCH_DEVICE=12 bash examples/models/qwen3-30B/run_qwen3_benchmark.sh static-profile
BENCH_DEVICE=12 bash examples/models/qwen3-30B/run_qwen3_benchmark.sh msprof-static
# 如需动态的 CANN timeline：最后一个参数改成 msprof-dynamic。
```

结果默认写入 `logs/qwen3_perf/<UTC时间>_<PID>/`，末尾会打印 `RESULTS`。
可用 `BENCH_RUN_DIR=/home/x00464572/...` 指定目录，已有 run.log 的目录会被拒绝。
`benchmark.json` 保存配置、全部样本和统计；`run.log` 保存运行日志。

## 两种 profiling 的用途

### CANN msprof：整图 kernel 和 runtime timeline

入口设置内部 tile profiling 为 OFF，调用：

```bash
msprof --output=<结果目录>/msprof --aic-metrics=PipeUtilization \
  --runtime-api=on --aicpu=on --task-time=on \
  --application="python3 -u examples/models/qwen3-30B/test_forward.py"
```

脚本自动导出 `PROF_*/mindstudio_profiler_output/`。看 `task_time_*.csv` 中的
**pk_static_main_0 / MIX_AIC**，以及 `msprof_*.json` 的 timeline。
megakernel 内部 tile 不会以独立 CANN task 出现，`op_summary` 可能没有算子记录。
完整 48 层在卡 12 上已采集成功，5 次 kernel 时间为 16.073、15.836、15.888、
15.910、15.790 ms，中位数 **15.888 ms**。这是 CANN 记录的设备 task 时间，
与包含 host 调用及 stream 等待的端到端基线口径不同。
结果目录：`logs/qwen3_perf/20261012_224841_2524/`，额外的 `kernel_summary.json`
保存 CSV 路径、5 个原始值和模型配置。8 层采集也成功，kernel 时间约 2.96 ms。
脚本额外检查应用是否生成 benchmark.json，因为 msprof 可能在应用失败时仍返回 0。

### 内部静态 trace：每个 core 的 tile 与依赖等待

`static-profile` 设置 `ENABLE_PROFILE=ON`、`ENABLE_PROFILE_AICORE=ON`，
采集 5 次 forward（首次调用、预热、切换、两次有效样本）。结果包括：

* `static/raw_profile_aicore_static_*.data`：A3 sys counter 原始数据。
* `static/static_ops_*.txt`：本次图的 op ID 与 kernel 名称。
* `static/raw_profile_aicore_static_*.json`：Chrome/Perfetto timeline，AIC/AIV 共 72 条 lane。
* `host/mk_host_profile_*.json`：host launch trace。

内部 trace 的事件分为 dispatch、wait、kernel、notify，保留 op ID 和 tile ID。
A3 sys counter 按 50 MHz 转换。用 Perfetto 或 Chrome tracing 打开 JSON。
需要重新转换时：

```bash
python3 tools/profile/static_to_json.py <结果目录>/static
python3 tools/profile/host_to_json.py --data_path <结果目录>/host
```

为了把内联同步算子的等待拆出来，**仅静态 profiling 模式**把依赖等待放到 op Init
之前，随后算子内部 wait 成为空操作；正常运行的同步位置保持原有行为。
trace 适合观察等待与映射情况，其执行重叠可能受插桩影响。
采集还有同步、D2H 和文件写入开销，开启 profiling 后的端到端耗时不能用于性能对比。
不同 core 并行执行，累计 core 时间不能当作整图耗时。

2026-10-13 补齐了卡 12 的完整 48 层拆分 trace，共 5 次 forward，每次 89,162
条事件、72 个 core。最后一次设备 trace 覆盖 16.694 ms，累计 core 时间分别为
dispatch 9.043、wait 1031.025、kernel 116.060、notify 17.043 core-ms；
等待占记录的累计 core 时间约 **87.9%**，等待最多的单核累计等待 15.680 ms。
数据目录为 `logs/qwen3_perf/static_tiles48_card12_separated_20261013/`。
8 层拆分 trace 的等待比例为 83.5%。这些结果提示后续应优先研究
固定 tile 映射的依赖等待和负载分配。早期未拆分版本把 SwiGLU/FAI 的内联等待计入
kernel，不应据此认定这些算子的计算本身最慢。动态和静态 BF16 路径均覆盖 128
个 expert tile，不能把两者差异简单归因于静态执行空 expert。

## 实现与验证

基准复用 test_forward 的模型加载和 forward；新增 benchmark_forward.py 负责预热、
交替测量和 JSON 统计。static_profile.h 导出每次静态 launch 的独立数据，
static_to_json.py 转换事件；不开 profiling 时静态 launch 保持异步。
启用拆分 trace 后，两段依赖算子的静态/动态回归通过，包括 20 次 replay 和重新建图。
Python 编译检查与 shell 语法检查通过。
# Host 编排优化：BS8（2026-10-13）

已整合最新 `2ea0ffee` 图缓存和 HBM 自动校准：无需耗时文件的 `static_auto_notify` 在完整 BS8 同进程对照中为 19.073105 ms，原轮转+notify 为 23.422990 ms，降低 18.57%。校准结果随缓存模型复用，稳态不采样；详见 [static_warmup_cache.md](static_warmup_cache.md)。

后续 notify 合并在同进程 BS8 对照中，将加权方案 19.187130→18.909305 ms，额外降低 1.45%，scalar counter 更新减少 19.44%。方法、四组数据与边界见 [static_notify.md](static_notify.md)。

首次通过手工成本实验验证了可选加权策略（旧 `static_balanced` 模式已移除），使用历史 tile 耗时和最长路径排序，在 host 按预计完成时间分配固定队列。A3 卡 6、真实 BF16、TP1、48 层、BS8，同一进程关闭 profiling，3×20 次：原静态 median 23.183285 ms，新策略 18.977665 ms，下降 18.14%；P95 23.488872→19.089298 ms。三轮均改善，host median 0.171955→0.16655 ms。

本轮动态 median 19.18635 ms，但 host median 2.12765 ms 高于此前，因此不将这次结果解释为静态普遍超越动态。耗时提示与测试均使用 token 64–71，跨输入泛化尚未验证，默认仍用原轮转。两种静态策略复用同一份图缓冲区；图、记分板和 notify 不变。

完整方法、使用命令与验证边界见 [static_cost_scheduling.md](static_cost_scheduling.md)。结果：`logs/qwen3_perf/bs8_cost_schedule_shared_20261013/benchmark.json`。
