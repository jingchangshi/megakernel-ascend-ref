# 最新 static BS1 采集与第二轮优化

## 本次数据与可视化

原服务目录 `/mnt/share/x00464572/sglang_npu`，日志 `log.10.15.5`，MK 采集开始于 2026-10-15 18:35:37，停止于 18:36:24（日志时区 Asia/Shanghai）。本次运行的是第一轮队列优化 SDK，不包含本文最后新增的组合候选。

已将这组 PID 3311269–3311276 的已完成采集整理到：

```text
/mnt/share/x00464572/sglang_npu/mega_profile/
  profile_20261015_183537_static_bs1/
    README.md
    manifest.json
    mk/
      device_<id>/worker_<pid>/
        metadata/       # 捕获描述、算子表、时钟
        raw/aicore/     # 原始设备事件
        raw/host/recovered/  # 这次原服务没有 flush host，目录为空
      trace/
        TP-0-target-sample.trace.json     # 单次 TARGET，便于直接打开
        TP-0-target-sample.trace.json.gz  # 同一份采集的压缩版本
        TP-0-static-bs1.trace.json.gz     # rank 0 的全部 14 次图
        TP-1-static-bs1.trace.json.gz
        ...
        TP-7-static-bs1.trace.json.gz
```

每卡 14 次图：graph 1 两次，graph 2 六次，graph 3 六次。各完整 trace 约 102.5 万条事件，8 卡全部转换成功，gzip 完整性读取通过。代表性普通 JSON 含 156322 条设备事件，已解析核对事件数量；它选取 rank 0 中首次通信后窗口最接近中位数的一次 TARGET，原 metadata 为 `profile_static_3311269_0_2_243207019904550.json`。

将普通 `.trace.json` 导入 MindStudio 或 Chrome/Perfetto trace viewer；支持 gzip 的 viewer 可直接打开完整 `.trace.json.gz`。通过 graph_id 区分 TARGET（2）和 DRAFT（1、3），cat 区分 static.dispatch/wait/kernel/notify。首次 AllReduce 的快慢卡等待仍不作为调度退化证据。不要把 `metadata/profile_*.json` 当成泳道 trace。

## 为什么之前没有 trace JSON

实际运行的 SGLang 工作目录只有原版 profiling manager，未包含独立分支上已提交的时间戳会话目录和自动转换逻辑。SDK 分类导出的是 raw 和 metadata，原版 `/stop_profile` 仅关开关，因此没有产生可视化 trace；日志的 `/tmp` 也只是原 SGLang profiler 的输出配置。

本轮已将独立分支的 profiler manager、profile exporter、tokenizer profile ID、HTTP stop 响应、profile merger 和 benchmark CLI 同步到实际工作目录，并保留该目录原有非 profiling 修改。默认 profile ID 为可读时间戳，输出 `mega_profile/profile_<timestamp>/mk/trace/*.trace.json.gz`；原生 profiler 输出放 `sglang/`。`/stop_profile` 回复 trace 位置，失败明确报错。转换使用 gzip level 3，降低停采集后的压缩开销。

代码更新需要服务重启后加载。本轮未重启服务、未发起新采集或推理测试。原始 flat 历史数据保留。为仍在运行的旧 worker 保留其 host 落盘目录，避免后续 flush 因目录迁移失败；没有伪造当前尚未导出的 host 事件。

## 最新采集反映的变化

继续沿用上一份报告的诊断口径：device 0 每次图首个 AllReduce 结束后至图结束的窗口中位数。它排除了首个通信及之前工作，不是完整图 benchmark；三组数据不是严格同场对照。

|图|旧 static ms|本次 static ms|旧 dynamic ms|
|---|---:|---:|---:|
|graph 1 DRAFT|2.1244|2.1005|2.0678|
|graph 2 TARGET|21.6289|20.8858|19.8715|
|graph 3 DRAFT|2.5291|2.5435|2.4773|

TARGET 诊断窗口比旧 static 少约 0.743 ms（3.4%），DRAFT graph 3 没有改善。不能据跨采集窗口变化直接承诺端到端收益。

本次 tune 的 TARGET：8 rank 统一采用 earliest_ready；baseline 22.67793 ms，critical_path 21.79306 ms，earliest_ready 21.64278 ms，gap_fill 21.819825 ms。earliest_ready 比本轮 critical_path 快约 0.150 ms（0.69%），比 baseline 快 4.6%。相比上次 baseline 21.62 ms，本轮基准更慢，说明环境/输入等条件并非完全相同；不能把跨轮 candidate 时间直接相减判断修改回退。

将 TARGET 中每个 op 所有 kernel tile 的 `[min(start), max(end)]` 求窗口，再按算子族累计、对六次采集取中位数：

|算子族窗口累计|旧 static ms|本次 static ms|旧 dynamic ms|
|---|---:|---:|---:|
|FP8 transB matmul|3.7509|2.4256|2.5161|
|matmul_mxfp8|2.9100|2.4226|2.3558|
|MoE swiglu grouped matmul|3.2393|3.3057|3.3341|
|MoE finalize grouped matmul|2.2741|2.2811|2.3235|
|dynamic mx quant|1.3133|1.1506|0.3237|

矩阵乘窗口已接近动态，MoE 没有出现值得据此大改算子的计算退化。量化仍有 237 个节点，而动态 fusion 后只剩 82 个独立量化节点；不能直接用该行差值衡量量化实现吞吐。

在本次一份较快的 TARGET 中，237 个量化 op 的 tile 启动跨度累计约 536.5 us，255 个 FP8 transB matmul op 的启动跨度累计约 563.4 us，说明消费者发布/队列启动仍有优化空间。这些跨度相互重叠、可能属于正常依赖，**不是已证明的可回收墙钟收益**。全核 wait 仍包含固定队列空闲，不能与动态 wait 裸比。

## 本轮实现

在原 critical_path、earliest_ready、gap_fill 之外，增加内部 `earliest_ready_gap_fill` 候选：用本次胜出的较早依赖就绪顺序和生产者物理组亲和，再允许独立 CUBE/VEC 回填预测空档。仍不跨已建立的 MIX 边界，full-width MIX 的物理组不变；不改变设备任务循环，不开启静态 fusion。

保留全部旧候选，TP 按固定顺序校准，用最慢卡计时一致选择；只有比轮转 baseline 快超过 1% 才采用。正常 replay 不增加任何 Store 同步或调度动作。默认一次校准由 62 次增加到 76 次回放。

已编译 C++ 测试程序（覆盖组合候选选择及 MIX 组归属），并完成 SDK 三库编译/链接及原子更新。没有执行 CPU/NPU 测试，没有启动服务。组合候选的正确性和实际收益仍需后续环境验证，本次用户提供的数据不能作为这个新候选的结果。

产物：`/tmp/a5-perf/static-queue-opt-sdk/`；build 日志 `/tmp/a5-perf/static-queue-opt-v2-build.log`；替换前备份及清单 `/tmp/a5-perf/static-queue-opt-sdk/backup_v2_20261015_185601/manifest.json`。

新 libmega SHA256：`8d6e02135cc0ee2024968a5ccb8e3864e1f5af51f74979eacb9c253a2fcecd7f`；buildGraph：`62ad297bb1734b9ab315abcf8585890902186ad6857d7e6ce6acd49470742ae9`；ascendmk_rt：`5b0f0d505364e90dbaacd5ff6e063b0c3f5025dbf17571ea8bf616c7d13dd0b2`。更新了 build 与 output/lib 匹配版本，运行中的旧服务继续使用旧库映射，需重启生效。
