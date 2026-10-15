# 第三轮 static BS1：队列收益趋平，精简重复依赖等待

## 本次已有数据

- 服务日志：`/mnt/share/x00464572/sglang_npu/log.10.15.6`。
- 采集：`/mnt/share/x00464572/sglang_npu/mega_profile/profile_20261015_191029_006171930/`，worker PID 3324312–3324319。
- 8 卡各 14 次图：DRAFT graph 1 两次、TARGET graph 2 六次、DRAFT graph 3 六次，合计 112 个设备图采集。
- 自动时间戳目录及停采集后的转换已实际运行：8 卡 trace 已在 `mk/trace/*.trace.json.gz`，host 原始事件也已落在 worker 的 `raw/host/capture_*/`。无需再手动转换。
- 本文继续排除首个 AllReduce 的快慢卡到达差，不把 profiling 引入的 TP 等待认作静态调度瓶颈。设备内时间差无需跨卡绝对时钟对齐。

## 队列优化的实测选择

本次 TARGET tune 的 8 卡选用同一策略和计时结果：

|队列|主机同步时间中位数 ms|
|---|---:|
|轮转 baseline|22.769970|
|critical_path|21.935040|
|earliest_ready|21.584060|
|gap_fill|21.905810|
|earliest_ready_gap_fill|21.622385|

TARGET 仍选 earliest_ready，比 baseline 快约 5.2%。组合候选比它慢约 0.038 ms（0.18%），差异很小，不证明组合策略普遍更差，但没有额外收益证据。graph 1 也选 earliest_ready；graph 3 选组合候选，2.755395 ms，与 gap_fill 的 2.756395 ms 基本持平。

device 0 每次图首通信结束后至图结束的诊断窗口中位数：

|图|上轮 ms|本轮 ms|
|---|---:|---:|
|DRAFT graph 1|2.1005|2.0939|
|TARGET graph 2|20.8858|20.9530|
|DRAFT graph 3|2.5435|2.5440|

这不是完整图 benchmark，也不是严格同场对照。TARGET 相差约 0.067 ms，整体近乎持平，不能继续宣称组合回填带来明显加速。

按每个 op 所有 kernel tile 的开始/结束范围求窗口、按算子族求和，再对六次 TARGET 取中位数：FP8 transB matmul 2.4246 ms（上轮 2.4256），matmul_mxfp8 2.4260 ms（上轮 2.4226），量化 1.1092 ms（上轮 1.1506），MoE swiglu 3.3780 ms（上轮 3.3057），MoE finalize 2.2818 ms（上轮 2.2811）。这些窗口有并行重叠，不能相加解释墙钟差值。

在一份较快 TARGET 中有 39083 个 wait 事件，中位时长约 23.35 us；其中 2947 个小于 1 us。这些事件包含必要的依赖等待，不能整体删除。现有事件没有 counter offset，不能直接量化有多少次是在重复检查同一个已归零的依赖。

## 本轮改变方向：固定队列重复等待精简

新增 `blade/builder/include/launch_plan/static_wait.h`，在运行时准备静态队列的私有上传副本时执行：

1. 对每条物理 lane 按实际队列顺序扫描，记录此前已经等待过的 counter offset。
2. 同一 lane 后续再次等待同一 counter 时，将对应等待项标为可省略。每次图只在开始时重置计数器，图内通知只递减，首次观察为零后不会重新变成正数。
3. MIX 共享一份任务 metadata：只有其全部三个参与 lane 都在此前已满足同一等待，才删除共享项。仅 AIC 早先满足、AIV 未满足时必须保留。
4. 首次等待始终保留，且不推断同一物理组的其他 lane 已完成。每个 launch 重置 counter 后仍会执行这些首次等待。
5. 检查完整等待元数据、counter 范围、tile 覆盖和重复队列项；全部验证完成后才压缩 `myCounter/myCount`。

该处理接在已有通知合并之后、打包静态 TaskEle 之前，只影响私有上传镜像；原始图、通知计数、队列顺序、MIX 配对、设备循环及 counter reset 流程不变。既有 revision 缓存命中时不执行这段 host 扫描，正常 forward 不增加新的 host 分析或 TP 通信。dynamic 不使用此路径，仍开 fusion；static 仍关 fusion，候选数量和一次性 tune 回放数不变（76 次）。

这是基于固定队列和单次图 counter 生命周期的优化；当前 trace 尚不能给出其覆盖率和收益，需新数据验证。

## 新增可观测信息

新 SDK 的每次静态采集 metadata 会包含：

```json
"static_sync": {
  "wait_checks_before": 0,
  "wait_checks_removed": 0,
  "notification_updates_before": 0,
  "notification_updates_removed": 0
}
```

以上 0 是字段示意，不是本次测量结果。前两个值按参与 lane 计算原始等待项数及精简数，**不是 while 自旋的 GM 读取指令总数**。后两个值记录已有通知合并的原始/删除 atomic 更新数。下一轮分析先核对 `wait_checks_removed / wait_checks_before`，再结合 profiling OFF 的完整图/TPOT 判断收益；不只看 wait 事件数量。

## 验证与产物

本轮未启动服务、推理或 CPU/NPU 测试，未停止用户进程。已编译新增 `test_static_wait.cpp`（重复等待、不同 lane 的首次等待、MIX 全/部分覆盖、多输入压缩、非法 metadata/offset/重复队列项）及既有 `test_static_notify.cpp`；程序未执行。SDK 三库编译/链接和差异检查通过。没有改 SGLang 源码、没有重编设备入口或独立算子。

`build` 与 `output/lib` 已原子更新匹配库。libmega SHA256：`30e4d5c2ef57bab78ce8562b7e67b5cb72c259a6b5559be74caea60bd3f7b087`；buildGraph 与 ascendmk_rt 哈希不变。备份和清单：`/tmp/a5-perf/static-queue-opt-sdk/backup_wait_20261015_191908/manifest.json`。最终 runtime 编译日志 `/tmp/a5-perf/static-wait-opt-final-build.log`。

本轮新增的等待精简尚未实机验证，用户提供的 19:10 采集使用的是上一版本；需重启服务才能使用新库。未提交、未推送。
