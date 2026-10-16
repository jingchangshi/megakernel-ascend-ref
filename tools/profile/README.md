# megakernel profiling工具

## Host 导出（动态和静态）

SGLang 采集默认统一放在服务工作目录的 `mega_profile/profile_<id>/`。
`output_dir`、`--profile-output-dir` 或 `SGLANG_TORCH_PROFILER_DIR` 指定根目录。

```text
profile_<id>/
├── mk/
│   ├── device_0/worker_<pid>/
│   │   ├── raw/aicore/       # AICore 原始事件
│   │   ├── raw/aicpu/        # 动态调度的 AICPU 原始事件
│   │   ├── raw/host/         # runtime host 原始事件
│   │   └── metadata/         # 捕获描述、算子表、计数器频率
│   ├── device_1/...
│   └── trace/               # 每 worker 自动转换的 trace.json.gz
├── sglang/                  # Torch/NPU profiler 原生输出
└── merged/                  # 可选的合并 trace
```

自动生成的 profile ID 为 `YYYYmmdd_HHMMSS_<纳秒>`。可视化文件是 `mk/trace/*.trace.json.gz`，不是 `metadata/profile_*.json`；后者仅记录采集描述。将 trace 导入 Chrome/Perfetto viewer；若工具只接受普通 JSON，可执行 `gzip -dk <file>.trace.json.gz` 后打开 `.trace.json`。这些自动功能需 SGLang 的 profiling manager 与 SDK 一同更新，并重启服务加载。

`/stop_profile` 自动转换并返回路径，不需要手动转换。新版 runtime 直接分类写入；
旧版 host 导出库在停止时仅整理本次新数据，不移动已有历史采集。
原始文件、元数据和可视化文件始终分开存放。

可视化中的 `7777/8888/9999` 标记分别显示为 `dispatch/wait/notify`（任务解析、依赖等待、通知下游），原始标记保留在事件参数 `raw_marker_id`。事件名称为 `<阶段> | <算子名>_<opId>`，kernel 阶段同时显示 `tile=<编号>`；阶段和 tile 也保留在 `args.phase`、`args.tile_id`，原名称保留在 `args.event_name`。同一个 op 的各阶段使用相同 `cname`，支持该字段的查看器按同色显示；Perfetto 默认 JSON 视图可能忽略 `cname` 并按完整名称取色，因此不保证各阶段同色。颜色有限，不保证不同 op 颜色都不重复。轨道通过 `thread_sort_index` 按 lane 数字排序，静态独立转换器还将名称补零为 `lane 00、01、02…`。

自动 trace 使用 gzip level 3 无损压缩；最新一轮 TP0 原始 JSON 约 287 MiB，压缩后约 22 MiB（统一配色前），用于减少磁盘容量与导出写入量。压缩发生在 host 转换阶段，不能据此推断设备 kernel 变快；host 转换仍有 CPU 成本。需要普通 JSON 时可以 `gzip -dk`，压缩与否不改变事件时长。

独立 SDK workload 在每次 profiling launch 完成后，通过同一个 host 导出器读取 HBM 并写入 `mega_profile/device_<id>/worker_<pid>/` 的分类目录；`MEGA_PROFILE_OUTPUT_DIR` 可指定 SDK 根目录。动态模式的 AICPU 只回传事件，不再执行设备文件 IO；静态模式没有 AICPU 调度事件。profiling 关闭时保留异步执行。

静态 metadata 的可选 `static_sync` 字段记录 `wait_checks_before`、`wait_checks_removed`（按参与 lane 计算的依赖等待项数）及 `notification_updates_before`、`notification_updates_removed`（通知合并前/删除的 atomic 次数）。等待项数不等于自旋循环实际 GM 读取次数；旧采集没有这些字段。

静态等价 counter 合并会额外记录 `counter_groups_before/after`、`notification_updates_removed_by_alias`、`wait_checks_removed_by_alias/queue`。各 capture 的 `files.sync_graph` 指向同目录的 `static_sync_<pid>_<device>_<graph>_<policy>.json`，每图每策略只导出一次，包含实际优化前后同步、队列和初始计数，供离线核对。仅 profiling 开启时保留/写出，不包含张量内容。数值覆盖率不等于性能收益。

静态生产者完成证明精简新增 `wait_checks_removed_by_completion`（单独由本次完成证明删除的等待项，按 lane 加权）、`notification_updates_removed_without_readers`（等待精简后没有任何读者的 atomic 更新数）和 `counter_groups_without_readers`（相应有贡献者的 counter 组数）。原有 `wait_checks_removed`、`notification_updates_removed` 包含这些新阶段的删除量；`counter_groups_after` 仍表示等价 counter 合并阶段的结果，不是全部精简完成后的最终组数。下一次采集以实际队列的这些统计为准，不将上轮图的离线预估当作新运行结果。

新版静态 metadata 的 `static_task_layout=lane_contiguous` 表示任务按 lane 连续存放；A5 的 `static_task_cache=entry_flush_prefetch` 表示每次入口刷新一次数据缓存、循环内不再逐 task dcci，并预取下一描述。入口刷新在首个 dispatch 事件之前，因此 dispatch 区间下降不等于完整图等量加速，应同时检查完整图与 profiling OFF 的端到端结果。A3 仍为 `per_task_flush`。

A5 静态 counter 隔离版带 `static_counter_layout=compact_cacheline`、`static_counter_interval_bytes=64`、`static_counter_count` 和 `static_counter_reset_bytes`。先完成同步精简，再将仍被引用的 counter 紧凑编号，每项独占一条 64 B cache line；被等待的零值 counter 也保留。动态 counter 的 `COUNTER_INTERVAL` 仍为 4 B，A3 路径不变。同一 counter 的多个生产者仍共享同一槽位，因此此修改只隔离不同 counter，不能消除真实共享。

当前 A5 动态 metadata 带 `dynamic_input_handoff=caller_event`，表示 caller 流先记录输入就绪事件，私有 AICore 流等待该事件后才启动 MK，原有完成通知保留，避免先占核等待 AICPU 时阻塞其上游原生生产者。动态保留原有算子内等待及 fusion。此前候选版本的 `dynamic_wait_mode=gm_empty_context` 已撤回；这些标记用于确认版本，不能据此认定卡死或精度已验证。

同步图原有 `counter_interval`、`counters_before/after`、`wait_before/after`、`notify_before/after` 仍描述逻辑图，兼容旧分析脚本。新增 `physical_counter_layout` 描述实际设备布局：`logical_to_physical_slot[id]` 为槽位，`-1` 表示未分配；实际 counter 字节偏移为 `slot * interval_bytes`。`reset_bytes` 是每次 D2D reset 的连续前缀长度，通知列表从 `dep_list_offset_bytes` 开始，位于 reset 范围之外，reset 源单独分配。`counter_count=0` 时仍保留一条零值 cache line，保证分配和 reset 长度非零。

每次 launch 使用独立文件，名称包含调度模式、进程、设备、graph ID 和时间戳。配套的 `profile_<mode>_*.json`、`<mode>_ops_*.txt` 保存计数器频率与该图实际 opId 顺序，转换时自动读取，避免多图或 fusion 后名称错配。A3 使用 50 MHz，A5 使用 1000 MHz。

SGLang 的 `/start_profile`、`/stop_profile` 接口和 `prof_req.py` 请求方式不变。独立 SDK workload 或需要重新分析时，可以手动转换：

```bash
bash tools/profile/mega_profile.sh \
  --platform A5 \
  --dump-dir /path/to/server/working-directory/mega_profile \
  --run-id host_profile_001
```

新 host 数据不需要 `msnpureport`。下文的 `--devices` 采集方式继续支持旧版设备侧 dump。部署时必须同步 host runtime 与 `libaicpu_manager.so`，并重启服务；两者版本不匹配时，AICPU 事件数量校验会报错。

## 相关文件
- include/aicpu_prof.h：提供打点功能，包括INIT_PROFILE/PROFILE_BEGIN/PROFILE_END/PROFILE_DUMP等宏定义，生成原始打点数据。
- tools/profile/to_json.py：将host侧的原始打点转换为json文件，文件符合[Trace Event Format协议](https://docs.google.com/document/d/1CvAClvFfyA5R-PhYUmn5OOQtYMH4h6I0nSsKchNAySU/edit?pli=1&tab=t.0#heading=h.yr4qxyxotyw)，可以通过mindstudio查看泳道图。
- mega_profile.sh：按 run/device 隔离采集 device 原始数据，并调用 to_json.py 生成 JSON；已有 run 永不覆盖


## 原理介绍
打点流程如下图所示：
- profiling 打点始终编入产物；运行 workload 时通过 `ENABLE_PROFILE=ON` 开启，
  通过 `ENABLE_PROFILE_AICORE=ON` 开启 AICore 数据，并可用 `PROFILE_FILTER_LEVEL=0..5` 控制层级。

| `PROFILE_FILTER_LEVEL` | AICPU 内容 |
| --- | --- |
| 0 | 不记录 AICPU 事件；AICore 仍由 `ENABLE_PROFILE_AICORE` 独立控制 |
| 1 | 按旧版格式，每轮 forward 记录 `prepare`、`firstCB`、`work`、`quitLoop` |
| 2 | 增加 checkComplete、doLaunch、ready queue、callback 等调度事件 |
| 3 | 增加 dispatched-task handling 事件 |
| 4–5 | 保留给后续更细粒度的 AICPU 事件 |

旧版设备侧导出中，同一进程的多轮 forward 写入同一组文件；当前 host 导出为每轮生成独立文件，AICPU 事件计数也每轮重置。
- 修改需要打点测试的代码，
    - 引用头文件aicpu_prof.h
    - 调用宏 INIT_PROFILE，使用 AICPU 数量以及由 host 下发的运行时开关和过滤层级进行初始化
    - 在需要打点分析的代码段开头调用宏PROFILE_BEGIN(XXX)，其中XXX为用户对程序段定义的名字
    - 在需要打点分析的代码段结尾调用宏PROFILE_END(XXX, curTid)，其中XXX与PROFILE_BEGIN中的名字对应，curTid代表当前aicpu的编号
    - 在程序结束时，调用PROFILE_DUMP(curTid)，curTid代表当前aicpu的编号。这个宏定义将当前aicpu收集的数据打印到 device 侧 `/var/log/npu/slog/debug/raw_profile_{curTid}.data`
- 执行完上述代码修改后，编译运行测试代码。执行成功后执行脚本mega_profile.sh生成json文件，通过mindstudio可以查看泳道图。mega_profile.sh的工作流程如下：
    - 从 device 侧拷贝原始数据 `/var/log/npu/slog/debug/raw_profile_*.data` 到 host 侧目录 `tools/profile/data`
    - 调用to_json.py脚本，将原始数据中的每一行解析成一个json对象，最终所有json对象写入json文件mk_profile_{timestamp}.json
    - 将mk_profile_{timestamp}.json导入MindStudio即可查看打点数据的泳道图

![打点流程图](image.png)

## 使用方法

脚本可以直接并发调用 `msnpureport` 抓取多个 device，也可以解析已有 dump。每个 device 使用独立工作目录，避免工具的固定文件名互相覆盖：

```text
tools/profile/data/<run-id>/
├── manifest.json
├── capture/device0/              # msnpureport 完整原始输出
├── capture/device1/
├── raw/device0/
├── raw/device1/
├── trace/mk_profile_device0_<timestamp>.json
├── trace/mk_profile_device1_<timestamp>.json
└── reports/
```

任务完成后直接抓取、转换并生成合并 trace：

```bash
bash tools/profile/mega_profile.sh \
  --platform A5 \
  --devices 0,1,2,3,4,5,6,7 \
  --run-id tp8_decode_001 \
  --op-log /path/to/ophandle.log
```

默认执行 `msnpureport report --docker -d DEVICE`。非容器环境可加 `--no-docker`；工具不在 `PATH` 时使用 `--msnpureport /full/path/msnpureport` 或设置 `MSNPUREPORT`。

已有 dump 的离线模式：

```bash
bash tools/profile/mega_profile.sh \
  --platform A5 --dump-dir /path/to/msnpureport_dump \
  --run-id imported_001 --op-log /path/to/ophandle.log
```

也可以重复传入 `--device` 或 `--dump-dir`，也可用 `--op-names matmul,topk,norm` 指定算子名。算子信息可以省略，此时保留数字 op ID。省略 `--run-id` 时自动使用 UTC 时间和进程号；已有 run 不会被覆盖。

脚本会自动生成 `reports/combined.json`。如需重新解析整个 run：

```bash
RUN_DIR=tools/profile/data/tp8_decode_001
AICPU_DIR="$RUN_DIR/raw" AICORE_DIR="$RUN_DIR/raw" \
TRACE_DIR="$RUN_DIR/trace" MAP_DIR="$RUN_DIR/raw" \
bash tests/performance/run_profile_parse.sh \
  --chrome="$RUN_DIR/reports/combined.json"
```

解析器会递归读取所有 device 数据；合并 trace 中每个 device 使用独立 PID 泳道并显示 device 标签。
![matmul泳道图](matmul_profile.png)
