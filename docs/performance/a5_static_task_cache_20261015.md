# A5 静态 task 缓存与下一任务预取

用户要求修改后自行测试。本轮已实现并更新本地 SDK，没有启动 CPU/NPU 运行测试、推理或服务，实际正确性和性能尚待用户测试。

## 修改

原来静态和动态共用 ExecuteTile，每次读取 TaskEle 前均执行单 cacheline 的 dcci。静态 task 在一次 launch 内只读，而且已按 lane 连续存放；继续逐 task 刷新既增加访问开销，也会使提前预取失效。

本版仅为 A5 static 启用以下路径：

1. `pk_static_main` 入口在读取 profileFlags、固定队列指针等之前，执行一次 `dcci(ctx, ENTIRE_DATA_CACHE, CACHELINE_OUT)`。每个参与 lane 每次 launch 都执行，用于覆盖图切换、释放后地址复用以及逻辑 lane 到物理核映射变化时的旧缓存。
2. ExecuteTile 增加编译期参数 `IMMUTABLE_TASK`，默认 false。A5 static 传 true，省掉循环内的单 TaskEle dcci；动态调用保持默认 false，继续刷新在线更新的 ring slot。A3 static 也保持原单 task 刷新。
3. 当前 task 取出后、进入它的 ExecuteTile 前，若队列未到末尾，对本 lane 的下一条 64 B TaskEle 发出 dc_preload。预取与当前 tile 的 wait/kernel 重叠，且不跨队尾、不缓存指向下一任务的本地 MkSyncCtx。

不改变任务顺序、MIX 归属、同步信息/共享 counter、原子通知、ReadGmByPassDCache 轮询、counter reset、算子调用 ABI、当前依赖信息预取或 fusion 配置。本轮不做 counter padding 或额外同步描述副本，避免同时修改多个方向。

## Profiling 与结果解释

新 metadata 同时包含：

```json
"static_task_layout": "lane_contiguous",
"static_task_cache": "entry_flush_prefetch"
```

A3 对应 `static_task_cache=per_task_flush`。metadata 用于确认版本，不表示已经证明缓存命中率或收益。

每 tile 的 profiling 起止位置和 barrier/记录函数未改；下一任务预取成本计入当前 dispatch。但新增的整缓存入口刷新在第一个 dispatch 事件之前，因此部分图窗口与 dispatch 均值不会完整包含该成本。必须同时看完整图/launch 和 profiling OFF 的端到端结果，不能只靠更小的 dispatch 区间宣称成功。

按上轮 TARGET 的队列大小约 3.9 万项，本版把 task 刷新从每项一次改成每个参与 lane 每 launch 一次整缓存操作。两种操作成本并不相同，不能将调用次数比例换算成加速比例；整缓存刷新也可能影响后续其它元数据的热缓存状态。

## 编译与部署

按当前 CMake C310 配置重新编译静态 AIC/AIV，链接嵌入的静态入口和 host runtime，通过编译/链接、嵌入符号及 `git diff --check`。没有执行验证程序或设备测试，不能声称实机正确性已通过。

build 的静态对象和 libmega、output/lib/libmega.so 已原子更新，两处 libmega SHA256：

`75ba539a02aa83dca6c42eff67c609d19d64d6d160c700e1960174b6a8095b05`

动态入口 `kernel_host.o` 仍为 `0657c9ee74744c9a9b33d4e02a8c678034b10b234211f00c889c4e66838247e6`，未重编或替换。buildGraph、ascendmk_rt、AICPU manager 和独立算子未更新。

构建目录 `/tmp/a5-perf/static-task-cache-sdk/`，日志 `/tmp/a5-perf/static-task-cache-build.log`，安装清单 `/tmp/a5-perf/static-task-cache-install.json`。备份 `/tmp/a5-perf/static-task-cache-sdk/backup_20261015_231902/manifest.json`。

运行中的用户服务未干预，重启加载新库后再测试。未提交、未推送。
