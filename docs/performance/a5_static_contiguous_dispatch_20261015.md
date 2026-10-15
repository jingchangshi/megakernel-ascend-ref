# 静态 dispatch：按 lane 连续存放任务描述

这是用户要求开始优化 dispatch 后的第一项实现。性能尚未实测；没有启动 CPU/NPU 测试、推理或服务。

## 修改和不变量

原来的设备取任务路径是 `tasks[tiles[position++]]`：先从 GM 读全局 tile ID，再按 ID 访问另一张任务表。新路径为 `tasks[position++]`，直接读取当前 lane 的连续描述。

host prepare 仍按全局 tile ID 构造并验证 TaskEle，随后按 `schedule.tiles` 物化连续描述并上传。CSR offsets 的数值及含义不变，仍指定每个 lane 的队列区间。仅私有 `StaticAicCtx` 去掉不再需要的 tiles 指针；host runtime 与静态设备入口已一起重新编译。

- 固定队列中的 tile 顺序、opId/tileId/tileCnt、函数地址、参数偏移完全沿用原描述。
- MIX 在各参与 lane 上各存一份相同描述，保留原物理 group/队列归属；dependInfo 仍指向同一 tile 的同步信息，counter 和通知列表没有复制成不同逻辑状态。
- prepare 完成后，稳态 replay 直接复用上传后的连续描述，不增加每次 launch 的 host 扫描、复制或上传。
- host `schedule.tiles` 仍保留全局 ID，用于调度校验、sync_graph 和 cost sample 回填。设备采样仍写 `position-1`，与原来的全局队列位置对应，MIX cost 仍取各参与 lane 的最大值。
- `ExecuteTile` 的解码、dcci、预取、wait、kernel 和 notify 路径未变；profiling 开始/结束位置及记录方式未变。本次只隔离任务布局，不同时改变缓存一致性策略或预取时机。
- dynamic ring/入口对象、算子二进制、fusion 配置、atomicAdd、A5 C310 空 MkSyncCtx 正确性修复均保持原实现。

## 内存代价

以下按用户最新 `profile_20261015_224211_042109060` 的 device 0 实际图估算任务描述与 queue ID 数组之和，不包括两边相同的 offsets、同步上下文等。

|图|原设备字节数|新设备字节数|增加|
|---|---:|---:|---:|
|DRAFT 1|127552|142336|14784 B|
|TARGET|1910124|2501312|591188 B，约 0.564 MiB|
|DRAFT 3|165000|186496|21496 B|

原任务表包含所有全局节点，包括不执行的虚拟节点；新表按实际队列出现次数存储，省掉虚拟节点并为 MIX 增加描述副本。因此开销取决于图结构，不能给所有 BS 使用同一个增量。额外 host 队列物化只发生在 prepare，属于一次性开销。

## 如何确认本版生效

下次静态 capture metadata 会出现：

```json
"static_task_layout": "lane_contiguous"
```

该字段表示新版 host 配合其嵌入的连续布局静态入口。sync_graph 的 `queue_tiles` 仍是原全局 ID，仅用于解释队列，不代表设备仍在额外读取它。

先比较同一口径的 dispatch 均值/分位数、完整 TARGET/DRAFT 和 profiling OFF 的端到端结果。dispatch 本身含 profiling barrier 与部分记账，不能把去掉一次 GM 间接读取等价为已兑现的固定微秒收益。当前不承诺加速。

## 编译和本地部署

按当前 CMake 配置的 C310 参数分别编译静态 AIC/AIV，并重新链接静态 device entry 与 host libmega。编译/链接、二进制嵌入符号和 `git diff --check` 通过。未执行运行测试，不能声称设备正确性或性能已验证。

本地 `build/blade/runtime/` 的静态对象和 libmega，以及 `output/lib/libmega.so` 已原子更新。两处 libmega SHA256 均为：

`f798a4e44bd21e772e2812825ade82c591936bed866210a0ddbae4c6cb6f864b`

动态入口 `kernel_host.o` 的 SHA256 保持 `0657c9ee74744c9a9b33d4e02a8c678034b10b234211f00c889c4e66838247e6`。buildGraph、ascendmk_rt、AICPU manager 与独立算子未更新。

构建目录 `/tmp/a5-perf/static-contiguous-sdk/`，日志 `/tmp/a5-perf/static-contiguous-build.log`，安装清单 `/tmp/a5-perf/static-contiguous-install.json`。备份 `/tmp/a5-perf/static-contiguous-sdk/backup_20261015_230203/manifest.json`。

运行中服务保持旧库映射；重启后才能加载本版。未提交、未推送。
