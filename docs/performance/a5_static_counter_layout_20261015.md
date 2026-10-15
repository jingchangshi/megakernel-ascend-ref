# A5 静态 counter 隔离实现

2026-10-15。用户要求修改代码后自行验证，本轮没有执行验证程序、设备测试、推理或启动/重启服务。

## 修改

新增 `blade/builder/include/launch_plan/static_counter_layout.h`，在通知合并、等价 counter 合并、重复等待和完成证明精简全部结束后，构造静态私有布局：

- 按原逻辑 ID 顺序，将仍被等待或通知的 counter 紧凑编号，每项独占 64 B。被等待的零值 counter 也有独立槽位。
- 一个逻辑 counter 始终只有一个物理槽位；全部生产者、消费者及 MIX 参与 lane 使用同一地址。保留重复通知的次数和 MIX 的完整贡献数。
- 设备 bank 为 `[64 B counter 槽位][重映射后的通知列表]`，初始化/reset 源单独分配。每次仅 D2D reset counter 前缀，不覆盖通知列表。
- 重写每 tile 的 `myCounter[]`、`depListOffset`、通知列表目标偏移，并将对应私有同步描述接入原 TaskEle；设备 ABI 和字节偏移访问方式不变。
- 上传前核对所有 counter 的初值/reset 副本与完整生产者贡献数、队列成员、依赖范围及 32 位偏移上界。上传后检查 counter bank 首地址 64 B 对齐。

仅 `ENABLE_PLATFORM_A5` 的静态路径使用该布局。动态仍使用原 4 B counter 间隔和 fusion；A3 静态路径、A5 atomicAdd、旁路等待、固定队列及静态关闭 fusion 的行为保持原样。重映射只在 prepare/cache miss 时执行，正常缓存 replay 没有新增图扫描。

此前一份 TARGET 图有 2041 个活跃 counter：仅这些槽位约需 130624 B，而原 27403 个逻辑节点的 4 B counter 数组为 109612 B。这是历史图的估算，不是新版本实测；实际用量由当前队列和精简结果决定。此修改隔离不同 counter 的潜在伪共享，不能消除同一 counter 多生产者导致的真实共享，也没有声称已经改善性能。

## Profiling

新 capture metadata 增加：

```json
{
  "static_counter_layout": "compact_cacheline",
  "static_counter_interval_bytes": 64,
  "static_counter_count": 2041,
  "static_counter_reset_bytes": 130624
}
```

上例数量仅用于说明格式。`files.sync_graph` 指向的同步图保留原有逻辑 ID 字段，另加 `physical_counter_layout`，含 `logical_to_physical_slot`、物理间隔、reset 长度、通知列表起点和 bank 大小。槽位 `-1` 表示未分配，否则实际 counter 偏移为 `slot * 64`。可继续用旧脚本核对逻辑同步，并利用新映射核对物理 cache line。

设备执行尚待用户验证。重启 SGLang 后先确认 metadata 标记，再检查正确性、profiling OFF 的端到端性能，以及剔除首个通信偏斜后的图窗口和生产者到消费者交接间隔；不能单凭 dispatch 或 wait 累计判断收益。

## 编译和安装

A5 host runtime 编译、链接通过；A3 host runtime、A5 `ENABLE_PRE_DISPATCH=OFF` host runtime 编译通过。新增 `tests/unit/test_static_counter_layout.cpp` 的 A5/A3 版本编译通过，包含多条独立 counter、MIX、多重通知、共享源通知列表、零值读者、两次 reset 和所有合法小图队列交错的对照逻辑，以及非法元数据拒绝检查；验证程序均未执行。`git diff --check` 通过。

仅更新 `build/blade/runtime/libmega_cpu.o` 及 build/output 两处 `libmega.so`，两个库 SHA256 均为 `ecc1cb117d9e1764ffd4c16b4acb1deaee0e2064358a66e39b4516bb55fb6b7f`。动态 `kernel_host.o` 与静态 `static_kernel_host.o` 哈希未变，builder Python 模块、AICPU manager 和独立算子未更新。

安装采用文件原子替换，已有服务继续持有旧库，用户重启后加载新版本。备份 `/tmp/a5-perf/static-counter-layout-sdk/backup_20261015_235823/manifest.json`，安装清单 `/tmp/a5-perf/static-counter-layout-install.json`，构建日志 `/tmp/a5-perf/static-counter-layout-build.log`。代码未提交、未推送。
