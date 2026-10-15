# A5 调度与 profiling 改动审查

范围为 f4203fca 之后积累的调度、SGLang 接入、profiling、回归辅助与相关文档。本轮没有启动服务、执行推理或运行 CPU/NPU 测试程序；仅检查源码、编译与语法。用户此前完成的服务运行、性能采集，与本轮整理后的验证范围分开记录。

## 必要改动

| 部分 | 保留原因 | 审查边界 |
|---|---|---|
| 动态 inputReady 事件 | caller 原生生产者完成后，私有 AICore 流才能启动驻留 MK，避免占核等待形成资源环 | 每图独立事件，保留原完成 join；无新增 host 同步 |
| 动态 profiling 的独立等待与 pre-notify | 将等待单独打点时仍须满足原调度握手 | 无同步信息的任务仅最终 +2，不能额外 +1；非 profiling 保留原算子内等待 |
| A5 atomicAdd | 用户指定的已实测通知路径，避免逐 counter 的额外刷新 | A3 保留原原子路径 |
| 静态同步精简 | 删除等价 counter、同 lane 已观察的等待、已证明完成的依赖和无读者通知 | 保留贡献次数与重复通知，MIX 必须覆盖全部参与 lane |
| A5 counter 的紧凑 64 B 布局 | 隔离不同 counter 的潜在伪共享 | 同一 counter 仍共享；动态/A3 counter ABI 不改；仅 reset counter 前缀 |
| 按 lane 连续任务与预取 | 减少任务索引间接读取及重复 dcci | A5 入口统一刷新，动态/A3 维持逐任务刷新 |
| 队列候选与 TP 统一选优 | 多 rank 必须以相同候选次序和共同分数选中一致策略 | Store 协调放在计时区外；实际 SHMEM world 必须匹配 |
| GLM 首次实际 forward 校准与 replay 缓存 | build-only 占位输入不能用于执行 tune；正常 replay 避免重复扫描全图 | 普通 run 不自动 tune，重建后失效；revision 缓存仅用于 Session 私有桥接 |
| host profiling 导出及运行时开关 | 支持 SGLang start/stop、分类存储、多图 op 名称和时钟解析 | host 与 manager 同步构建；旧设备导出分支保留用于旧 ABI/flags |
| trace 阶段、tile、配色与 lane 排序 | 满足实际分析所需可读性 | 保留旧 7 字段数据兼容；不保证所有查看器支持 cname |
| benchmark 与回归辅助 | 重现吞吐测量、同步精简和流顺序问题 | 不属于服务请求路径，运行时由调用者主动选择 |

不引入 static_fusion 配置，不关闭动态 fusion，不保留已撤回的动态非 profiling GM 空 context 试探。历史报告保留其失败证据，并标明候选已撤回。

## 本轮清理和修正

- 将四个新增静态同步模块重复的队列、偏移、MIX 贡献及初始化校验抽到 `launch_plan/static_sync.h` 的内部接口。每个阶段仍重新校验当前私有图像，不跨阶段缓存旧贡献数；各模块保留独立的优化证明和变换。
- 删除未使用的 host profiler 配置状态及静态采样头中的旧导出依赖；将共用设备时钟移入 `profile_data.h`，统一导出器不再依赖静态采样模块。
- 简化 AICPU 旧格式导出分支的嵌套与缩进，保持 A3 偶数设备限制；关闭输出流后检查写入错误，避免缓冲写失败仍报告导出成功。
- 将 Session 私有缓存选项命名，说明固定 revision 的生命周期约束；没有增加公共配置。
- 修正多 rank benchmark 写同一输出路径的问题，TP 输出增加 `.rank<N>`；修正 benchmark 模式仍显示“跳过首次样本”的文案。
- 专项流顺序回归脚本增加 main 入口、动态模式/正数参数校验，并限制输入值在 BF16 精确整数范围，避免长轮次产生假失败。
- 修正 tune 文档：默认 76 次回放，baseline 加四种候选；更新已完成的用户测试状态及 trace 配色的查看器限制。

`set_env.sh` 唯一未提交改动是本机 CANN 绝对路径，它不是本次功能必需改动，原样保留在工作区。日志、表格参考资料、node_modules/package 文件、results 和其他旧工具调试文件不纳入本次提交。已整理的性能报告/汇总 CSV 属于复核材料，不包含原始 trace 或张量。

## 验证

隔离编译输出位于 `/tmp/a5-perf/review-20261016/`，日志为 `/tmp/a5-perf/review-compile.log`。

- A5 动/静态 AIC/AIV 编译、设备链接及 host runtime 编译/链接通过；A3 host、关闭 PRE_DISPATCH 的 host 编译通过。
- Session、Python binding、AICPU manager 编译通过。
- 六个 C++ 单元测试源文件分别按 A5/A3 编译通过，未执行。
- 12 个相关 Python 文件通过 AST/字节码编译检查，未导入 NPU 模块或执行测试；shell 语法及 diff 空白检查通过。
- 编译警告仅见既有 `packLaunchMeta` 的未使用参数 `curTid`，本轮没有扩大修改该既有接口。

重编译后动态 `kernel_host.o` 仍为 `e48d95f9b97383f0d8b5f805721848a2618083ead2f4e016f08063a0b99f7284`，静态 `static_kernel_host.o` 仍为 `298f4b6b3fee581bf645c00dc52c54f26be9b7fa35c062d83940a01fbe9cc4f1`，与用户上一轮实测版本完全相同。当前已安装的 SDK 未替换，`output/lib/libmega.so` 仍为 `e9ce8286f2f269ba2707b11b34542ba3586e532bd4271969762146fa91d34ad2`。

本轮 host 整理尚未执行回归；不能将编译通过表述为整理后的设备功能或性能已验证。
