# A5 动态卡死：统一 GM 等待路径，待用户验证

用户确认失败日志为 `/mnt/share/x00464572/sglang_npu/log.10.15.18`。本轮没有执行CPU/NPU验证程序、启动测试或干预服务。

## 已有证据与限制

- 日志明确八个rank均为 `SCHEDULING_MODE=dynamic`，fusion开启，TARGET为1892个op，其opId/算子名称序列与历史成功动态 `log.10.15.3` 完全一致。
- 03:00:06记录prefill批次、八个rank的target bridge与`[forward]use existing graph`，之后没有decode批次输出，03:02:33进入关闭。没有watchdog设备栈或明确的失败算子；HTTP200可以是流式响应头，不能证明生成完成。
- 该轮plog中八个rank都有后续HCCL资源分配/上下文初始化成功记录，未发现上次的EI0006。此证据不能排除后续通信算子等待。
- 实际从`/mnt/share/x00464572/cann-9.1.0/compat/Ascend-aicpu_pk.tar.gz`加载的manager与output/build一致，SHA256为先前校验过的`948454ad245b0e82ff4cbd6adce7fe8d338cd7e56a500f7e883801b040187267`。另一路`/usr/local/Ascend/cann-9.1.0`里的包确有不同版本，但日志没有从该路径加载，本轮不据此误判版本冲突或替换manager。
- `.19`切回静态后有持续decode记录。当前失败进程已退出，无法补采其AICore/AICPU现场。

现有证据只能把停顿定位到首次TARGET调用路径，不能确认具体阻塞算子或宣布根因已找到。

## 本轮候选修复

A5动态的非profiling路径原先仍传递带GM依赖指针和本地通知指针的`MkSyncCtx`跨C310间接算子调用；profiling路径已经在wrapper中等待并传空context。静态此前用后一方式规避过跨调用问题。

`aicore.cpp`现在仅在A5下，让profiling开启和关闭都使用`SEPARATE_INLINE_WAIT=true`：在GM上完成原字节偏移的依赖等待，再调用原算子函数，inline算子收到空context。动态pre-notify保留在wrapper，之后的最终通知和下游atomicAdd路径不变。A3保持原分支，dynamic fusion及其对象缓存不修改。

同时修正GM等待分支的边界：只有`hasSyncInfo && lastCondPtr != nullptr && nextTileSkipPreDispatch == 0`才发提前通知。无同步元数据时，仅保留`NotifyScheduler`原有最终+2，避免总计+3。同步元数据存在时，nextSkip=0为提前+1/最终+1，nextSkip=1为仅最终+2；关闭PRE_DISPATCH时仍仅最终+1。

这是基于已知调用风险的候选修复，不是对`.18`根因的证实。未改变fusion，但普通inline算子的等待点提前到初始化之前，可能改变动态性能，需要功能通过后再测；不要把本版动态直接当作未修改实现的严格基线。

## 编译、安装与下次验证

A5动态及静态AIC/AIV编译、设备链接、host编译和SDK链接通过；动态关闭PRE_DISPATCH的AIC/AIV也编译通过。静态四个设备对象重编译后哈希全部与前版一致，64 B counter静态路径保持原设备入口。编译检查不等于设备正确性或卡死已解决。

已原子更新build中的动态设备对象及host对象、build/output两处libmega.so，新库SHA256为`171c1635d1389e4ad83fc110bfd4cfb9da65c85c54f001253787111b005e2011`。没有更新builder、AICPU manager或fusion缓存。备份`/tmp/a5-perf/dynamic-gm-wait-sdk/backup_20261016_031608/manifest.json`，安装清单`/tmp/a5-perf/dynamic-gm-wait-install.json`。未提交、未推送。

用户重启SGLang后验证动态是否能产生decode/完成请求；若能profiling，metadata新增`dynamic_wait_mode=gm_empty_context`。若仍卡住，应在结束进程前采集原生线程栈和设备现场，进一步区分AICPU派发、依赖counter和融合通信等待。
