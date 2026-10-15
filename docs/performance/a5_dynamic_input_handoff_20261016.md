# A5 动态卡死现场与输入流依赖修复

用户保留了卡住的服务，最新日志为`/mnt/share/x00464572/sglang_npu/log.10.15.20`，worker PID102152–102159。本轮没有启动测试或推理，没有主动结束业务进程或执行重启。SDK修改已完成，设备验证待用户恢复环境后执行。

## 现场证据

`.20`明确为dynamic，已连续输出多个请求的decode，最后一条在03:54:44。因此上一版`gm_empty_context`候选修复没有消除卡死，不能宣布它已定位或解决根因。

03:56:06采集到八个worker的native栈，全部停在`try_prepare_target_verify`内的`status.item()`，通过torch_npu等待设备流完成。该同步点在当前TARGET提交前，也会等待上游任务，不意味着元数据Triton kernel本身有问题。

只读抓取host的`g_devEnv`状态：八卡最后选中的MK图都是graph1，220个DRAFT算子，`profile_flags=0`。当前TARGET还没提交；应检查DRAFT及它到元数据准备的完成链。该状态是最后选中的图，不单独证明某个具体算子正在运行。

设备寄存器快照中，卡4的96个活跃核，94个位置映射到旧版`aicore.cpp:104`的`while (GetStatus(lctx) != STAGE_AICPU_HS)`，另2个在其状态读取函数；卡0/1/2/3/5分别有20个位置映射到GM counter等待，其余大量在动态ring等待，另8个位置在wrapper文本外。没有把wrapper外位置未经核对就命名为某个通信算子。

为核对地址，使用原编译参数增加`-gline-tables-only`重新编译、链接了一份调试对象。两个单独AIC/AIV对象及最终链接对象的`.text`与采集时加载版本逐字节一致，链接文本5304 B；没有将这份调试对象装入SDK。用其已完成重定位的DWARF映射地址。原始寄存器记录与推导脚本保留，便于复核PC字段解释。

现场目录`/tmp/a5-perf/live-stall-20261016_035606`保留八卡线程栈、maps、host图状态、服务日志、plog、采集时kernel对象和调试代码一致性记录；`device-pc-locations.json`记录设备位置映射，`active-graphs.json`记录host状态。寄存器导出因45秒外部超时，仅取回device0–5的当前完整寄存器文本，不能称为八卡完整设备快照。

**采集影响：**本次使用`msnpureport -t 2 --docker`触发了寄存器flush；工具随后明确提示`Need reboot after export register`，已经告知用户，并停止继续触发寄存器采集。这不是无扰动采集，不应把触发之后的设备状态当作未经采集影响的进展证据。没有执行工具提示的重启。导出中还包含03:32/03:37的历史OOM记录，早于本轮服务启动，不能直接归因为本次卡死。

## 发现的顺序缺口

动态MK的AICore长期驻留kernel运行在私有`env.aicStream`，AICPU调度器排在caller流上。原实现有“private上下文准备完成→caller启动AICPU”，也有“MK完成→caller继续”的反向通知，但缺少“caller上的原生输入生产者完成→private启动MK”的输入依赖。

由此存在资源饥饿环：MK先占用全部核，停在STAGE_START等待AICPU；AICPU之前的原生生产者仍需要这些核，因而无法完成并让AICPU开始。卡4的启动握手等待、其他卡的下游等待，与该机制一致。缺少依赖是代码中可确认的问题；它能解释现场，但仍需复测确认是否消除全部卡死。

## 实现

为dynamic `DevEnv`及每图`GraphContextState`新增独立`inputReady`事件，创建、保存和加载均与图上下文绑定。在动态入口激活图后、准备上下文和启动persistent AICore前：

```cpp
aclrtRecordEvent(env.inputReady, callerStream);
aclrtStreamWaitEvent(env.aicStream, env.inputReady);
```

caller与private为同一流时跳过。事件不会与原有上下文就绪/完成事件复用；保持异步执行，不引入host synchronize，也不依赖profiling开关。后续AICPU与AICore完成join保留。图缓存切换及legacy graph0都有对应事件。

同时撤回上一版“所有A5动态调用都使用GM等待+空context”的试探修改，恢复原有非profiling算子内等待及初始化重叠；fusion保持开启、未修改其缓存。保留GM等待分支的`hasSyncInfo` pre-notify边界判断，防止无同步元数据任务在最终+2之外又多发+1。静态64 B counter布局和设备入口不变。

新A5动态profiling metadata带`dynamic_input_handoff=caller_event`；不再输出上一候选版本的`dynamic_wait_mode=gm_empty_context`。该标记仅用于确认版本，不代表设备验证已通过。

## 编译、安装、待验证

A5动/静态AIC/AIV编译、设备链接、host编译及SDK链接通过；A3 host编译通过。静态四个设备对象重编译后哈希仍完全不变。现有`tools/profile/test_mk_stream_handoff.py`可用于恢复后的专项回归：它覆盖原生生产者排队、同图连续异步replay、不同图交替和原生消费者。本轮只检查语法，没有执行该NPU程序或其他设备测试。

build/output两处libmega.so新SHA256为`e9ce8286f2f269ba2707b11b34542ba3586e532bd4271969762146fa91d34ad2`；动态kernel_host.o为`e48d95f9b97383f0d8b5f805721848a2618083ead2f4e016f08063a0b99f7284`。静态kernel_host.o保持`298f4b6b3fee581bf645c00dc52c54f26be9b7fa35c062d83940a01fbe9cc4f1`。未更新builder、AICPU manager或独立算子。

SDK采用原子替换，备份`/tmp/a5-perf/dynamic-input-ready-sdk/backup_20261016_040615/manifest.json`，安装清单`/tmp/a5-perf/dynamic-input-ready-install.json`。未提交、未推送。用户恢复设备环境并重新启动SGLang后，先验证动态连续请求和跨请求DRAFT/TARGET切换，再采集同环境性能数据。
