# A5 GLM5.2 静态调度故障交接

更新：2026-10-16（Asia/Shanghai）。供在 A5 环境中启动的 Codex 直接接手。

## 目标与当前状态

修复 GLM5.2 静态 warmup 的 AICore 执行异常，完成环境侧复现、定位和必要回归。用户最新要求：只保留 `SCHEDULING_MODE=dynamic|static`，默认 dynamic 开启跨算子 fusion，static 关闭 fusion，先打通静态模型；动态 fusion 原来稳定，不引入无必要的融合修改。真实权重 GLM 完整 78 层 TP8、BS1/2/4/8/16 静态 warmup/replay 与有限值检查已通过，八个 rank 正常退出；真实 NextN 权重 MTP TP1 三步图也通过 warmup/replay。原动态 fusion 实现已恢复，4 层 TP1 对照通过。模型静态执行已打通；完整框架精度验收、多卡 MTP 和正式服务请求验证不在本次已通过范围。提交至 `codex/a3-static-scheduling`，推送仍受凭据/DNS 限制。

以下旧故障证据来自用户日志；现场续测结果单独列出。CPU 检查和编译通过不代表设备执行通过。

## 合并已 fetch 的 mega_rebuild（2026-10-16）

合并当前 `origin/mega_rebuild` 的 `b120e804`（上次基点 `66a2d93f`，本地 reflog 显示用户于10月16日05:45 fetch更新）。包含动态输入依赖、多BS缓存key和SHMEM容量参数/校验。runtime的同义输入事件冲突已统一成 `inputReadyEv`，保留每图事件、同流跳过及错误返回，只创建/记录/等待一套；原静态调度、TP tune和profiling保留。SHMEM新增可选 `buffer_bytes`，与本分支的TP世界记录同时保留；graph key在缺少显式batch_size时可从q_seq_len长度推导。

隔离A5/A3 host编译及runtime链接、两份Python源码编译/AST和diff检查通过；事件统一前后host `.text`逐字节一致。未执行测试程序或启动服务，未替换已安装SDK。本机set_env.sh及未跟踪文件保持原样。验证记录在 `/tmp/a5-perf/merge-mega-rebuild-20261016/`。本轮只做本地合并，不推送。

## 本地提交前审查与清理（2026-10-16）

已审查调度正确性、TP tune、profiling、封装及新增辅助代码，保留输入流依赖、同步精简、64 B布局、连续任务缓存和统一host导出。抽出四个静态同步模块共用校验，清理无用状态/依赖、规范旧导出分支，修正TP benchmark输出互相覆盖及文档中的tune次数（默认76次）。见[必要性、清理与验证记录](performance/a5_code_review_20261016.md)。

隔离编译通过：A5设备/host、A3 host、关闭PRE_DISPATCH的host、Session/binding/manager、A5/A3六组C++测试源；Python/shell语法和diff检查通过。未执行测试程序、启动服务或替换SDK。动态/静态设备对象哈希均保持上一实测版，安装的libmega仍为e9ce8286。set_env.sh本机CANN绝对路径及无关临时文件保持未提交，当前功能修改准备本地提交，尚未推送。

## 最新用户实测：动态恢复运行，同阶段静态已领先（2026-10-16，04:45/04:52）

用户确认动态已跑通。动态`profile_20261016_044541_910598470`/log.10.15.21、静态`profile_20261016_045205_479677910`/log.10.15.22，各8卡112次capture。动态metadata为caller_event，静态64 B布局保留。此处记录运行恢复，不等同于长期稳定性或正式精度验收。

剔除首通信的八卡部分窗口中位数：TARGET动态20.060514→静态18.604575 ms（缩短7.26%，逐卡7.24%–7.28%）；DRAFT1缩短5.05%、DRAFT3缩短3.82%。全部96次TARGET按DAG折叠后均匹配1892个语义算子；按完整首通信链边界，静态18.597882 ms，比动态缩短7.29%。首通信仍受快慢卡/采集影响，不以完整profile跨度判性能。

device0语义对齐后，平均窗口20.051655→18.606602 ms：通信链覆盖少0.185717 ms、其他算子覆盖少0.959209 ms、空档少0.300127 ms。静态dispatch平均0.489 us，比动态0.626 us短；notify约0.215/0.218 us接近。静态wait平均并发61.92lane对动态14.59，仍高但墙钟更短，不据此直接加sleep。MoE三处交接空档合计0.607457 ms，占静态空档52.4%，应优先检查最后生产者/就绪后排队。动态matmul_rope/FP8启动展开仍大，是另一检查方向。

两轮各70条排除首条后的decode日志token序列一致、accept len均6；吞吐中位数221.710→232.145 token/s，逐条改善中位数4.18%，仅作方向佐证，不替代正式ais_bench结果。动态host总marker包含同步导出，静态在其之前结束，不能直接比较总host marker。此次只离线分析与文档整理，未改runtime/SDK、执行测试、干预服务或改写原始profiling。见[分析报告](performance/a5_bs1_dynamic_static_20261016_0452.md)与[逐capture统计](performance/a5_bs1_dynamic_static_20261016_0452.csv)。

## 当前版本：动态输入流依赖修复，已抓卡死现场（2026-10-16，后续用户已跑通）

用户保留`.20`卡死服务，worker102152–102159。上一GM空context候选已能连续decode，但03:54:44后仍卡住，不能称已解决。八卡native栈都在TARGET提交前的元数据`status.item()`等待设备流，host最后选中的MK图均为graph1/DRAFT220ops、profile_flags=0。卡4寄存器位置映射显示96核处于MK启动握手等待；卡0/1/2/3/5有大量ring/依赖等待。调试对象与采集时对象的链接`.text`逐字节相同，保留地址映射材料。

代码确认动态private AICore流缺少caller原生生产者→private启动的输入依赖，存在MK先占满核等待AICPU、caller的原生生产者无法执行从而阻止AICPU启动的资源环，与现场一致；是否消除全部卡死仍需复测。已新增每图独立inputReady事件：caller record→private wait，放在动态prepare/launch之前，原有完成join保留，不增加host同步。恢复动态非profiling原有算子内等待，撤回上一GM空context试探；保留hasSyncInfo pre-notify边界修正。fusion及静态64B路径不改。新A5动态metadata为dynamic_input_handoff=caller_event，旧dynamic_wait_mode标签不再输出。

现场在`/tmp/a5-perf/live-stall-20261016_035606`。本次msnpureport -t2寄存器采集触发flush并提示“Need reboot after export register”，已告知用户，不再触发；它不是无扰动采集，没有执行重启或主动结束业务进程。外部45秒超时前仅导回device0–5当前寄存器，八卡host栈完整。用户问是否可退出，已告知关键材料保存完毕。不要把导出的历史OOM或采集后状态误当本次原始故障。

A5动/静态编译、链接通过，A3 host编译通过；未执行设备回归。静态四个设备对象哈希不变。build/output最新libmega SHA256为`e9ce8286f2f269ba2707b11b34542ba3586e532bd4271969762146fa91d34ad2`，动态kernel_host.o为`e48d95f9b97383f0d8b5f805721848a2618083ead2f4e016f08063a0b99f7284`。备份`/tmp/a5-perf/dynamic-input-ready-sdk/backup_20261016_040615/manifest.json`。未提交/推送；用户恢复环境、重启SGLang后验证。见[现场证据、顺序修复与采集影响](performance/a5_dynamic_input_handoff_20261016.md)。

## 历史候选：A5统一GM等待（2026-10-16，非profiling改动已撤回）

用户确认`log.10.15.18`为本次动态卡死日志：fusion开启、TARGET1892个op与历史成功动态的名称序列一致；最后为首次TARGET的`use existing graph`，没有decode输出，后被关闭。不是依据现有日志就认定某个fusion或counter卡住；未采集到设备现场，具体根因未证实。实际CANN包中的manager与既有正确产物948454ad一致，未替换manager。

已将A5动态非profiling路径也改为GM wrapper等待+空MkSyncCtx，采用静态既有的C310跨调用规避；保留dynamic fusion及pre-notify/final-notify传输。补充hasSyncInfo判断，保证无同步元数据任务没有额外提前+1（原最终+2保留）。这可能改变inline算子的初始化/等待重叠，功能和性能均待验证；不要宣称已解决本次卡死或将新动态视为原始实现的严格基线。

A5动/静态AIC/AIV及链接、host编译通过，动态PRE_DISPATCH=OFF设备编译也通过；静态四个设备对象哈希完全不变。build/output新libmega SHA256为`171c1635d1389e4ad83fc110bfd4cfb9da65c85c54f001253787111b005e2011`，dynamic kernel_host.o为`7282a8f125a604448e6078280b6f93b9e82d5c196502b23c8346a03c544c4c7d`。profiling新增dynamic_wait_mode=gm_empty_context。备份`/tmp/a5-perf/dynamic-gm-wait-sdk/backup_20261016_031608/manifest.json`。未执行验证程序/设备测试或重启服务，用户自行重启验证；未提交、未推送。见[日志证据、候选修复与限制](performance/a5_dynamic_gm_wait_20261016.md)。

## 最新用户实测：服务器重启后，64 B counter版明显变快（2026-10-16）

用户新采集 `profile_20261016_010558_125652280`，服务 `log.10.15.16`、PID3011–3018；明确重启了服务器。112个capture全部带 compact_cacheline/64 B，24份同步图的贡献数、映射和bank/reset长度一致。前后拓扑一致，但重新tune后队列均有变化，TARGET策略名仍为earliest_ready_gap_fill。因此不能把跨轮改善全部归因于padding，需重启后的同环境对照。

按此前剔除首通信的八卡部分窗口中位数：TARGET 20.449321→18.535243 ms（缩短9.36%，各卡9.35%–9.38%）；DRAFT graph1 2.081953→1.965847 ms（5.58%），graph3 2.491053→2.416364 ms（3.00%）。当前TARGET窗口低于历史动态19.871324 ms约6.72%，尚不是同环境动态/端到端性能结论。profiling关闭的tune TARGET选中策略20.900450→19.092930 ms，同向改善。

device0按完整语义链对齐后，未被算子窗口覆盖的空档均值2.031512→1.139731 ms；生产者结束→消费者首kernel的AllReduce交接3.153→1.463 us，transpose 2.338→0.875 us。dispatch均值0.797→0.471 us，notify累计没有下降。wait平均并发64.31→62.03lane，仍远大于历史动态记录的14.05，但动态fusion内部等待统计不全、该数也不是GM读次数；高wait并发本身不能直接当墙钟瓶颈。

本轮只离线分析、更新报告与交接，没有改SDK/runtime、加sleep、启动测试或改写用户profiling。运行恢复并有完整capture不等于正式精度验收。建议保留当前布局，补重启后同环境动态及固定队列下布局对照，再独立评估有上限的短退避。见 [本轮数据与归因边界](performance/a5_bs1_counter_layout_20261016.md) 和 [逐capture统计](performance/a5_bs1_counter_layout_20261016.csv)。

## 上一次启动失败：首次 eager prefill 的 HCCL/UB 建链（2026-10-16，后续重启服务器后已运行）

用户报告 `/mnt/share/x00464572/sglang_npu/log.10.15.13` 未拉起。日志中 00:31:28 HTTP 应用已启动，但首次 eager prefill 未完成；00:33:46 TP1–TP7 报 HcclAllreduce/EI0006，随后服务退出。不是仅凭 Python 的 attention `.to()` 栈定位，已检查底层 plog 和 TP0 native 栈：

- TP0/PID3655062 的 native 栈停在 `RaGetDevEidInfoList → HrtRaUbCtxInit → InitCommResource → HcclCommInitRootInfoConfig → torch.distributed.all_reduce`。
- `/root/ascend/log/run/plog/plog-3655062_20261016002827805.log`：00:32:03.858439 开始一次 `RaGetDevEidInfoList(phy_id=0)`，后续同线程的拓扑日志到 00:33:25.096494 才出现，间隔约 81.238 s；之后又执行同类 EID 查询。
- 七个 rank 的 debug plog `ChannelStatus::INIT` 未完成项均为 `remoteRank=0`，连接超时为 120 s。`log.10.15.12` 也复现相同卡0 EID 查询停顿和 HCCL 超时。

本次失败日志没有 static prepare/布局校验错误、静态 warmup 或 tune 记录；调用路径为 eager prefill，尚无这次 counter 重映射的设备执行验证。证据优先指向卡0 UB/EID/HCCP 初始化过慢，具体底层原因仍待环境侧排查，不能据此声明 counter 新版已经功能通过。npu-smi 只读查询能返回且未列出 NPU 业务进程；健康标记不等于 UB 通信初始化正常。

本轮只读排查并更新交接记录，没有改 runtime、回退 SDK、启动测试、重启服务、重置设备或修改 HCCL 超时。当前 SDK 仍是下面的 `ecc1cb...`，静态 counter 隔离待环境恢复后由用户验证。

## A5 静态活跃 counter 独占 64 B（2026-10-15，用户自行验证）

最新用户要求开始实施、修改后由用户验证。已在所有同步精简后增加静态私有 counter 重映射：仅保留仍被引用的 counter（包括零值读者），按逻辑 ID 紧凑编号，每项独占 64 B；同步改写 wait 偏移、notify 目标和列表偏移。通知列表放在 counter bank 尾部、reset 范围之外，reset 源单独上传，按实际 padded 前缀执行原 D2D reset。初始化/贡献/队列/偏移校验及设备 bank 首地址 64 B 对齐检查已加入。所有同一 counter 的贡献者仍共享一个槽位，不分片，不修改 MIX 贡献、A5 atomicAdd、旁路等待、队列、fusion 或全局 COUNTER_INTERVAL。动态和 A3 保持原布局。此项用于验证不同 counter 的潜在伪共享，不能消除真实共享；收益未实测。

新 metadata 带 `static_counter_layout=compact_cacheline`、`static_counter_interval_bytes=64`、`static_counter_count`、`static_counter_reset_bytes`；sync_graph 保留旧逻辑字段，新增 `physical_counter_layout.logical_to_physical_slot` 等物理映射信息，旧分析脚本可继续使用。A5/A3 host、A5 关闭 PRE_DISPATCH 的 host 及新增验证程序的 A5/A3 编译通过，验证程序未执行。build/output 两处 libmega.so 已更新，SHA256 `ecc1cb117d9e1764ffd4c16b4acb1deaee0e2064358a66e39b4516bb55fb6b7f`；动态和静态设备入口对象未变。未启动测试或干预服务，用户需重启加载；未提交、未推送。备份 `/tmp/a5-perf/static-counter-layout-sdk/backup_20261015_235823/manifest.json`。见 [布局、检查和验证状态](performance/a5_static_counter_layout_20261015.md)。

## A5 静态 task 缓存修改：入口刷新、去掉逐 task dcci、预取下一任务（2026-10-15，用户自行测试）

用户要求修改后自行测试。已在 A5 pk_static_main 入口读取任何 context/queue 元数据前，做一次 ENTIRE_DATA_CACHE/CACHELINE_OUT dcci，覆盖图切换、地址复用及物理核映射变化；ExecuteTile 新增默认 false 的 IMMUTABLE_TASK 模板参数，仅 A5 static 传 true 省掉逐 task 的 dcci。静态循环在执行当前 tile 前、队尾边界内 dc_preload 下一条连续 TaskEle。动态与 A3 的 per-task 刷新保持原样；共享 counter/原子/旁路读取、MIX、算子 ABI、当前同步信息预取及 fusion 均未变。

新 metadata 带 static_task_cache=entry_flush_prefetch，layout 仍为 lane_contiguous；A3 为 per_task_flush。预取成本计入当前 dispatch；每 launch 的整缓存入口刷新发生在首个事件前，不能仅用 dispatch 下降宣称完整图收益。

静态 AIC/AIV、嵌入对象及 host runtime 编译/链接通过，build/output 两处 libmega 已原子更新，SHA256 `75ba539a02aa83dca6c42eff67c609d19d64d6d160c700e1960174b6a8095b05`。动态 kernel_host.o 哈希不变，builder 模块、AICPU manager、独立算子未更新。未运行 CPU/NPU 测试或启动/重启服务；用户重启后测试。备份 `/tmp/a5-perf/static-task-cache-sdk/backup_20261015_231902/manifest.json`。未提交、未推送。见 [缓存与预取实现记录](performance/a5_static_task_cache_20261015.md)。

## 第七轮用户实测：连续布局已生效，检查共享与对齐（2026-10-15）

用户采集 `profile_20261015_230828_002955990`，日志 `log.10.15.10`。112 个设备图全部带 static_task_layout=lane_contiguous。TARGET 首通信后全卡窗口中位数 20.483433 ms，前轮 20.618883 ms，缩短约 0.66%，但 tune 由 earliest_ready 换为 earliest_ready_gap_fill、MoE 窗口也变化，不能唯一归因于布局。dispatch 均值仅从 0.904710 到 0.902660 us，未见清楚改善。

对齐编译期检查通过：TaskEle/CounterSyncInfo/HostCounterSyncInfo 均 size=64、alignof=64；TaskStat=64，Metrics=640064 且记录从 offset64 开始，StaticTileCost size/align=64。CANN 本地3510分支 cacheline=64；aclrtMalloc 返回64对齐，序列化同步段也按64对齐。未新运行程序读取实际设备地址。任务描述已按lane独立，只读共享不是通常的写伪共享。

A5 counter仍4 B间隔。本轮device0 TARGET有2041个活跃counter、421条line，其中212条line包含多个活跃counter及多个写入lane；1772个counter本身有多写入lane，150个各有96lane贡献。前者只是潜在伪共享布局，后者为真实共享，padding不能消除；计数器主要影响wait/notify。不要直接每核复制共享counter或全局改COUNTER_INTERVAL；先查静态dcci和预取，再受控验证只读同步描述私有化/活跃counter隔离。本轮未改SDK或运行时、未启动测试/服务。见 [数据、对齐与共享分析](performance/a5_bs1_dispatch_cachelines_20261015_v7.md)。

## 静态 dispatch 第一项：连续任务描述（2026-10-15，实现时未启动测试）

用户要求开始优化后，已实现 host 按 schedule.tiles 顺序物化连续 TaskEle，设备由 tasks[tiles[position++]] 改为 tasks[position++]。StaticAicCtx 不再上传设备 tiles 指针，offsets/队列顺序不变；MIX 描述按 lane 复制，但依赖信息和 counter 仍共享，tile/group/函数/参数元数据不变。host 全局 ID 映射保留，cost sample 仍按原 position-1 回填。正常缓存命中不新增 host 工作。未同时改变 dcci、预取、profiler barrier、ExecuteTile 调用或 fusion，以便隔离布局效果。

按上一轮实际 TARGET 图估算，设备任务描述相关存储增加约 0.564 MiB。下次 metadata 带 `static_task_layout=lane_contiguous`。静态 AIC/AIV、嵌入对象及 host runtime 已重新编译/链接，并更新 build 对象及 build/output 两处 libmega.so，SHA256 `f798a4e44bd21e772e2812825ade82c591936bed866210a0ddbae4c6cb6f864b`。动态入口 kernel_host.o 哈希保持原值，buildGraph/ascendmk_rt/AICPU manager/独立算子未更新。

编译、链接、嵌入符号与 diff 检查通过；没有执行 CPU/NPU 测试、推理或启动/重启用户服务。重启才生效，性能与设备正确性待实测。备份 `/tmp/a5-perf/static-contiguous-sdk/backup_20261015_230203/manifest.json`，清单 `/tmp/a5-perf/static-contiguous-install.json`。未提交、未推送。见 [连续布局实现记录](performance/a5_static_contiguous_dispatch_20261015.md)。

## Trace 配色与 dispatch 方案（2026-10-15）

用户要求同一个 op 的各阶段同色。已同步 SDK 两个转换器、SGLang 主目录与独立 worktree 的 profile_export.py：事件名称统一为 `<算子名>_<opId>`，Chrome cname 按 opId 固定选色；Perfetto 默认按名称取色。阶段与 tile 保留在 args.phase/tile_id，原始含阶段/tile 名称在 args.event_name，cat 保留 mode.phase。最新 `profile_20261015_224211_042109060` 的 8 卡已有 trace 已更新，另导出 `mk/trace/TP-0-target-sample.trace.json` 及 gzip 版。备份在 `/tmp/a5-perf/op-color-backup-*`。AST/diff 和导出数据检查完成，未启动测试、未更新 SDK 库或干预服务。新转换器未来生效需重启服务；已有 trace 重新导入即可。

gzip level 3 为减少磁盘和转换阶段写入量；配色前本轮 TP0 普通 JSON 约 287 MiB、gzip 约 22 MiB，无损，不改变事件时长。新普通 JSON 示例约 61 MiB，可直接查看，不强制用户解压。

已核对静态 dispatch 为 queue 索引→全局 TaskEle 间接读取→共享 ExecuteTile 的 dcci/同步信息预取/解码。profiling dispatch 含 barrier 和部分记账，动态还把 AICPU 到达等待排除在计时外，因此 0.905 vs 0.625 us 不能当完整调度成本。任务热字段和 launchMeta 已打包，不再把它们当新方案。建议先按 lane 连续物化任务，再单独评估静态 dcci 策略和下一任务预取；尚未实施设备 dispatch 修改。见 [当前实现、计时边界与优化顺序](performance/a5_static_dispatch_plan_20261015.md)。

## 第六轮用户实测：完成证明命中，但 TARGET 总体变化很小（2026-10-15）

用户采集 `sglang_npu/mega_profile/profile_20261015_224211_042109060/`，日志 `log.10.15.9`，PID 3534581–3534588。112 个设备图、24 个同步图、8 个自动 trace 完整。本轮仅离线分析，没有启动测试/服务或更新 SDK，未提交、未推送。

TARGET 每卡新增完成证明实际删除 2763–2771 项等待、2688–2696 次无读者通知，接近上轮离线覆盖估计；全部同步图的贡献初值、保留读者和 metadata 删除量一致。用户运行通过不等于正式精度回归。全部卡首通信后窗口中位数前版 20.682687 ms、本轮 20.618883 ms，仅缩短约 0.31%，在之前波动范围内；历史动态 19.871324 ms，仍差约 0.748 ms / 3.76%。DRAFT graph 1/3 为 2.061179 / 2.480883 ms，已接近动态 2.064357 / 2.475952 ms。

通信链窗口累计约缩短 61 us，链外部分基本不变；未被任何 op kernel 窗口覆盖的空档仍约 1.974 ms，动态约 1.442 ms。后续优先静态 dispatch 元数据读取/预取与交接路径，不继续堆局部 counter 去重；保留 A5 atomicAdd、C310 空上下文正确性修复、静态无 fusion。本轮 TARGET tune 换成 earliest_ready，baseline 本身也变慢，不能将跨轮 candidate 差值算作代码收益。见 [第六轮分析与逐次数据](performance/a5_bs1_static_dynamic_20261015_v6.md)。

## 第六项实现：已完成生产者证明与无读者通知精简（2026-10-15，实现时未启动测试）

第五轮用户实测后的下一项优化已实现：新增 `static_completion.h::coalesceStaticCompletedDependencies`，在通知合并→等价 counter 合并→重复等待精简之后，利用本 lane 已执行完的普通 tile、以及先前完整等待证明的全部生产者完成条件，删除冗余等待；MIX 只有全部参与 lane 均有先前证明才删除共享等待。汇总全图剩余读者后，才删除无读者 counter 的全部通知并将初值/reset 副本置零。保留 `ExecuteTile` 的既有 pipeline barrier，未改设备入口、算子、atomicAdd、任务 ABI、固定队列或 fusion 配置。正常缓存命中 replay 不增加图扫描。

新增 profiling 字段 `wait_checks_removed_by_completion`、`notification_updates_removed_without_readers`、`counter_groups_without_readers`，原累计删除量包含本阶段；sync_graph 导出最终上传结果。第五轮旧队列离线预估每卡约 2764–2771 个等待 / 2689–2696 次通知，不能当作新实现实测覆盖或收益；重新 tune 后队列可能变化。

验证程序 A5/A3 编译、A5 host runtime 编译/链接及 diff 检查通过，未执行 CPU/NPU 测试或启动/重启服务。build/output 两处 libmega.so 已原子更新，SHA256 `c9214a33586c71bb99cceeeeae8e3d8fe1f439bf069cddb18be8a48d69ed9638`。buildGraph/ascendmk_rt 未变；服务需重启加载。备份 `/tmp/a5-perf/static-queue-opt-sdk/backup_completion_20261015_220856/manifest.json`。未提交、未推送。见 [实现、证明约束和验证状态](performance/a5_bs1_static_completion_20261015.md)。

## 第五轮：用户测试后确认 counter 合并有覆盖和性能改善（2026-10-15）

用户已完成测试并采集两轮静态数据：`profile_20261015_205237_629273380`、`profile_20261015_205351_904019030`，同一组 PID 3402035–3402042，日志 `log.10.15.8`。本轮仅离线分析，没有启动测试/服务或改运行时及 SDK。以下旧节的“待验证”指实现完成时的状态；本轮已有真实覆盖，不将用户功能反馈当作完整精度回归。

TARGET 全部卡首通信后窗口中位数上轮 20.961223 ms，两次新静态为 20.337645 / 20.682687 ms（缩短约 2.97% / 1.33%）；历史动态 19.871324 ms，仍差约 0.466 / 0.811 ms。新静态两轮本身波动约 0.345 ms，动态不是同场数据，不能将这些部分窗口当作完整图或端到端收益。

TARGET 每卡 counter 组 5419→4735，通知从 52278 次删除 12435–12440 次（约 23.8%），等待删除 336 项。device 0 减少的通知约 90.3% 来自 matmul_rope（14976→3744）。最新未被任何 op kernel 窗口覆盖的空档约 2.017 ms，动态约 1.442 ms；优先继续查任务交接，不能把静态 wait 全核累计当墙钟损失。

完整同步图给出下一项实际覆盖：考虑先前完整等待证明的生产者完成、以及同 lane 已执行完的非 MIX tile，TARGET 每卡尚有 2764–2771 个等待项满足充分删除条件；其后约 2689–2696 次通知变为没有读者的候选。尚未实现，不能声称性能收益。优先图证明的同 lane 依赖精简、静态 dispatch 元数据读取，不继续堆候选或擅自开启 static fusion。见 [第五轮完整分析与逐次 CSV](performance/a5_bs1_static_dynamic_20261015_v5.md)。

## 等价 counter 合并（2026-10-15，实现时未启动测试）

根据第四轮 TARGET 去重命中为 0 的结论，新增 `static_counter.h::coalesceStaticCounters`：使用完整生产者全局 tile ID 多重集合，精确合并代表同一完成条件的 counter，消费者重定向到 canonical counter，删除生产者发往别名 counter 的通知；MIX 仍按全部三个 lane 发布，canonical 初值和通知多重性保留。处理顺序为通知合并→等价 counter 合并→重复等待精简，只改 prepare 阶段私有上传副本，不改原始 DAG/队列、kernel ABI、reset 或 fusion 配置。正常 revision 命中不增 host 工作。

新增 profiling 的 counter_groups_before/after、notification_updates_removed_by_alias、wait_checks_removed_by_alias/queue。每个 graph/policy 的 `metadata/static_sync_<pid>_<device>_<graph>_<policy>.json` 导出真实优化前后等待/通知、初始计数、队列和 successor edges，capture metadata 用 files.sync_graph 引用。旧 trace 不含 counter ID，不能给出实际 GLM 覆盖率；不把该机制当作已兑现收益。

新增 CPU 程序 test_static_counter.cpp 已编译但未执行；A5 host runtime 编译/链接和差异检查通过。没有启动 CPU/NPU 测试或服务，没有重编设备入口/独立算子或修改 SGLang。新 libmega 已原子更新到 build/output，SHA256 `ddb1399c8989e3acda10a0bd816b3a4d2c7df4393c8b46b65e59760ca1979783`；其余两库哈希不变。备份 `/tmp/a5-perf/static-queue-opt-sdk/backup_counter_20261015_195323/manifest.json`。运行进程需重启后加载新库；实际正确性、覆盖率和性能均待验证。见 [机制及验证状态](performance/a5_bs1_static_counter_sharing_20261015.md)。未提交、未推送。

## 第四轮分析：重复等待精简不覆盖 TARGET（2026-10-15）

最新采集 `sglang_npu/mega_profile/profile_20261015_192926_217266870/`，日志 `log.10.15.7`。本轮仅分析数据，没有改运行时代码、没有启动测试/服务。

新增 static_sync 已实际生效。全部 8 卡 TARGET 每次 56607 个原等待项、删除 0；graph 1 为 3086/0；graph 3 为 4038/67（删除占比约 1.66%，不是耗时收益）。TARGET 的通知合并也仅删除每卡 52278 次中的 0–4 次。上轮对重复等待收益的预期偏高，本次明确证实其没有覆盖主要图，不再继续堆叠该方向。

TARGET 首通信后窗口中位数上轮 20.953047 ms、本轮 20.961553 ms（+0.04%），主要计算窗口持平。本轮 tune 换选组合候选，但 baseline 也变化，不可将候选计时降低归功于删除数为 0 的等待精简。详细证据和后续同图对照/图级依赖分析方向见 [第四轮分析](performance/a5_bs1_static_dynamic_20261015_v4.md)。SDK 版本仍为上一节记载的 30e4d5c2...，本轮未更新产物。

## 第三轮：固定队列重复等待精简（2026-10-15，未启动新测试）

最新采集 `sglang_npu/mega_profile/profile_20261015_191029_006171930/`，日志 `log.10.15.6`。8 卡自动 JSON 和 host flush 已实际生效。TARGET 仍选 earliest_ready，21.58406 ms；组合候选 21.622385 ms，没有额外收益证据。首通信后诊断窗口 20.9530 ms，上轮 20.8858 ms，基本持平，不继续叠加队列候选。

新增 `static_wait.h::coalesceStaticWaits`，在通知合并后、上传静态 TaskEle 前，仅对私有副本删除同一 lane 已满足的重复 counter 等待。MIX 必须在全部参与 lane 上都已满足才删除共享等待项，保留各 lane 首次等待和每次图 counter reset。原始 DAG/队列、设备循环、dynamic fusion 不改，static 仍无 fusion。只在 prepare/cache miss 时运行，正常 replay 不增加 host 分析。下一份静态 metadata 的 `static_sync` 提供 `wait_checks_before/removed` 及 `notification_updates_before/removed`；等待项计数不是自旋读取指令总数。

C++ 新增等待精简和既有通知测试程序已编译但未执行；SDK 编译/链接及差异检查通过。没有启动新服务或测试、没有重启/停止用户服务、没有改 SGLang 或设备代码。新 libmega 已原子更新到 build/output，SHA256 `30e4d5c2ef57bab78ce8562b7e67b5cb72c259a6b5559be74caea60bd3f7b087`；其余两库哈希不变。备份清单 `/tmp/a5-perf/static-queue-opt-sdk/backup_wait_20261015_191908/manifest.json`。需重启才使用新库；该项正确性和性能尚未实机确认。见 [第三轮分析](performance/a5_bs1_static_dynamic_20261015_v3.md)。

## 最新 profiling 整理与组合候选（2026-10-15，未启动新测试）

最新用户采集来自原 SGLang 目录 `log.10.15.5`，PID 3311269–3311276。该服务确已使用第一轮队列优化，但 profiling manager 仍旧，未生成可视化 JSON。已同步 profiling 相关改动到实际 `/mnt/share/x00464572/sglang_npu`（保留其余用户改动），默认按可读时间戳建会话目录、停采集后自动转 gzip JSON 并返回位置；重启服务后生效。

已有 112 个设备图采集已整理为 `sglang_npu/mega_profile/profile_20261015_183537_static_bs1/`，8 张卡各完整 trace 已生成；另有 `mk/trace/TP-0-target-sample.trace.json` 可直接打开。原始数据保留，完整 gzip 校验与代表性 JSON 解析通过。旧服务没有 flush host，本次无法补出 host 事件；其仍可能使用的 host 目录已保留。

TARGET 首通信后诊断窗口中位数 20.8858 ms（旧 static 21.6289 ms）；本轮 tune earliest_ready 21.64278 ms，比本轮 critical_path 21.79306 ms 快约 0.15 ms。跨采集基准有变化，不把这些值当作严格端到端收益。详见 [第二轮分析](performance/a5_bs1_static_dynamic_20261015_v2.md)。

根据量化/矩阵乘仍有 tile 启动离散，新增内部 `earliest_ready_gap_fill` 候选。保留现有全部候选和 TP 一致选择/1% 回退阈值，静态无 fusion；默认一次校准从 62 增为 76 次，正常 replay 不增开销。仅做 C++ 程序编译、SDK 编译和静态检查，没有运行 CPU/NPU 测试或重启服务；本次用户采集不是新组合候选的结果。

新 SDK 已成套原子更新到 build 与 output/lib。libmega SHA256 `8d6e02135cc0ee2024968a5ccb8e3864e1f5af51f74979eacb9c253a2fcecd7f`；buildGraph `62ad297bb1734b9ab315abcf8585890902186ad6857d7e6ce6acd49470742ae9`；ascendmk_rt `5b0f0d505364e90dbaacd5ff6e063b0c3f5025dbf17571ea8bf616c7d13dd0b2`。备份 `/tmp/a5-perf/static-queue-opt-sdk/backup_v2_20261015_185601/manifest.json`。SGLang 源码备份 `/tmp/a5-perf/sglang-profile-layout-backup-20261015_183957/`；未提交、未推送。

## BS1 profiling 后的静态队列优化（2026-10-15，未启动测试）

用户确认首次 AllReduce 长等待主要来自快慢卡和 profiling 扰动，该段不计为静态退化。两组采集、后续图窗口及证据见 [BS1 分析](performance/a5_bs1_static_dynamic_20261015.md)。本轮按用户要求实现队列优化，保持 `SCHEDULING_MODE=dynamic|static`，动态 fusion 开、静态 fusion 关。

- `StaticSchedulePolicy` 增加内部候选 `earliest_ready`（按预测依赖就绪时间排序，同起跑时间优先生产者物理组）和 `gap_fill`（用独立 CUBE/VEC 填队列空档，不跨越已排 MIX 的各 lane 同步边界）。`critical_path` 原策略和默认轮转队列保留。full-width MIX 仍绑定 tileId 对应物理组；设备循环不变，不做运行时跳过任务。
- tune 统一比较 baseline + 三种加权候选，两轮反序，仍以 1% 为采用阈值，否则回退。默认一次校准 62 次回放（原 34 次），每图只校准一次；正常 forward 仍一次回放。日志新增 `policy` 和 `candidates_ms`。
- 新 `python/blockrt/runtime/static_tuning.py` 通过已有分布式 Store 在每次计时结束后汇总最慢 rank 耗时，所有 rank 采用相同候选顺序/胜出策略。Store 不在计时区内，不使用 NPU collective。`init_shemm` 记录 world size/rank；TP world 必须与默认 distributed world 相符，否则明确报错，不跨无关 DP 组做同步。
- 仅完成 C++ 测试程序编译、Python AST/差异检查及 A5 SDK 三个库的编译/链接；新增空档回填、MIX fence、生产者亲和、候选选择/回退和 Store 协调测试，但按测试暂停要求没有执行任何测试，也没有启动/停止服务。正确性和性能收益尚未实机确认。
- SDK 在 `/tmp/a5-perf/static-queue-opt-sdk/` 构建，已将匹配版本的 `libmega.so`、`libbuildGraph.so`、`ascendmk_rt.cpython-311-aarch64-linux-gnu.so` 原子同步到 `build` 对应路径和 `output/lib/`，避免既有 RPATH 优先加载旧 build 库。备份及哈希清单：`/tmp/a5-perf/static-queue-opt-sdk/backup_20261015_174136/manifest.json`。libmega SHA256：`6f71a902930b67a94f4b1521f1c927e6e7da6bbc37bb6360e4663ec38cef4a1e`；buildGraph：`a93cdf7ef654ac0a73883d9282e5fdb91794dbe16925872dd7004454d4e7bfe1`；ascendmk_rt：`5b0f0d505364e90dbaacd5ff6e063b0c3f5025dbf17571ea8bf616c7d13dd0b2`。现有运行进程保留旧映射，重启才使用新库；三个库需要成套使用。本轮未改 AICPU manager、未重编独立算子、未改 SGLang 仓库、未提交。

当前仍只采三次同输入成本；跨上下文/路由校准与 profiling 异步落盘尚未实现，不把本次视为全部建议已完成或静态已反超动态。

## SGLang 自动 tune 接入（2026-10-15，后续测试已暂停）

最新源码调整：按用户要求，A5 的 `notifyDownstream` 和 `MK_ATOMIC_ADD_S32` 改为直接调用 `atomicAdd(__gm__ int32_t *, int32_t)`，去掉 A5 每个计数器的 `dcci` 和通知前后的原子模式切换；A3 分支保留现有实现。已随 `build_libmega` 完成 AIC/AIV 动静态入口编译；未全量重编译独立算子对象，也未实机验证。已有测试及性能记录使用此前的 `AscendC::AtomicAdd` 实现。

Profiling 目录统一：SGLang 新分支把默认根目录改为服务工作目录的 `mega_profile/`，每次生成可读时间 ID 的 `profile_<id>/`；`mk/device_<id>/worker_<pid>/raw/{aicore,aicpu,host}/` 放原始事件，`metadata/` 放捕获描述、算子名称及频率，`mk/trace/` 放自动转换结果，`sglang/` 放原生 profiler 输出，`merged/` 放可选合并 trace。SDK 支持 `MEGA_PROFILE_OUTPUT_DIR`，元数据 schema 2 用相对路径指向各类文件；新增 `mkDumpHostProfile` 供停止采集时 flush host 事件。SGLang 同时兼容旧 SDK：停止时只整理本次新增文件，不移动历史采集。工具的结构化及旧格式解析均保留。

本次只执行 Python/Bash 语法检查和 SDK 编译，没有启动服务或测试。新 `libmega.so` 已原子同步到 `output/lib/`，SHA256 `13452ac986d49320228a2807b92da413cda3ef5a4c7be1258508746d9dbf0ca7`；替换前备份 `/tmp/a5-perf/libmega-before-profile-layout-2394eb61f170.so`。运行中的用户服务没有停止，需使用新分支并重启后生效；自动转换及新目录尚未实机验证。

用户要求直接修改后，TARGET 与 MTP（含 fused draft）改用 `MegakernelRuntime._run_with_static_tuning()`。首次实际 forward 使用已准备的输入和固定 KV 写入地址执行校准，然后正常 replay；同一图在 Python/C++ 两层缓存校准结果，`selected=False` 也表示校准已完成。重建 Session 清除结果，失败不发布缓存，也不继续正常 replay。普通 `run()` 和 build-only/lazy prewarm 不增加额外执行；动态路径不触发 tune，不改变 fusion 配置。所有 TP rank 必须按相同图顺序执行。

服务按 `/mnt/share/x00464572/sglang_npu/run_mtp.sh` 参数在 0–7 卡、18333 端口启动，使用真实 78 层模型与 7 步 NEXTN。TARGET 和两类 DRAFT 共三个图的八个 rank 均完成 tune，共 24 条日志；后续请求未重复校准。TARGET 校准期间约 `21.76 → 20.80 ms`，两类 DRAFT 分别约 `2.26 → 2.22 ms`、`2.77 → 2.69 ms`。这些是 tune 内部对比，不是动静态服务性能对比。

`test_99.py` 保持用户原文件不变，临时副本 `/tmp/a5-perf/test_99_c1.py` 将并发改为 1，保留 8 个请求、100 token ID 输入、10 token 输出。静态三轮各 8/8 请求成功，日志 `/tmp/a5-perf/aisbench-static-c1-perf-{0,1,2}.log`；服务日志 `/tmp/a5-perf/sglang-static-c1-server.log`。运行脚本保留原 `SGLANG_SIMULATE_ACC_LEN=6.0`，请求成功不代表完整模型精度验收。动态并发 4 的首轮曾停滞，已清理；用户随后要求并发 1，动态单并发配对尚未执行。自动 tune 相关 CPU 生命周期测试 5 项以及已有调度、输出、MoE、completion 检查共 33 项通过。

Host profiling 单算子验证已通过：动态与静态各 2 次变更输入精度 replay、静态实际 warmup，以及每次 launch 的独立 host 文件导出；注意临时脚本仍打印旧的“20 replays”，实际循环次数为 2。正确 manager 产物 SHA256 为 `948454ad245b0e82ff4cbd6adce7fe8d338cd7e56a500f7e883801b040187267`，先前 `output` 中的旧库导致事件数量未回传，已同步并更新包。包修改前备份在 `/tmp/a5-perf/manager-package/`。

服务端 MK `/start_profile`、`prof_req.py`、`/stop_profile` 请求成功，但尚无 MK dump：发现 `runtimeProfileOptions()` 和 `host_prof_configure()` 将启动时 OFF 永久缓存。已改为逐 launch 刷新配置并完成 runtime 编译，日志 `/tmp/a5-perf/live-profile-build.log`；**该编译产物尚未同步到 `output/lib/libmega.so`，在线开关修复尚未运行验证**。SGLang 原生 profiling 的请求和停止采集完成，trace 输出在 `/tmp`。用户最新要求“先不要启动测试”：当前本次服务及测试进程均已结束，不再启动服务或新测试；后续恢复时先核对设备占用，完成在线 profiling 开关验证及动态单并发配对。

## 现场续测进展（2026-10-14 22:30）

已在本机 A5 device 0 继续开发，用户明确授权环境测试无需再次询问。远程 `mega_rebuild` 已 fetch，并将 `66a2d93f` 合入开发分支，合并提交 `e6b6805e`。以下实机结果更新此前“本地助手无法访问主机”的描述；单层已通过执行回归，完整 GLM 模型尚未验证。

- 发现静态下游计数递减问题：`st_atomic(-1, uint8_t*)` 实机把初值 1 变成 256；仅改为 `int32_t*` 仍得到异常值 `0x7fff7fff`。改用 C310 原生 `AscendC::AtomicAdd<int32_t>` 后，Vector 依赖链完成 warmup 和 20 次变更输入 replay，CPU 精度通过。日志 `/tmp/a5-single-op/native-atomic-static-session.log`。
- 静态 wrapper 的重复 inline 调用也有异常：1025 行 add_rms_norm、单 group、多 tile 曾在第二次调用附近失败；wrapper 先等待并传字面量空 `MkSyncCtx{}` 后，该用例普通执行、warmup、5 次 replay 精度通过。确切编译器/指令原因仍待定位。
- 单个 BF16 `matmulA5`、Cube→Vector 和 Vector→Cube 依赖链都通过普通执行 CPU 精度、34 次 warmup launch、5 次 replay。日志 `/tmp/a5-single-op/matmul-timeout.log`、`matmul-cube-vec.log`、`matmul-vec-cube.log`。这些是小形状验证，不代表 GLM 中的量化/MIX 算子已验证。
- CPU completion/static scheduling 当前 13 项测试通过；A3/A5 四种 runtime device object 可编译。A3 没有实机验证。
- 单层真实权重 GLM BS8、确定性 RoPE/KV fixture 仍在第一次 baseline warmup 失败。PID 1201018 的 Cube PC `static_entry + 0x42c/0x5d0/0x5e4`，匹配完全相同 `.text` 的 DWARF 定位到 `mk_sync.h:85/93/90` 等待循环。日志 `/tmp/a5-static-debug/glm1-native-recheck.log`。原始与加 `-g` 版本 `.text` SHA256 均为 `87b3ddcd6bdc6bc64d268afcdf8ed15c226e1f7a202f7326055d78fc53cdf252`。
- `/tmp/a5-glm-wait-probe` 的临时诊断运行首轮返回，未发现未归零计数；该版本有额外等待/日志，主动返回 100000 中止后续校准，不能算模型通过。无日志的简单等待改写 `/tmp/a5-inline-poll` 能完成两次 baseline，但在第一次 HBM sampling 失败（PID 1202029）。日志 `/tmp/a5-static-debug/glm1-inline-poll.log`。继续检查局部 `MkSyncCtx` 与间接调用之间的代码生成差异，所有试验变体留在 `/tmp`。
- 真实单层权重加载的 `n_dense` 越过已加载层数问题已修正；请求 fixture 的未初始化 KV/RoPE 张量已改为确定性数据。动态模式、完整模型和 Release 回归仍待完成。

最新正式修复：A5 静态 wrapper 直接从 GM 的 `CounterSyncInfo.myCounter[]` 轮询，不再构造带依赖指针的局部 `MkSyncCtx`；已有 inline 算子继续接收字面量空上下文。采样计时扣除 wrapper 等待时间。正式 Debug 构建在真实权重单层 BS1/2/4/8/16 中分别完成 34 次 warmup 和 3 次 replay（日志 `/tmp/a5-static-debug/glm1-production-bs.log`）。该入口只报告执行与 shape，尚无模型级数值参考，不能据此宣称模型精度通过。

4 层数值检查运行在权重加载时 OOM（日志 `/tmp/a5-static-debug/glm4-static-checked.log`）。此时另一个 TP8 SGLang 服务 PID 1201799、worker PID 1202309～1202316 占用全部 8 张卡，每卡约 81.5 GB；没有终止服务或重置设备。空闲后需继续 4 层、多 BS、输出有限值及静态/动态输出对照。当前四种 A3 runtime device object 可编译，26 项 CPU 回归通过。独立 Release runtime 已在 `/tmp/a5-release-build` 编译成功，尚未执行 Release 设备回归。

环境注册的 AICPU manager 包已备份至 `/tmp/a5-static-debug/manager-package/`，并用当前编译产物更新 CANN compat/opp 两处包；注册配置、安全配置未改。用户原有 `set_env.sh` 修改和未跟踪资料均保留。

## 续测进展（2026-10-15）

- 已提交 runtime 修复 `63ae4103`。GitCode HTTPS 推送缺凭据，SSH 主机 DNS 解析失败，未推送。
- 设备曾空闲，真实权重 4 层（前三层 dense、第四层 MoE）、BS1/2/4/8/16 都完成实际 warmup 和 3 次 replay，最终 logits 均为有限值。Debug 日志 `/tmp/a5-static-debug/glm4-static-checked-retry.log`；独立动态进程在同一 fixture 下全部通过 `rtol=0.02, atol=0.05` 静态 logits 对照，日志 `glm4-dynamic-checked.log`。这是调度模式对照，不是完整模型的框架精度验收。
- 正式构建已切回 Release，并更新 runtime/builder Python 产物。Release 4 层上述多 BS 静态执行及有限值通过，日志 `glm4-release-static.log`；Release 动态 logits 对照全部通过，日志 `glm4-release-dynamic.log`。早期 `LD_PRELOAD` 混用 Debug/Release 库曾在退出时报 double free，统一正式 Release 构建后普通加载正常退出，日志 `/tmp/a5-single-op/static-dynamic-release-unified.log`。
- Release C++ smoke 8 个场景、共 160 次变更输入 replay 通过，覆盖单 group 长队列、Cube→Vector、轮转/加权、换流及地址/版本缓存更新，并与动态输出逐元素对照。日志 `/tmp/a5-static-debug/cpp-static-smoke-release.log`。Python static/dynamic 各 20 次精度 replay、真实 static warmup、重建及缓存限制也通过。
- 独立 TP2 `all_reduce` 和 `all_gather` 都通过 CPU 参考、warmup、5 次变更输入 replay，日志目录 `/tmp/a5-static-debug/collective-reduce-static/`、`collective-gather-static/`。
- 4 层 TP2 静态模式首次 warmup 超时，图中启用了 `all_reduce + add_rms_norm (+ dynamic_mx_quant)` fusion。发现生成器仍有旧 `st_atomic` scoreboard 操作，工作树已改为 typed `MK_ATOMIC_ADD_S32`；poll 已改为 GM bypass。两卡 `all_reduce→norm` 融合小图仍在普通执行超时（PID 1347593/1365027），不能将该 fusion 修复判为通过。PID 1347593 的 PC `fused_impl + 0x254` 由 `.text` 哈希一致的 DWARF 定位到旧 wrapper 的 scoreboard 等待 `dcci` 行。准备 `/tmp/a5-fused-notify-probe` 只运行 producer 并读回 scoreboard，但有效读回尚未获得。
- 当前另一个 TP8 SGLang 服务 PID 1365786 / workers 1366117～1366125 占用全部设备，每卡约 72.6 GB。本次通知探针遇到 HCCL port 16666 冲突，已结束我方测试进程，未终止服务。恢复空闲后继续；勿将端口冲突算作 scoreboard 诊断结果。
- 用户询问静态调度是否关闭 fusion：目前没有，`glm5_2.py` 显式 `enable_static_fusion=True`。关闭 fusion 的独立对照脚本已准备在 `/tmp/a5-static-debug/run_tp_nofusion.sh`，保留生产默认配置。命令参数同 `run_tp_checked.sh`：层数、BS 列表、模式、设备列表、日志目录名。
- 工作树额外改动：fusion 的字面量空上下文调用、`mk_sync.h` 内容纳入 fusion cache 签名、正式测试入口输出保存/参考比对选项、scoreboard 1000 epoch 的 CPU 回归。27 项 CPU 回归通过，新的 fusion 改动仍待实机验证；未替换为绕过 fusion 的验收目标。

正式入口新增 `--check-output`、`--output-dir DIR`、`--reference-dir DIR`，文件名为 `layersN-bsB-rankR.pt`，验证在计时循环外进行。相同 fixture 下先静态保存输出，再动态读参考；不要把不同层数、TP、checkpoint 或请求状态的输出当作同一参考。

以上“保留生产 fusion 配置”的记录是历史状态，已由下面的用户新要求取代。

## 配置收敛与静态 TP2 验证（2026-10-15）

- 仅保留 `dynamic|static`，环境变量仍在入口读取一次。`dynamic` 使用 AICPU 动态调度并默认开启跨算子静态 fusion；`static` 使用 CSR 静态调度、关闭跨算子 fusion 和 SkipInactive。Target/MTP 不再硬编码 fusion，Python runtime 不再提供独立 `enable_static_fusion` 参数。底层 Session 同样禁止静态调度与 fusion 同时启用。用户明确取消了讨论过的 `static_fusion` 第三种配置。
- 最初独立关闭 fusion 的 Release TP2、4 层、BS1/2/4/8/16 全部完成 warmup、3 次 replay 和有限值验证，两 rank 正常退出。日志 `glm4-release-tp2-nofusion/`；动态无 fusion 同 fixture 的 logits 对照全部通过，日志 `glm4-release-tp2-nofusion-dynamic/`。这两个临时 nofusion 脚本仍传旧 Python 参数，现在不可重新使用。
- 生产配置接通后，无 monkeypatch 的静态 TP2 同范围再次通过，日志 `/tmp/a5-static-debug/glm4-three-mode-static/`（目录名仅为历史测试标签）。当时的 dynamic 无 fusion 对照也通过，日志 `glm4-three-mode-dynamic/`；该结果不能代表当前默认开启 fusion 的 dynamic。
- 融合 producer 探针有效读回：两 rank 的 rowPtr 均为零，scoreboard 为 `[0,0,64]`，日志 `collective-three-mode-notify-probe/`。发现 `GraphBuilder::buildOpGraph()` 节点压缩丢失 `tensorInitData`；LaunchPlan 的复制、移动、跨 callback 类型转换及 typed planner 转换也遗漏此字段。试验修复通过 host 所有权/缓存测试、单卡融合 norm 链 20 次 CPU 精度、TP2 `all_reduce→norm` 5 次 CPU 精度及 4 层 TP2 五种 BS 的动态/静态 logits 对照，日志 `collective-dynamic-fusion-init-fixed/`、`glm4-release-tp2-dynamic-fusion-fixed/`。这些试验不代表恢复原实现后的动态验收。
- 用户要求审查 fusion 修改必要性后，已恢复原 `kernel_fusion.cpp`、`static_fusion_cache.cpp`、GraphBuilder 和 LaunchPlan 的实现，撤回试验专用集成测试改动。本次静态无 fusion 路径不依赖这些修改；原动态融合路径保持。初始化问题仅在使用 scoreboard 的融合形状上相关，lane-local pipeline 不读取这些依赖缓冲区。候选修复单独保存为 `/tmp/a5-static-debug/fusion-init-fix.patch`，生成器试验备份为 `kernel_fusion.cpp.trials` / `static_fusion_cache.cpp.trials`，均不纳入本次提交。
- 当前 28 项 Python CPU 回归通过。Release 重编译完成；user 原有 `set_env.sh` 和未跟踪资料保持不动。

## 完整静态 GLM 验证（2026-10-15）

真实 checkpoint `/mnt/share/weights/GLM-5.2-W4A8C8-A5-0731/`，完整 78 层 TP8，设备 0～7，BS1/2/4/8/16。每个 batch 的静态图实际完成 HBM warmup 和 3 次 replay，八个 rank 的最终 logits 都是有限值；父进程返回 `[0,0,0,0,0,0,0,0]`。日志目录 `/tmp/a5-static-debug/glm78-release-tp8-static-nofusion/`，输出参考目录 `tp8-static-outputs/`。确定性 fixture 使用 identity RoPE 与零 KV prefix，不能替代完整框架精度验收。

rank 0 两次稳态 replay 的平均耗时依次为 14.76 / 16.42 / 17.43 / 19.69 / 24.31 ms；样本仅 2 次，不作为稳定性能统计或动态收益结论。

完整动态 TP8 对照期间，另一个 SGLang TP8 服务（PID 63386 / workers 66743～66750）和 device 0 的 grouped-matmul-fusion 测试 PID 1016625 新启动。rank 0 权重加载停滞、其他 rank 等待通信；已终止我方 PID 1016779～1016786 并确认退出，未终止外部任务。这次运行未完成，不作为 fusion 回归失败证据。

恢复原融合实现后，4 层真实权重动态 TP1、BS1/2/4/8/16、每 BS 3 次 replay 与既有静态 logits 对照全部通过，进程正常退出。日志 `/tmp/a5-static-debug/glm4-dynamic-original-fusion.log`。未将试验融合生成器的结果当作最终代码验证。

追加 C++ smoke 时另一个 TP8 SGLang 服务已新启动（workers 84034～84041，每卡约 68.9 GB、利用率 100%）。本次附加运行仅输出算子注册记录，120 秒超时退出，没有获得用例 PASS；日志 `/tmp/a5-static-debug/cpp-static-final-mode.log`。不将其算作新增验证通过，也不据此推断代码故障；前述空闲设备上 Release 160 次回归的通过记录保留。

## MTP 验证边界（2026-10-15）

设备 4、TP1、BS1、3 个 speculative steps，使用同一 checkpoint 的真实 NextN layer 78 和共享 embedding。临时驱动 `/tmp/a5-static-debug/test_mtp_real.py` 仅读取 layer 78，临时重编号为 layer 0 复用生产 MoE/NZ 权重转换，再恢复 checkpoint 名称；`Glm52MTPMegaKernel` 严格绑定 39/39 权重，未使用未初始化 synthetic 参数。TP1 测试 embedding 复用已加载的真实权重地址。

静态图 133 个算子，完成实际 HBM warmup（3 个采样，保留基线）及 3 次 replay；final hidden states 和 3 步 logits 都是有限值，token IDs 在词表范围内，进程正常退出。日志 `/tmp/a5-static-debug/mtp-real-static-tp1.log`。fixture 为固定 target hidden states、identity RoPE 和零 KV prefix；只验证执行及有限值，未与完整框架参考比较，也未验证多卡 MTP 或 SGLang 服务路径。正式 MTP forward 未增加自动 warmup，临时驱动显式调用已有图校准接口。

后续若需要，分别开展完整模型框架精度、多卡 MTP 和正式服务验收；不要把执行通过扩写为这些范围都已通过。补充推送需要可用的 GitCode 凭据/网络。

## 分支与环境

- 仓库：`git@gitcode.com:xupengpeng1/megakernel.git`。
- 开发分支：`codex/a3-static-scheduling`。继续在此分支提交、推送；不直接提交到 `mega_rebuild`。
- 基线：`2ea0ffee`，包含新合入的 graph cache。
- `baf1b800`：A3 静态调度、HBM warmup、接口/配置收敛、AICore 公共执行函数拆分。
- `bfbc35ea`：A5 GLM5.2 target/MTP 模式适配、MIX 映射、频率换算和测试入口。
- `14ee78d5`：CANN HCC AICPU 工具链适配，见 [aicpu_toolchain.md](aicpu_toolchain.md)。保留此改动。
- `dfbf345e`：Debug 算子加载地址日志，为本交接之前的最新代码提交。
- 用户故障环境仓库路径：`/mnt/share/x00464572/megakernel`。
- Python：`/usr/local/python3.11.10`；测试入口 `examples/models/glm_5_2/test_forward.py`。
- 最近失败运行使用 device 0 / rank 0；实际 BS、层数、TP、权重参数的完整命令尚未收到，接手后从现场命令/日志确认。
- 测试驱动默认权重目录为 `/mnt/share/weights/GLM-5.2-W4A8C8-A5-0731/`，支持 `--model-path`；该默认值不是用户已确认的本次权重路径。
- README 曾记录 A5 地址 `141.61.33.153`、容器 `glm5.1-xp`，本次故障容器未确认。接手者既然已在现场，应检查实际环境，不按旧记录猜测。
- A3 验证环境是另一台机器 `192.168.45.21` / `xp_mk` / `/home/x00464572/megakernel`。不要把它与本次 A5 故障环境混用。

用户已授权服务器开发操作，不需要对常规检查、编译和修复反复询问。使用用户指定或确认空闲的设备，按现场流程恢复发生故障的设备，不中断其他服务。

## 已知故障证据

调用链：

```text
examples/models/glm_5_2/test_forward.py:183
  tuning = graph._warmup_static()
python/blockrt/runtime/__init__.py:348
  self._session._warmup_static(self._get_current_stream())
RuntimeError: Static warmup launch failed: 507015
```

图已构建并进入 ModelCache，出现过 `key hash=9801713344628305717`。尚未区分失败发生在 baseline settle、HBM sampling 还是候选验证阶段。`barrier(): using the device under current context` 是警告，不足以解释非法 GM 地址。

### PID 784960：收到部分设备日志

文件：`/root/ascend/log/debug/plog/plog-784960_20261014073322427.log`。
时间：`2026-10-14 07:33:22`，stream 60、task_sn 95、task_id/pos 88。

| 核/类型 | entry PC (`pc start`) | 故障 PC (`current`) | 设备描述 |
| --- | --- | --- | --- |
| AIC core 0～8（已贴部分） | `0x120475232000` | `0x120471848560` | errcode 0，timeout or trap，subErrType 0x4 |
| AIV core 7 | `0x120475233730` | `0x12047185f40c` | **errcode 264：The address for scalar to access GM is invalid** |
| AIV core 8～11 | `0x120475233730` | `0x12047182180c` | errcode 0，timeout or trap，subErrType 0x4 |

`para base` 为 `0x12004de06eb8`。日志还出现 `hardware local error`、errorCode `0x701002d`。

目前最具体的证据是 AIV 标量访问 GM 非法；Cube 超时可能是伴随结果，但先后关系和非法指针来源都未确定。不能仅凭这些寄存器值断言硬件损坏、notify 竞争或某个算子死锁。

### PID 836244：原始 Python traceback

时间：`2026-10-14 17:17:26`。报 507015，退出时 HCCL process-group shutdown 再次 synchronize 失败。用户粘贴的 Cube PC 与上表相同，未收到该 PID 的完整新 plog。不要把不同 PID 的地址当作同一次运行的完整映射。

### PID 870700：增加地址日志后再次失败

时间：`2026-10-14 17:41:52`，仍在 `_warmup_static()` 返回 507015。
用户目前只贴出以下一条加载记录：

```text
[mega_op_address]
kernel=add_rms_norm
object=/mnt/share/x00464572/megakernel/output/examples/operators/add_rms_norm/add_rms_norm.o
entry=0x120475221d24
impl=0x120475200000
vector=(nil)
```

**这是加载记录，不是执行记录；最后加载的算子不等于出错算子。** `vector=(nil)` 对单独 VEC/CUBE 算子正常，仅 MIX 记录额外 Vector 实现地址。

仍缺 PID 870700 的 `current:` / `errcode:` 及同次运行全部 `[mega_op_address]`。旧 PID 的 PC 不能直接配新 PID 的加载地址。

## 代码结构与约束

| 文件 | 职责/检查重点 |
| --- | --- |
| `python/blockrt/scheduling.py` | 入口一次性读取 `SCHEDULING_MODE`；`moe_callback_options()` 为 target/MTP 提供统一回调策略 |
| `python/blockrt/models/glm_5_2/glm5_2.py` | target capture、ModelCache、graph-bound outputs、prewarm |
| `python/blockrt/models/glm_5_2/modules/glm5_2_mtp_graph.py` | MTP capture/replay；静态模式已关闭 SkipInactive callback |
| `python/blockrt/runtime/__init__.py` | SessionDesc、设备核数查询、`_warmup_static()`；独立 MoE 静态图保持 callback-free |
| `blade/builder/src/launch_plan/session.cpp` | 静态建图/资源生命周期、warmup 调用、Session run |
| `blade/builder/include/launch_plan/static_schedule.h` | 拓扑编排、轮转/加权、满宽 MIX 的 tileId→物理 group 映射 |
| `blade/builder/include/launch_plan/static_notify.h` | 私有 sync 上传镜像的通知合并、counter 初始化重写 |
| `blade/builder/include/launch_plan/static_tuning.h` | 2 次 settle、3 次 HBM sample、两轮交替策略验证；每策略每轮 6 次 trial，收益大于 1% 才采用 |
| `blade/runtime/core/megakernel.cpp` | `prepareStaticState`、地址解析与重定位、静态缓存/launch；`get_op_addr` 的 Debug 地址日志 |
| `blade/runtime/core/static_aicore.cpp` | 固定 CSR 队列遍历，静态入口无 AICPU handshake |
| `blade/runtime/core/aicore.cpp` | 原动态 ring/AICPU transport |
| `blade/runtime/core/aicore_task.h` | 共用任务解码、wait、AscendC/Triton 调用 ABI、通知和采样 |
| `blade/runtime/include/mk_sync.h` | A5 bypass GM 轮询；static 的 `lastCondPtr` / `condAddr` 为 null，不通知 AICPU |
| `blade/runtime/include/static_profile.h` | A3 50 MHz / A5 1000 MHz，compact HBM sample 与原始泳道导出 |

开发约束：

- 对外只新增 `SCHEDULING_MODE=dynamic|static`，默认 dynamic；环境变量在入口读一次，后续使用保存的值。
- 对外静态 launch 只保留 `aclrtLaunchMegaStatic`；revision/sample/release 由 `detail/static_runtime.h` 内部桥接管理。
- 保持原图生成和记分板设计，改动简洁、复用公共执行函数，保留动态模式。
- A5 静态路径不获取/设置 A3 FFTS 地址，沿用 A5 regbase Triton 和 AscendC ABI。
- 满宽 MIX（totalTiles==blockDim）始终按 tileId 固定物理组，两个 AIV 配对；不同调度策略不得改变该所有权。
- Graph prewarm 的 `warm_run=True` 校准静态图，缓存命中复用结果；build-only/lazy prewarm 不执行。MTP 尚无专门 staging/prewarm，普通 MTP forward 不自动额外校准。
- 正常运行不打开 profiling；HBM warmup 不生成泳道文件。
- 正式测试集中在现有 tests；临时排查脚本保存在环境开发目录，不大量新增调试测试文件。
- `.workbuddy/`、`gcc编译.rtfd/`、`output_code.py` 是用户已有文件，保持不动。

## 接手后优先做什么

1. 确认实际 commit、CANN/torch_npu/Triton 版本、设备核数、真实启动命令、进程 PID，以及 Python 实际加载的 `ascendmk_rt` / `libmega.so` 路径。保留首个失败现场，区分新故障与旧设备故障记录。
2. 获取 PID 870700 或一次新复现的全部算子加载地址与首个 AIV 264 故障 PC，映射到确切 object/function/instruction。Release 或仅 Python 栈不能完成该定位。
3. 查非法标量 GM 访问具体使用哪个指针：IOS、tiling、sync counter、operator workspace、KV/block-table/index 数据，或 device function 参数。确定来源后再改对应层。
4. 若最小用例仍失败，按阶段拆分：静态 VEC 小图 → CUBE/VEC 小图 → GLM 1 层 → GLM 4 层。默认前三层 dense，4 层覆盖第一个 MoE。先 TP1，再多卡，MTP 后续单独验证。
5. 给 warmup 阶段增加必要的 Debug 标记，确认错误是否已发生在第一次普通 baseline launch。对照普通静态 launch 和动态 launch；验收包含实际 warmup 成功，不能只绕过失败调用。

以下仅是排查候选，不是已确认根因：

- `TaskEle` 的参数/依赖地址重定位、context offset、GM 读取，以及 A5 分别编译的 inline `MkSyncCtx` / Triton descriptor ABI。
- MIX 三 lane 是否取到同一 tile，physical group/subblock 与算子内部 `GetBlockIdx()`、workspace 布局及 CrossCore flags 是否一致。
- 通知合并后的 counter 初值和 depCount 是否与执行 lane 数一致；原始依赖和 queue 顺序是否能安全完成。
- 输入/中间索引初始化。当前测试驱动的若干 KV/rope/index 缓冲区使用 `torch.empty`，`--weights synthetic` 也使用未初始化参数。必要时构造确定且合法的测试数据，避免把 NaN/非法索引诱发的失败归因于调度。真实权重本身不保证所有请求缓冲区已初始化。

## 最小操作命令

仓库根目录中先 `git status` 确认现场改动，按需 fetch/切换已有开发分支，不覆盖未提交工作。

### 地址日志与 PID 对齐

如已经完成 A5 完整编译，只构建 Debug runtime 即可；新 HCC 工具链尚未采用时按 [aicpu_toolchain.md](aicpu_toolchain.md) 先做必要的 clean build。

```bash
source set_env.sh
export PYTHONPATH="$PWD/python:$PWD/output/lib:${PYTHONPATH:-}"
ENABLE_PLATFORM_A5=ON ENABLE_PLATFORM_A3=OFF ENABLE_PRE_DISPATCH=ON \
  cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug -DAICORE_ARCH:STRING=c310
cmake --build build --target build_libmega -j8
cp build/blade/runtime/libmega.so output/lib/libmega.so
```

使用现场已确认的原测试命令，把 stdout/stderr 保存到 `a5-static-debug.log`。发生 fault 的设备按现场流程恢复后再复现，防止后续 run 被已有故障状态干扰。

```bash
grep '\[mega_op_address\]' a5-static-debug.log
# 870700 仅为已知 PID；新复现时替换为实际 PID。
grep -h -E 'current:|The extend info|kernel_name' \
  /root/ascend/log/debug/plog/*870700* | head -80
```

定位到候选 object 后，在同一版本 binary 上执行：

```bash
nm -n -C /absolute/path/to/operator.o
"$ASCEND_TOOLKIT_HOME/tools/bisheng_compiler/bin/llvm-objdump" --version
```

确认现场可用的 CCEC 反汇编工具后反汇编 object 的相关函数；该工具路径需以安装包实际内容为准。地址日志的 `entry` 是注册 global symbol 的设备地址，不是 ELF image base；结合该 global symbol 的 ELF 地址换算：`ELF_PC = fault_PC - registered_entry + ELF_entry_symbol`。MIX 解析当前使用 `kernelName_mix_aic` 基准，详见 `get_addr_offset()`；结合具体 ELF symbol/section 和注册行为核实换算，不把 PC 简单减去 impl 后当作整个 ELF 地址。

### 设备与 CPU 回归

```bash
# 同时跑动静态对照，需先按原流程安装可用的 AICPU manager/callback。
DEVICE_ID=0 bash tests/integration/run_static.sh A5

python3 -m unittest discover -s tests/unit -p test_static_scheduling.py
python3 -m unittest discover -s tests/unit -p test_moe_session_contract.py
python3 -m unittest discover -s tests/unit -p test_retained_output_contract.py
python3 -m unittest discover -s tests/unit -p test_runtime_completion_protocol.py
c++ -std=c++17 -Iblade/builder/include -Iblade/runtime/include \
  tests/unit/test_static_schedule.cpp -o /tmp/test_static_schedule
/tmp/test_static_schedule
```

GLM 最小目标测试示例（不是用户已确认的原命令，按实际卡号/权重替换）：

```bash
SCHEDULING_MODE=static python3 examples/models/glm_5_2/test_forward.py \
  --device_id 0 --tp_size 1 --num_layers 1 --batch-size 8 --iterations 2 \
  --weights real --model-path /mnt/share/weights/GLM-5.2-W4A8C8-A5-0731 \
  2>&1 | tee a5-static-debug.log
```

随后对照独立 dynamic 进程，再测试 4 层、BS1/2/4/8/16、重复运行/图缓存和 warmup。MTP、完整 78 层及 SHMEM TP 多卡需要各自记录，不能以单层结果代替。

## 已完成验证与验收边界

- A3 开发容器 CANN 9.1：A5 C310 动态/静态 AIC/AIV 编译，设备 ELF embedding、host runtime 编译/链接通过；A3 static AIC/AIV 编译通过。
- A5 C++ smoke fixture 语法编译、地址日志的 A5 host Debug 编译通过。尚未证明 A5 实机小图通过。
- CPU：模式/缓存/target-MTP capture/clock 11 项，MoE Session 5 项，retained output 8 项，完成协议 1 项通过；host scheduler 的 32/36 核满宽 MIX 乱序节点配对通过。
- HCC 工具链改动另有 A3 实机回归，详见对应文档，不等于本次 A5 GLM 成功。
- 本次 A5 GLM 静态 warmup 已有实机失败证据；精度、性能、MTP、多卡尚待验收。原 Qwen 动态严格重复精度漂移是既有问题，当前先定位 A5 执行故障。

完成后交付：明确的根因（object/function/指令及坏指针来源）、最小修复、同场景修复前后记录、上述必要回归、实际完成与仍未完成的硬件验证范围，以及开发分支远端提交。定位完成恢复 Release runtime；参考 [a5_glm52_static_schedule.md](a5_glm52_static_schedule.md) 测性能与泳道。
