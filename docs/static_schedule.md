# A3/A5 动态与静态调度设计

本文描述当前实现、使用约定和回归覆盖。逐轮性能报告、原始 CSV、现场日志及交接记录保存在本地，不作为设计文档维护。

## 模式与边界

启动进程前通过 `set_env.sh` 配置 `SCHEDULING_MODE`，BlockRT 入口只读取一次；修改后需要重启进程。GLM target 与 MTP 共用同一策略。

| 配置 | 调度方式 | 跨算子 fusion | MoE callback |
| --- | --- | --- | --- |
| `dynamic`（默认） | AICPU 按依赖就绪情况派发 | 开启 | 保留 SkipInactive |
| `static` | Host 预先编排每核固定队列 | 关闭 | 禁用，使用固定 tile 上界 |

不提供 `static_fusion` 模式。这里的 fusion 指构图时的跨算子融合，算子内部已有的融合实现仍正常使用。底层 `SessionDesc.staticScheduling` 同样约束两条调度路径互斥。

静态路径支持 A3/A5，要求 tile 集合与参数固定、启动 group 数不超过硬件常驻能力，配对比例为 1 AIC : 2 AIV。静态构图拒绝依赖 `opPrepare`、`tileReady`、SkipInactive 或语义性自定义 callback 的执行方式。MoE 空专家在算子内部处理，仍必须完成固定 tile 的下游通知。

## Host 编排与同步精简

静态编排复用原 TileGraph 和 CounterSyncInfo，从确定性拓扑序生成每个物理 lane 的 CSR 队列。虚拟节点仅传递依赖，不进入执行队列。

| Tile 类型 | 队列归属 | 编排约束 |
| --- | --- | --- |
| CUBE | 一个 AIC lane | 同 lane 顺序执行 |
| VEC | 一个 AIV lane | 同 lane 顺序执行 |
| MIX | 同 group 的一个 AIC 和两个 AIV | 三个队列共同包含该 tile |

基础方案使用轮转分配；有耗时数据时支持 `critical_path`、`earliest_ready`、`gap_fill` 和 `earliest_ready_gap_fill`。满宽 MIX 固定到对应物理 group，填空策略不跨越已建立的 MIX 栅栏。相同输入与成本产生相同队列。构图校验环、tile 完整覆盖、类型、lane 边界及成本的有限正值。

确定队列后按以下顺序精简同步。每一步都校验当前图的贡献者和计数，保留 MIX 的实际 lane 贡献及重复通知次数。

1. **通知合并**：同 lane 对同一 counter 的多个贡献可移到最后一个贡献者，初始计数同步减少。
2. **等价 counter 合并**：仅当生产者多重集合完全一致时合并，重写等待与通知；贡献数量相同不足以证明等价。
3. **重复等待删除**：同 lane 已观察过归零的 counter 不再检查；MIX 必须在全部参与 lane 都已覆盖该等待时才删除。
4. **完成证明精简**：依据同 lane 已完成任务或此前完整等待，证明生产者已完成后删除依赖。单个 MIX lane 的完成不能代表整个 MIX 完成。删除所有读者后，移除不再需要的通知。
5. **物理布局**：将最终引用的 counter 映射为设备槽位，保留被等待的零值 counter。

实现位于 `blade/builder/include/launch_plan/static_{schedule,notify,counter,wait,completion,counter_layout}.h`；共同的同步校验放在 `static_sync.h`。这些变换只作用于静态图的工作副本。

## 设备执行与内存布局

动态入口 `aicore.cpp` 与静态入口 `static_aicore.cpp` 共用 `aicore_task.h` 的 `ExecuteTile` / `PublishTile`，保持算子调用 ABI、launchMeta 解码和 inlineSync 协议一致。静态入口不启动 AICPU 调度器，不需要动态 ring 握手或 callback。

静态任务按 lane 连续物化，MIX 描述分别放入各参与 lane 的区间。同步元数据和 counter 保持共享。A5 在入口读取上下文前刷新数据缓存，队列内省去逐任务 dcci，并在本 lane 范围内预取下一描述；A3 保留逐任务刷新。

A5 静态等待在调用算子前检查 GM counter，并传递空 `MkSyncCtx`，规避 C310 私有指针跨调用的问题。动态路径保留原算子内等待和 fusion。A5 通知使用带类型的 `atomicAdd(int32_t*)`；A3 保留有符号 `st_atomic` 和原缓存维护流程。

A5 静态 counter 在同步精简后紧凑编号，每项独占 64 B cache line。它消除不同 counter 之间的伪共享；同一 counter 的多个生产者仍访问同一槽位。不能通过简单的每核复制替代共享完成语义。动态 `COUNTER_INTERVAL=4` 和 A3 原布局保持。

每次重放从独立 reset 源恢复连续 counter 前缀，通知列表位于该范围之后。逻辑 counter 与物理槽位分离，通知偏移和等待偏移使用同一映射；零活跃项仍保留一条零值 cache line。

## 图缓存、流依赖与资源生命周期

对外静态 C 接口为 `aclrtLaunchMegaStatic`；Session 通过内部 bridge 管理版本、采样和释放。

- 设备资源按 ACL context 与 graph ID 隔离。非零 ID 在所属 context 内必须唯一；零 ID 每次重新准备。
- 公开调用使用内容比较检测 op、IO 地址、tiling、callback blob 和队列变化。内部版本缓存由图所有者保证版本与内容一致，避免稳态扫描整图。
- Session build 后的图在当前版本内视为不可变；重建先释放旧状态，再生成新版本。强制刷新和 profiling 配置变化会重新准备相关资源。
- 首次上传与准备需要同步；关闭 profiling 的普通重放异步执行。同图跨 stream 复用通过 event 串行化，防止 reset、队列更新和前次执行重叠。
- 图所有者在原 ACL context 仍有效时销毁 Session；释放等待该图执行完成。

动态图额外使用 `inputReadyEv`：caller stream 在原生生产者之后记录事件，私有 AICore stream 等待它再启动 MK。AICPU 同样排在 caller 的上游工作之后，避免 MK 提前占核等待 AICPU，而 AICPU 又等待需要这些核的原生生产者。原有完成事件负责后续消费者依赖；相同 stream 可跳过额外等待，正常路径不增加 host 同步。

模型缓存按运行时形状复用图及其调优结果。batch 优先使用显式值，否则读取 `q_seq_len.numel()`；输入 token 数、序列长度、block 数和 mask 类型参与区分。清理或淘汰图时同步清理输出及预热附属状态。输入地址必须满足图所有者的绑定约定；不能仅凭形状一致就改变捕获的张量地址。

## 静态调优

构图只生成轮转基线，不执行输入。GLM target/MTP 在第一次带真实输入的 forward 调用 `_run_with_static_tuning()`；普通 `run()` 不自动调优。显式预热也要求有效输入、KV cache 和完整 TP 参与者，不能用仅供构图的占位数据替代。

调优由 Session 缓存一次，流程如下：

1. 基线预热 2 次，以紧凑 HBM 记录采样 3 次；每次采样先对 MIX 取参与 lane 的最大值，再逐 tile 取三次中位数。成本包括 dispatch、kernel、notify，排除依赖 wait，虚拟节点成本为零。
2. 比较轮转基线及四种加权候选。执行两轮，第二轮倒序；每候选每轮预热 1 次并计时 6 次。即使某 rank 上候选队列重复，也保持相同候选数量与执行顺序。
3. TP 的每次计时通过 host Store 汇总各 rank 最大耗时，汇总发生在计时区间外，保证共同选择一个策略。SHMEM world 与 distributed world/rank 必须匹配；不匹配时明确失败。
4. 按端到端样本中位数选优；相对基线提升超过 1% 才接受，最后重放所选队列。默认总计 76 次执行。

调优不要求开启完整 profiling，也不依赖外部耗时文件。Store 按图、尝试次数和 trial 隔离；所有 TP rank 必须以一致顺序进入同图调优。缓存命中不再采样，build 或图缓存失效后重新调优；失败时不发布成功缓存。

## Profiling

动静态共用 host 导出器。`ENABLE_PROFILE` 控制采集，`ENABLE_PROFILE_AICORE` 控制 AICore 事件，`PROFILE_FILTER_LEVEL=0..5` 控制 AICPU 细节。动态 AICPU 回传事件缓冲，由 host 写文件；静态没有 AICPU 调度事件。profiling launch 会同步并导出，关闭后恢复普通异步路径。

SDK 默认根目录为 `mega_profile/`，可用 `MEGA_PROFILE_OUTPUT_DIR` 指定。每个 `device_<id>/worker_<pid>/` 下区分 `raw/aicore`、`raw/aicpu`、`raw/host` 和 `metadata`；捕获文件带模式、图和时间戳，算子名取自该次捕获的实际顺序，兼容 fusion 后的 opId。

配套 SGLang 在 `profile_<时间戳>/` 下分离 `mk/`、`sglang/` 和可选 `merged/`；停止采集自动生成 `mk/trace/*.trace.json.gz`。`metadata/profile_*.json` 是描述文件。自动转换要求 SGLang profiling manager 与 SDK 配套更新。独立 SDK 转换和接口用法见 [profiling 工具说明](../tools/profile/README.md)。

可视化保留 `dispatch`、`wait`、`kernel tile=<id>`、`notify`，原始阶段标记和 tile ID 同时保存在事件参数。相同 op 的阶段分配相同 `cname`，显示效果取决于查看器是否支持；lane 使用数字排序。原始 7/8 字段格式均兼容，A3/A5 AICore 时钟分别为 50/1000 MHz，host/AICPU 时间为纳秒。

分析时同时检查完整图窗口和关闭 profiling 的端到端性能。各核时长之和不是墙钟时延；dispatch 区间缩短也不能直接视为等量加速，入口缓存维护、通信快慢卡和采集同步都可能影响比较。

## 构建与工具链

```bash
source set_env.sh
bash build.sh -c -p A5   # A3 使用 -p A3
```

Host builder、binding 和 `libmega.so` 使用 CMake 选择的 `CMAKE_CXX_COMPILER`。设备 AICPU manager 与 callback 统一使用 `${ASCEND_TOOLKIT_HOME}/tools/hcc/bin/aarch64-target-linux-gnu-g++` 及其配套 headers、运行库和 sysroot；不能仅更换为 host GCC。`AICPU_MANAGER_GXX` CMake 选项可指定兼容设备编译器，配置时校验 AArch64 目标。

AICPU 使用 `-march=armv8-a+nolse`，仅在支持时追加 `-mno-outline-atomics`。从旧工具链升级需要清理旧 CMake cache 和 callback 产物。部署同步更新 `libmega.so`、builder/binding、AICPU manager 和 callback，并重启使用旧库的服务；manager 与 host 的 profiling 缓冲协议需要匹配。注册流程沿用项目的 `install.sh`。

## 必要回归与验证入口

| 范围 | 保留入口 | 验证目标 |
| --- | --- | --- |
| 编排 | `tests/unit/test_static_schedule.cpp` | 拓扑、虚拟节点、MIX 配对、候选顺序、非法图 |
| 同步 | `tests/unit/test_static_{notify,counter,wait,completion,counter_layout}.cpp` | 通知贡献、等价证明、全 lane 等待、合法交错、重放 reset 与物理布局 |
| Python 策略与生命周期 | `test_static_scheduling.py`、`test_static_tuning_replay.py`、`test_static_tuning_coordination.py`（均在 `tests/unit/`） | 启动配置、形状缓存、首次调优、失败和重建、TP 共同评分 |
| Runtime 与 profiling | `tests/unit/test_runtime_completion_protocol.py`、`tests/unit/test_host_profile.py` | 完成协议、原子操作类型、ABI、时间单位与命名 |
| 静态集成 | `tests/integration/run_static.sh A3\|A5` | C++ 链式执行、IO 重绑、跨 stream、Python Session 动静态精度和调优缓存 |
| 已修问题 | `tests/integration/test_moe_finalize_rounding.py`、`tests/integration/test_runtime_stream_handoff.py` | A3 BF16 舍入、动态原生生产者/MK/消费者的异步依赖 |

集成脚本需先配置 CANN/SHMEM 环境和空闲设备；C++ 与 Session 用例通过 `DEVICE_ID` 选择设备，流依赖用例使用 `--device`。BF16 舍入用例针对 A3。`run_static.sh` 会编译并更新本地 SDK 后执行，不是只读检查。

Host 单元测试可单独编译，示例：

```bash
c++ -std=c++17 -Iblade/builder/include -Iblade/runtime/include \
  tests/unit/test_static_schedule.cpp -o /tmp/test_static_schedule
/tmp/test_static_schedule
python3 -m unittest discover -s tests/unit -p 'test_static_*.py'
python3 -m unittest discover -s tests/unit -p 'test_host_profile.py'
```

这些入口定义回归范围，不表示当前分支已在所有平台、模型和 SHMEM 配置下通过验收。性能比较还需固定输入、并发、队列及环境，分别采集动静态端到端数据。

## A3 门禁回归定位（2026-10-16）

`63ae4103` 在修复 A5 时，把公共 `notifyDownstream` 中 A3 的
`st_atomic(-1, dst)` 改成了以 `int32_t*` 为目标的调用。C220 上该调用形式导致
下游依赖无法正常推进：`ci/ops.sh` 的 `matmul_exe` 在首次 stream synchronize
失败，Qwen forward 停在第一次执行。恢复 A3 原有的 raw-address 调用，保留
`set_atomic_s32()` 和 cacheline flush；A5 继续使用原有 typed `atomicAdd`。

在 `192.168.45.21` / `xp_mk`、CANN 9.1 的隔离目录中，以当前分支的新 host
runtime、AICPU manager/callback 和算子验证。Manager 使用独立包名，测试后撤销
该临时包注册。修复前后在同一卡对照，仅替换动态 AICore 的通知调用：修复前
matmul 在第一个 synchronize 失败，修复后两组权重的 5+50 次重放全部成功。

- `bash ci/ops.sh tp=2 deviceid=6,7`：16/16 PASS，包含双卡 all_gather/all_reduce。
- C++ 静态集成：160 次重放通过；Python Session：动静态各 20 次、warmup 缓存检查通过。
- Qwen3-30B-A3B 真实 BF16、TP1、BS4、1 层：5 次重放和 CPU 参考检查 `ALL PASSED`。
- Qwen 同配置完整 48 层：5 次 forward 已完成，仍因逐字节重复检查和 CPU reference
  的 final_norm/logits 检查失败。一次复测的 final_norm/logits NRMSE 分别为
  0.00515078 / 0.00598638；四个输入 top-1 与参考一致。这不等于精度门禁通过。
- 设备代码对照：将动态 AICore 的 `aicore.cpp`、`aicore_task.h`、`mk_sync.h`
  换成 A5 适配前 `baf1b800` 的版本，其余 host/manager、算子和当前 test_forward
  保持相同。完整 48 层仍复现逐字节重复、final_norm 和 logits 的相同类型失败。
  这证明剩余数值门禁失败并非此次 A5 设备代码改动才出现；当时尚未定位数学根因。
- CPU 完成协议/原子 transport 回归 3 项、Python 静态策略/缓存回归 14 项通过。

CPU transport 测试现在区分 C220 raw-address 的 s32 合约与 C310 typed atomic，
不再把 A5 的目标类型转换模型直接套到 A3。实机 matmul/forward 回归仍是必要证据。

日志保存在服务器 `/home/x00464572/megakernel_dev/a3-gate-20261015/` 下的
`gate_probe/logs/`、`ops_probe/logs/`、`static_probe/logs/`、`pre_a5_probe/logs/`，以及同级开发目录
`results/ops_results.json`；该目录名沿用创建时日期。完整 48 层的数值问题单独记录，
现有精度阈值与逐字节重复检查保持不变。

### A3 矩阵乘的重复运行漂移

逐层 K/V 抓取将完整模型的漂移缩小到前 3 层。保留各算子中间结果后，输入
layernorm 输出完全相同，QKV 投影仍出现少量不同元素；o_proj 也可复现。
同一份输入下，前 3 层的 TopK、SwiGLU、finalize routing 与独立 CPU 复算逐元素一致。

根因是 QKV/gate 的 `MmadAtlasA2PreloadAsync` 策略开启了 `ENABLE_SHUFFLE_K`。
CATLASS 根据 `GetBlockIdx() % kTileCount` 选择首个 K 块：动态调度把同一 tile
派到不同物理 core 后，FP32 累加顺序发生变化，少量结果跨过 BF16 舍入边界，
误差再经后续 decoder 层放大。o_proj 复用 QKV 的算子实现，也受该策略影响。
固定静态编排的前 3 层连续 30 次通过，与这一机制一致。

关闭上述两处策略的 K shuffle，保持原有分块、流水线及调度接口。修复后动态
前 3 层连续 50 次通过，保留的全部有效中间张量逐字节一致。现有 forward 用例
的重复检查直接覆盖该回归，无需增加调试配置或放宽精度阈值。A5 的矩阵乘实现
使用独立目录，此修改仅影响 A3。

完整 48 层、真实 BF16、TP1、BS4 在动静态模式下各完成 10 次重放，所有被检查
的输出及逐层 K/V 均保持逐字节一致；`ci/ops.sh tp=2 deviceid=0,1` 也为 16/16
PASS。CPU reference 的 logits 仍有 4717/607744 个元素未满足原有
`rtol=0.03, atol=0.03`，NRMSE 为 0.00654201，其余参考张量通过。该剩余偏差
与重复漂移分别排查，不能据此宣称完整精度门禁已通过。

### 剩余精度偏差：add_rms_norm 的舍入临界值

独立 NPU eager 前向与 MK 比较，logits 超限数量降为 640/607744；同一组权重与
输入的 CPU/NPU eager 参考之间也有 795 个 logits 超出相同阈值。将参考从逐 token
执行改成真实 batch、按 expert 分组的临时对照，CPU/NPU 两侧结果均未改变，排除
了参考拆 batch 的影响；生产参考代码保持原样。

保留完整 48 层中间张量后，端到端误差指标与正常内存复用版本相同。把每个算子
的实际输入送入独立 NPU 计算，共完成 770 项检查，均通过原有逐元素阈值。
QKV/o_proj/gate、两次 GMM、lm_head、路由、FAI、SwiGLU 和 finalize routing
的有效输出均逐元素一致。只有 8 处 add_rms_norm 输出中的共 10 个元素相差一个
BF16 舍入单位；首次出现在从 0 计数的第 9 层 input norm，位置 `[0, 1688]`：

- MK：`-0.0006561279296875`；原生 NPU/CPU：`-0.000652313232421875`。
- 将这些归一化的原始输入、gamma 单独送入 Session，输出与模型中的抓取值完全一致。
- 直接读取算子 `rstd` 输出，与原生 NPU 相差 1～3 个 FP32 ULP。上述第 9 层
  分别为 `0.03898686170578003` / `0.03898685798048973`，相差 1 ULP。
- FP64 归约后再舍入到 FP32 的对照中，MK 和原生 NPU 各有更接近该结果的情况，
  因而不能仅凭跨后端逐元素一致性判定哪一套归约顺序总是更准确。

证据指向归约及 rstd 数学路径的细小舍入差异在深层 BF16 网络中累积，而不是
新增调度的数据依赖或矩阵乘错算。此次提交只修复物理 core 改变累加次序造成的
重复漂移，未替换归一化数学实现、未修改参考后端或放宽精度门禁。

完整中间结果、同输入检查报告保存在上述隔离目录的 `numeric_stage/`；对应脚本及
`a3-native-stage-check.log`、`a3-norm-rounding-check.log`、`a3-rstd-probe.log`
位于 `/home/x00464572/megakernel_dev/tmp/`，不随生产代码提交。
