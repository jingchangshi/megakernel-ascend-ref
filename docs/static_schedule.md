# A3/A5 Host 静态调度

动态接口和默认行为保持。新增路径在 host 对原 TileGraph 做确定性拓扑排序，按 CUBE/VEC/MIX 类型分配每核 CSR 队列。虚拟节点只参与排序；设备沿用原 counters/CounterSyncInfo 等待和通知。静态入口不启动本工程的 AICPU 调度器或 callback。

可选的逐 tile 耗时与关键路径编排见 [static_cost_scheduling.md](static_cost_scheduling.md)。原轮转策略保持默认。

固定队列上的重复通知合并见 [static_notify.md](static_notify.md)，静态模式自动启用。

无需耗时文件的 HBM warmup 与图缓存整合见 [static_warmup_cache.md](static_warmup_cache.md)。

## C++ 内部接口

```cpp
mk::CompileOptions options;
options.mega_kernel_home = std::getenv("MEGA_KERNEL_HOME");
options.staticScheduling = true;
auto plan = planner.buildLaunchPlan(graph, options);
mk::BufferManager<> buffers(plan);
buffers.allocate();
buffers.bindOpHandles();
auto schedule = mk::buildStaticSchedule(plan.ctx, plan.opHandles, 24);
int ret = aclrtLaunchMegaStatic(plan.opHandles.data(), plan.opHandles.size(),
    schedule, stream, plan.serializedCbCtx.data(), plan.serializedCbCtx.size(), graphId);
// 由图所有者/Session 在销毁 ACL context 前释放运行资源。
```

`graphId` 非零时缓存设备资源，调用方应保证它在当前 ACL context 中唯一。图、IO 地址、tiling 或队列改变时重新准备；`refreshCtx=true` 强制重建。零 ID 每次重新准备，适用于临时调用。首次上传同步，稳态启动异步；每次执行在用户 stream 恢复 countersCopy，使用 event 串行化同图的跨 stream 重用。不同图使用独立的静态资源。释放时需处于拥有资源的 ACL context。

`SessionDesc.staticScheduling=true` 会在 build 时生成队列，run 时调用新接口，Session 销毁时释放资源。Session 应在其 ACL context 仍有效时销毁。

对外只新增 `aclrtLaunchMegaStatic`。版本缓存、轻量采样和释放由图所有者通过内部 bridge 管理；Session/模型销毁时等待并释放其静态资源。它们不再作为独立的 public C launch API 暴露。

## Python

```python
runtime = MegakernelRuntime(device_id=14)  # 启动前设置 SCHEDULING_MODE=static
runtime.build(dag)
runtime.run()
```

BlockRT 入口一次性读取 `SCHEDULING_MODE`，默认 `dynamic`。调度和跨算子 fusion 统一由此变量选择，不再提供 `enable_static_fusion` Python 参数；切换模式需要重新启动进程。

| 模式 | 调度 | 跨算子静态 fusion |
| --- | --- | --- |
| `dynamic` | AICPU 动态调度 | 开启 |
| `static` | 固定 CSR 静态调度 | 关闭 |

GLM target 与 MTP 使用同一配置。底层 Session 在静态调度时也禁止 fusion，避免同时启用两条路径。这里的 fusion 指图构建时融合多个算子；算子自身已有的融合实现不受此开关影响。原生 Qwen 入口仍支持 `dynamic|static`。更新 Python 源码后同时重编译 `ascendmk_rt` 和 `libbuildGraph.so`。

## 测试

Host 测试无需 CANN：

```bash
c++ -std=c++17 -Iblade/builder/include -Iblade/runtime/include \
  tests/unit/test_static_schedule.cpp -o /tmp/test_static_schedule
/tmp/test_static_schedule
```

服务器宿主机一键编译、验证（默认第 14 卡）：

```bash
/home/x00464572/test_megakernel.sh static
/home/x00464572/test_megakernel.sh test  # 原动态用例
```

动静态入口已拆为 `aicore.cpp` 和 `static_aicore.cpp`，共用 `aicore_task.h` 的执行函数，无 `MK_STATIC_KERNEL` 互斥宏。

静态测试包含 VEC 三级链和 CUBE→VEC 链、变更输入重放、输出 IO 地址替换、同图跨 stream 重用、强制资源重建及动静态精度对照。VEC 链只启动一个 group，每个 AIV 队列有 24 项，超过原 ring 的 16 项；CUBE 链启动 24 个 group，覆盖空队列。Python Session 测试使用 PyTorch 独立参考计算，并检查静态 callback 限制。Host 测试覆盖虚拟节点、MIX 三 lane 配对、满宽唯一分配、环、非法元数据和超过原 ring 容量的队列。

## 当前边界

支持 A3/A5、固定 tile 集合与参数。启动 group 数不能超过硬件常驻能力；当前两平台配对比为 1 AIC : 2 AIV。拒绝 opPrepare/tileReady、SkipInactive 和语义性自定义 callback，静态元数据保留完整依赖，不采用动态 skipPreDispatch 优化。

MIX 编排已经实现并有 host 测试；A3 MIX 算子、SHMEM 多卡通信、Triton 和性能收益仍需专门设备验证。A5 静态入口已接通，C310 编译/链接通过；实机步骤见 [a5_glm52_static_schedule.md](a5_glm52_static_schedule.md)。算子主体、动态 AICPU manager 和 callback ABI 未改动。

Python 精度用例采用 CPU 参考并在启动前完成输入写入。额外试验中，动态 Python 与 NPU eager 参考计算混用曾出现等待超时，原因尚未定位；当前静态/动态精度对照和原动态独立用例已通过，异步 eager 混合流水仍需进一步验证。

正式测试按职责保留：host 编排/通知单元测试、一个模式与图缓存 CPU 回归入口 `test_static_scheduling.py`、A3 C++ 重放、Python Session 精度和 BF16 舍入修复回归。独立 top-k 排查脚本已删除。

## 本次收敛与拆分验证（2026-10-13）

对外只新增 `SCHEDULING_MODE`，启动读取一次；public header 只新增 `aclrtLaunchMegaStatic`。旧版本化/采样/释放 C 符号已移除，版本和资源生命周期由内部 graph-owner bridge 管理。

新增 CPU 模式/缓存回归合并为一个入口：`python3 -m unittest discover -s tests/unit -p test_static_scheduling.py`，9 项通过；原有接口契约 12 项及 host 编排、通知合并测试通过。

拆分后 A3 轮转/加权、公开/内部缓存路径共 160 次变更输入重放通过；动静态 Session 各 20 次 CPU 对照通过。BS8 静态单层真实 BF16 的三次重放和 CPU 精度通过，动态单层单次 CPU 精度通过。初始化后将环境变量改为非法值的测试，在拆分前的接口收敛版静态运行中仍通过，证明后续构图/缓存/warmup 不重读模式；代码与 CPU 回归继续覆盖该约定。

动态 Qwen 的严格逐字节重复重放在拆分前再次检测到既有漂移：logits 最大 0.0625、final norm 最大 0.03125；本次动态回归以单次 CPU 精度和小图重放为准，没有宣称这个既有问题已经解决。完整 48 层精度仍暂缓。

拆分后的 native 静态 profiling 成功导出四份泳道，dispatch/wait/kernel 数量一致，notify 和 host trace 也通过检查。A3 关闭 pre-dispatch 的 AIC/AIV 编译、A5 动态 AIC/AIV 编译均通过；A5 没有实机回归。

完整 48 层、真实 BF16、BS8、TP1、A3 卡 4，关闭 profiling，60 次静态稳态样本：median 18.774180 ms、P95 18.858771 ms、host median 0.178185 ms，候选被采用。之前统一接口前的同卡 sweep 为 18.543585 ms，两次不同时段测量相差约 1.24%，没有成对隔离系统负载和校准队列差异，因此不据此归因于代码拆分。

结果在 `logs/qwen3_perf/shared_execution_bs8_20261013/benchmark.json`；构建/功能/profiling 日志前缀为 `logs/shared-execution-*` 与 `logs/aicore-shared-execution-build-20261013.log`。同一 kernel 混合派发尚未实现；后续入口可以复用 ExecuteTile/PublishTile，再实现任务仲裁与退出协议。
