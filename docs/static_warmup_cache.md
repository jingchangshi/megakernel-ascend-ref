# 静态调度、图缓存与 HBM warmup

对外只新增 `SCHEDULING_MODE`，默认 `dynamic`。BlockRT/GLM 支持 `dynamic`（动态调度、开启跨算子静态 fusion）、`static`（静态调度、关闭跨算子 fusion）。在启动入口读取并校验一次，后续构图、图缓存预热和 launch 使用保存的模式，不再次读取环境变量。Python model/runtime 共用 `blockrt.scheduling` 的启动快照；原生 Qwen 在 `megaInit` 保存 `dynamic|static` 模式，并提供只读查询。

```bash
export SCHEDULING_MODE=static
```

## 固定执行策略

`dynamic` 保留原 AICPU 调度，不执行静态队列校准。`static` 采用固定队列，自动使用重复通知合并和 bypass counter 轮询。实际图预热时自动做 HBM tune，不需要独立的 tune、notify、bypass 开关。

内部校准流程：基线稳定运行 2 次 → HBM 采样 3 次 → host 按 tile 求中位数 → 构造加权候选 → 关闭采样交替对照两轮，每轮每策略测量 6 次 → 候选收益超过 1% 时采用，否则保留基线。这些是内部策略常量。

AICore 采集 dispatch、kernel、notify 的累计 ticks，排除等待，每个 CSR 项独占一个 64B cacheline；MIX 取三个 lane 的最大值，不使用采样原子操作。BS8 的 29,702 个队列项约占 1.81 MiB。采样后释放缓冲区，普通 forward 不记录时间、不回读耗时、不生成 profiling 文件。

## 图缓存预热

```python
# 启动进程前已经设置 SCHEDULING_MODE=static。
model = Glm52MegaKernel(model_args, weight_dict)
# 使用已有的有效模板和 prewarmer；实际预热时自动 tune 静态图。
report = prewarmer.prewarm([1, 2, 4, 8, 16], warm_run=True)
print(report.static_tuning)  # 只读的各图校准报告
```

`warm_run` 是原有的执行开关。动态图正常 replay，静态图通过内部校准接口预热；只构图的 lazy-prewarm 不执行、不校准。TP 预热必须保持各 rank 调用顺序一致，继承原有 staging/KV 写入约定。

每个图实例的 Session 保存队列与校准结果。缓存命中复用结果，重复预热不重复校准；重建/淘汰时释放资源并清除结果。输入内容原位更新不清除队列，MoE 路由变化仍可能改变性能，启动应使用代表性输入。

Qwen 首次构建后的预热 forward 自动校准，模型图缓存命中继续使用已有队列。原位输入更新复用绑定，地址变更更新绑定与 revision。可通过 `mega_pybind.scheduling_mode()` 查询初始化时保存的模式，`static_tuning_status()` 查询校准报告；查询不会读取环境变量。

## 测试与 profiling

```bash
SCHEDULING_MODE=static BATCH_SIZE=8 NUM_LAYERS=1 REPLAYS=3 \
python3 -u examples/models/qwen3-30B/test_forward.py

SCHEDULING_MODE=static BATCH_SIZE=8 BENCH_DEVICE=4 \
BENCH_RUN_DIR=$PWD/logs/qwen3_perf/<new_run> \
bash examples/models/qwen3-30B/run_qwen3_benchmark.sh bench
```

单进程模式由入口决定；动静态对比使用分别启动的进程。benchmark 中原有测试次数/输出位置参数不改变执行策略。

完整 profiling 沿用已有 `ENABLE_PROFILE` 和 `ENABLE_PROFILE_AICORE` 设置，在首次初始化时保存。静态泳道固定输出到当前工作目录的 `static_profile/`，host trace 保持 `/tmp`。`static-profile` 测试脚本以本次结果目录作为工作目录；不新增输出路径环境变量。

## 验证记录

合并配置前，A3 卡 4、真实 Qwen BF16、TP1、完整 48 层，BS1/2/4/8/16 各模式 60 次对照，自动编排稳态收益为 16.69% / 15.97% / 20.66% / 18.67% / 19.06%。原始 JSON 的旧模式标签仅用于历史记录；当前 static 自动采用同一套校准与通知策略。详见 [static_warmup_batch_sweep.md](static_warmup_batch_sweep.md)。

完整 48 层 Qwen 精度仍按当前安排暂缓。2026-10-15，A5 GLM 真实权重完整 78 层 TP8 的静态 warmup/replay 和有限值检查已通过，覆盖 BS1/2/4/8/16；MTP TP1 三步图执行也通过。模型框架精度与服务验收边界见 [a5_glm52_debug_handoff.md](a5_glm52_debug_handoff.md)。
