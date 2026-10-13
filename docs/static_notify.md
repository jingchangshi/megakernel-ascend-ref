# 固定队列上的 notify 合并

由 `SCHEDULING_MODE=static` 自动启用，仅影响静态 launch。动态 AICPU 路径继续使用原通知。

同一条固定队列中，多个 tile 若通知同一个 counter，只保留队列上最后一个贡献者。后者执行前，同队列的前者已经完成，因此保留的通知可以代表这个队列前缀的完成。初始 counter 改为保留贡献者的 lane 数之和，设备仍然每次原子减 1。消费者的 counter 地址、等待数量、图边及 scoreboard 不变。

MIX tile 有三个参与 lane，共用一份通知 metadata。只要任一 lane 上该 tile 是最后贡献者，就保留整个 MIX 通知；只有所有 lane 都有更晚贡献者时才移除。不能因为 AIC lane 被覆盖就省略两个 AIV 的完成。

合并在 runtime 首次准备固定队列时执行，先验证 host 队列，再处理独立的上传副本。原 serialized blob 保留用于内容比较，避免非 versioned 接口每次重建。队列重建时重新准备；稳态仍然异步 launch，没有额外设备调度或执行期 aggregation。

代码：`blade/builder/include/launch_plan/static_notify.h`。执行前检查每个 counter 的初始化值与原通知贡献数量一致，再同时改写 depList、depCount、counters 与 countersCopy。设备侧仍使用已有 `st_atomic(-1) + dcci`。

## 测试与复现

```bash
c++ -std=c++17 -Iblade/builder/include -Iblade/runtime/include \
  tests/unit/test_static_notify.cpp -o /tmp/test_static_notify
/tmp/test_static_notify
```

在 xp_mk 容器内：

```bash
BATCH_SIZE=8 BENCH_DEVICE=6 \
SCHEDULING_MODE=static \
BENCH_RUN_DIR=$PWD/logs/qwen3_perf/<new_run> \
bash examples/models/qwen3-30B/run_qwen3_benchmark.sh bench
```

当前静态模式自动完成 HBM 校准和通知合并。下面保留配置统一前的历史对照；scalar 更新数量不等于 notify 函数调用次数。

本次结果保存于 `logs/qwen3_perf/bs8_notify_20261013/benchmark.json`；构建、重放和单层检查日志分别为 `logs/static-notify-build-20261013.log`、`logs/static-notify-smoke-20261013.log`、`logs/bs8-notify-layer1-check-20261013.log`。

## A3 BS8 历史结果（2026-10-13）

本节是手工 trace 成本阶段的数据；当前复现使用 HBM 自动校准，结果见 [static_warmup_cache.md](static_warmup_cache.md)。

逻辑卡 6，真实 BF16 权重，TP1、48 层、8 条独立序列，token 64–71、position=0、单 token decode。关闭 profiling，各模式 5 次 warmup，3 轮各 20 次，同一进程交替测量；切换策略时的资源准备不计入稳态时间。

| 策略 | 端到端 median | P95 |
|---|---:|---:|
| 原轮转静态 | 23.508940 ms | 23.684098 ms |
| 原轮转 + notify 合并 | 23.274425 ms | 25.975209 ms |
| 加权静态 | 19.187130 ms | 19.286345 ms |
| 加权静态 + notify 合并 | 18.909305 ms | 19.010345 ms |

加权方案的额外收益为 median 1.45%、P95 1.43%；host median 0.173675 / 0.173590 ms，基本不变。三轮加权基线 19.200 / 19.178 / 19.184 ms，合并后 18.919 / 18.906 / 18.892 ms，各轮均改善。相比本轮原轮转，两阶段合计降低 19.57%。原轮转单独合并的 median 改善约 1%，P95 却升高，不能将该方案视为所有静态队列的普遍收益。

完整 forward 的 scalar counter 更新为 31,600→25,456，减少 6,144 次（19.44%）。这验证了通知流量减少；没有单独抓取本轮泳道，因此不声称单次 notify 延迟降低了同样比例。

验证：本地及服务器 host 测试通过，包括共享汇合 counter、仅覆盖 MIX 部分 lane 时保留通知、全部 lane 被后续贡献者覆盖时合并、counter 初始化不匹配时拒绝。A3 实机普通/版本化接口的四个链式用例共 80 次变更输入重放通过；BS8 加权+合并单层 3 次重放和 8 行 CPU 参考（logits、FAI、gate/topk、norm、KV cache）通过。单层 scalar 更新 674→546，与完整模型的减少比例接近。

当前静态模式自动使用通知合并。成本提示与本轮性能输入均为 token 64–71，跨输入泛化与完整 48 层精度尚未完成验证。
