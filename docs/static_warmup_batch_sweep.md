# Batch 1/2/4/8/16 的 HBM warmup 效果

2026-10-13，xp_mk、A3 逻辑卡 4，真实 Qwen3-30B-A3B BF16、完整 48 层、TP1。每条序列单 token decode、position=0、独立 KV page；各 batch 分别使用 token 64 起的连续编号。每档独立进程构图和校准，不复用其他 batch 的成本。

对照 `static_notify`（轮转）与 `static_auto_notify`（该图 HBM warmup 编排）。两组均开启通知合并与 counter bypass，关闭完整 profiling。校准采样三次，生成候选后用关闭采样的短对照选择；每模式稳定预热 5 次，再交替顺序测 3 轮，每轮 20 次。统计为 host 提交到 stream 完成的端到端墙钟耗时。

## 稳态结果

| BS | 轮转 median / ms | tune 后 median / ms | 降幅 | 轮转 P95 / ms | tune 后 P95 / ms | 采用候选 |
|---:|---:|---:|---:|---:|---:|:---:|
| 1 | 15.865 | 13.218 | 16.69% | 15.942 | 13.279 | 是 |
| 2 | 17.821 | 14.975 | 15.97% | 17.906 | 15.078 | 是 |
| 4 | 20.545 | 16.301 | 20.66% | 20.646 | 16.534 | 是 |
| 8 | 22.801 | 18.544 | 18.67% | 23.613 | 18.634 | 是 |
| 16 | 25.705 | 20.805 | 19.06% | 25.799 | 20.886 | 是 |

五档候选均被采用，三轮各档均有收益。收益不随 batch 单调变化，MoE 路由与关键路径工作量也会变化。该结果验证了这些代表性输入下按 shape 独立校准的效果，不代表所有输入或所有模型均有相同收益。

稳态 auto 的 host median 为 0.151–0.167 ms，最大 host 调用为 0.221–0.302 ms，未出现重复支付数百毫秒校准成本的情况；缓存复用的控制流及“不重复执行校准”另有 Session 和 prewarm 回归覆盖。全程模型/runtime 二进制指纹一致，共 600 个有效性能样本。完整模型精度仍按当前安排暂缓。

## 当前图缓存配置

对外只保留 `SCHEDULING_MODE=dynamic|static`，在启动入口读取一次。静态模式在实际图预热时自动校准，各缓存图复用自己的队列；动态图正常 replay，只构图的流程不执行校准。用法见 [static_warmup_cache.md](static_warmup_cache.md)。

本节数据在配置收敛之前采集，原始 JSON 保留了旧实验标签；测试采用的自动编排、通知合并、bypass 策略与当前 static 的内部策略一致。首次自动调用耗时仍记录在历史 JSON 中，属于启动预热成本。

## 原始结果与复现

服务器与本地的原始结果均在 `logs/qwen3_perf/warmup_bs_sweep_20261013_075628/`，包含各档 benchmark.json、run.log、汇总 summary.json 和二进制指纹 metadata.json。

容器内执行，先加载开发环境：

```bash
source /home/x00464572/megakernel_dev/env.sh >/dev/null
for bs in 1 2 4 8 16; do
    BATCH_SIZE=$bs BENCH_DEVICE=4 \
    SCHEDULING_MODE=static \
    BENCH_WARMUP=5 BENCH_ITERS=20 BENCH_ROUNDS=3 \
    BENCH_RUN_DIR=$PWD/logs/qwen3_perf/<new_run>/bs$bs \
    bash examples/models/qwen3-30B/run_qwen3_benchmark.sh bench
done
```
