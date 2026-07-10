# CI 流水线

## 快速开始

```bash
# 完整流水线（编译 + 性能 + 精度 + 算子）
bash ci/pipeline.sh tp=4 deviceid=12,13,14,15

# 仅编译
bash ci/pipeline.sh tp=4 deviceid=12,13,14,15 build

# 仅性能测试（可指定 mrr）
bash ci/pipeline.sh tp=4 deviceid=12,13,14,15 perf
bash ci/pipeline.sh tp=4 deviceid=12,13,14,15 perf --mrr=1,4,8,16

# 仅精度测试
bash ci/pipeline.sh tp=4 deviceid=12,13,14,15 acc

# 仅算子测试
bash ci/pipeline.sh tp=4 deviceid=12,13,14,15 ops
```

## 单独运行

```bash
bash ci/build.sh
bash ci/perf.sh tp=4 deviceid=12,13,14,15 --mrr=16
bash ci/acc.sh tp=4 deviceid=12,13,14,15
bash ci/ops.sh tp=4 deviceid=12,13,14,15
```

## 环境变量

| 变量 | 默认值 | 说明 |
|---|---|---|
| `SGLANG_NPU_DIR` | 自动查找上级目录 | sglang_npu 代码目录（测试在此目录下运行） |
| `MODEL_PATH` | `/mnt/nfs_share/weights/Qwen3-30B-A3B` | 模型路径 |
| `HOST` | `0.0.0.0` | 服务监听地址 |
| `PORT_PERF` / `PORT_ACC` | `30001` / `30000` | 性能/精度测试端口 |
| `PERF_DATASET` | `/home/l30075062/data/GSM8K-in1000-bs48_qwen3-30b.jsonl` | 性能数据集 |
| `ACC_DATASET` | `/home/l00586294/dataset/process_gsm8k/GSM8K.jsonl` | 精度数据集 |
| `NUM_QUESTIONS` | `200` | 精度测试题目数 |
| `OUTPUT_DIR` | `ci/results` | 结果输出目录 |
| `MRR` | `1` | 性能测试并发数，支持逗号分隔 |

> **注意**：build 在 Megakernel 目录下编译，perf/acc 自动切换到 `SGLANG_NPU_DIR` 下运行。

## 输出

```
ci/results/
├── ci_report.json        # 汇总报告
├── perf_results.json     # 性能数据
├── acc_results.json      # 精度数据
└── *.log                 # 原始日志
```
