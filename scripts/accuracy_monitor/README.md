# Accuracy Monitor（精度监控脚本）

用于对已经启动的 sglang server 进行快速、免编译的精度回归检查。
服务器通过 `run_mtp_tp2.sh` 或 `sglang serve` 启动后即可使用，不需要重启或重新编译。

## 目录结构

```
scripts/accuracy_monitor/
├── accuracy_monitor.py       # 主入口，包含 3 个可切换的检查模块
├── generate_golden.py        # 独立生成/更新 golden baseline
├── run_accuracy_check.sh     # 供 CI/perf 流水线调用的 shell 包装脚本
├── check_prompts.json        # 默认的 8 条 prompt
└── README.md                 # 本文档
```

## 依赖

- Python >= 3.8
- numpy
- requests

安装示例：

```bash
pip3 install numpy requests
```

## 三个检查模块

### 1. Golden Output Check（黄金输出检查）

- 作用：把一组固定 prompt 发到 `/generate`，对比当前输出与之前保存的 golden baseline 的文本/token 一致性。
- 使用场景：快速确认模型输出没有发生剧烈变化。
- 判定：所有 prompt 的平均 token 匹配率 ≥ `--token-match-rate`（默认 0.7）时通过。
- 注意：如果指定的 `--golden-path` 文件不存在，脚本会自动生成一份 baseline，不会直接判定失败。

### 2. GSM8K Quick Regression（GSM8K 快速回归）

- 作用：调用 sglang 仓库里的 `benchmark/gsm8k/bench_sglang.py` 跑指定数量的 GSM8K 题目。
- 使用场景：端到端数学推理能力回归检查。
- 判定：`Accuracy` ≥ `--gsm8k-threshold`（默认 0.85）时通过。
- 前提：必须提供 `--sglang-dir` 和 `--gsm8k-data-path`，否则会被跳过。

### 3. Logprobs Distribution Check（Logprobs 分布检查）

- 作用：对同一组 prompt，比较当前与 baseline 在每一步的 top-k logprobs 分布。
- 使用场景：在不需要逐字完全一致的情况下，检测模型概率分布的漂移。
- 指标：
  - **KL 散度**：`KL(golden || current)`，值越小越好。
  - **Top-k rank overlap**： golden 与当前 top-k token ID 集合的 Jaccard 相似度，越接近 1 越好。
  - **Token match rate**：每一步 argmax token 一致的比例。
- 判定：`mean_kl <= --logprobs-kl-threshold` 且 `mean_rank_overlap >= --logprobs-rank-overlap` 时通过。
- 注意：如果 `--golden-path` 不存在，会先生成一份带 logprobs 的 baseline。

## 生成 golden baseline

```bash
# 使用默认 prompts
python3 generate_golden.py \
  --host 127.0.0.1 --port 18333 \
  --output golden_baseline.json

# 使用自定义 prompts
python3 generate_golden.py \
  --host 127.0.0.1 --port 18333 \
  --output golden_baseline.json \
  --prompts-file custom_prompts.json
```

`generate_golden.py` 会调用 `accuracy_monitor.py` 里的生成逻辑，保证 baseline 格式一致。

## 运行单个检查或全部检查

### 直接运行 Python 脚本

```bash
# 不指定模块时，默认启用全部三个模块
python3 accuracy_monitor.py \
  --host 127.0.0.1 --port 18333 \
  --sglang-dir /path/to/sglang \
  --gsm8k-data-path /path/to/GSM8K.jsonl

# 只运行 golden check
python3 accuracy_monitor.py \
  --host 127.0.0.1 --port 18333 \
  --golden-check

# 只运行 logprobs check
python3 accuracy_monitor.py \
  --host 127.0.0.1 --port 18333 \
  --logprobs-check \
  --golden-path golden_baseline.json
```

### 通过 shell 包装脚本运行

```bash
# 全部检查
bash run_accuracy_check.sh --all

# 仅 golden
bash run_accuracy_check.sh --golden-only

# 仅 gsm8k
bash run_accuracy_check.sh --gsm8k-only \
  --sglang-dir /path/to/sglang \
  --gsm8k-data-path /path/to/GSM8K.jsonl

# 自定义阈值和题目数
bash run_accuracy_check.sh --all \
  --sglang-dir /path/to/sglang \
  --gsm8k-data-path /path/to/GSM8K.jsonl \
  --num-questions 30 \
  --threshold-accuracy 0.85
```

## 接入 CI/perf 流水线

可以在 `ci/acc.sh` 或 `ci/perf.sh` 中直接调用：

```bash
# ci/acc.sh 示例
bash scripts/accuracy_monitor/run_accuracy_check.sh \
  --host "${SGLANG_HOST:-127.0.0.1}" \
  --port "${SGLANG_PORT:-18333}" \
  --all \
  --sglang-dir "${SGLANG_DIR}" \
  --gsm8k-data-path "${GSM8K_DATA_PATH}" \
  --threshold-accuracy 0.85 \
  --num-questions 30
```

`run_accuracy_check.sh` 会自动定位 `accuracy_monitor.py`、构造 Python 命令、执行并返回退出码。

## 解释 JSON 报告

`--output-report` 默认生成 `accuracy_report.json`，结构示例：

```json
{
  "timestamp": "2026-09-14T10:30:00",
  "server": "http://127.0.0.1:18333",
  "modules": {
    "golden_check": {
      "enabled": true,
      "passed": true,
      "mean_token_match": 0.87,
      "per_prompt": [...]
    },
    "gsm8k_check": {
      "enabled": true,
      "passed": true,
      "accuracy": 0.88,
      "threshold": 0.85,
      "invalid": 0,
      "latency": 12.34
    },
    "logprobs_check": {
      "enabled": true,
      "passed": true,
      "mean_kl": 0.03,
      "mean_rank_overlap": 0.92,
      "mean_token_match": 0.85,
      "per_prompt": [...]
    }
  },
  "overall_passed": true
}
```

- `overall_passed` 为 `true` 时脚本退出码为 0；任一启用模块失败则退出码为 1。
- `enabled: false` 表示该模块未启用，不参与 overall 判定。
- 每个模块都有 `passed` 字段，可直观看出哪个模块失败。

## NPU 非确定性说明

在 Ascend NPU 上，即使模型代码和权重完全一致，也可能因为并行策略、调度、浮点精度等原因导致输出 token 不完全一致。因此：

- **Golden 文本匹配率不必也不应该追求 100%**。默认阈值 0.7 已经足够敏感。
- **Logprobs 检查是更稳定的漂移检测手段**。KL 散度和 top-k rank overlap 关注的是概率分布和候选 token 集合，对少量 token 抖动更鲁棒。
- 建议首次部署或重大改动前，先用 `generate_golden.py` 生成一份稳定的 baseline，后续 CI 对比即可。
