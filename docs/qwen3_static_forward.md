# Qwen3-30B-A3B 静态 Forward

测试入口为 `examples/models/qwen3-30B/test_forward.py`。随机模式自动生成符合 checkpoint 名称、形状和 BF16 dtype 的权重，固定 seed，供功能调试；它不代表预训练模型效果。默认保留 48 层、128 个专家和原模型维度，`NUM_LAYERS` 仅用于逐层排查。

容器内运行：

```bash
cd /home/x00464572/megakernel
source /home/x00464572/megakernel_dev/env.sh

# 快速定位单层问题
RANDOM_WEIGHTS=1 NUM_LAYERS=1 SCHEDULING_MODE=static \
  python3 -u examples/models/qwen3-30B/test_forward.py

# 完整 48 层；CPU 生成约 30B 参数需要较长时间
RANDOM_WEIGHTS=1 SCHEDULING_MODE=static \
  python3 -u examples/models/qwen3-30B/test_forward.py

# 服务器上已下载的真实 BF16 checkpoint（也是默认 MODEL_PATH）
MODEL_PATH=/home/weights/Qwen3-30B-A3B SCHEDULING_MODE=static \
  python3 -u examples/models/qwen3-30B/test_forward.py
```

`SCHEDULING_MODE=dynamic` 保留原 AICPU 路径；`REPLAYS` 默认 5，`RANDOM_SEED` 默认 20261012。测试会显式同步 forward 所在的 ACL stream，并检查同一模式的重放输出逐字节一致；精度失败、NaN/Inf、输出缺失或 D2H 失败会返回非零退出码。`NUM_LAYERS` 调试模式根据 checkpoint 索引只读取所需分片，并仅保留指定层的权重。

随机生成器使用每个权重名称对应的独立 seed，并行生成，避免全模型共用一个 RNG 锁。`RANDOM_WORKERS` 默认 8；同一 seed 下，一层和多层配置中同名权重完全一致，便于逐层定位。

静态路径按固定专家上界编排。专家是否为空由 GMM/SwiGLU 内核读取当前 groupList 决定；空专家返回后仍通过公共 runtime 通知下游，不执行 SkipInactive AICPU callback。模型缓存区分调度模式和调试输出保留配置；外部 IO 地址变化继续通过原 BufferManager 更新。

最后一层的 FAI/gate/topk 在组图时直接绑定测试提供的缓冲区，避免整图结束后读取已经被复用的中间内存。CPU 参考实现位于 `reference_forward.py`，覆盖所有 decoder 层、MoE、最终 norm 和 lm_head，按 BF16 激活边界取整。

测试还保留最后一层的专家编号和 final norm，并使用实际 final norm 重算 lm_head，以区分上游偏差与 LM-head 算术偏差。`REFERENCE_DEVICE=npu` 可启用独立的 PyTorch NPU BF16 参考；默认仍使用 CPU。

参考使用稳定排序，在 gate 同分时优先选择较小的专家编号；`torch.topk` 的同分选择可能不同，不能直接作为 A3 专家编号的参考。专家编号由正式的模型 forward 回归与稳定排序参考检查。

当前测试通过 `BATCH_SIZE` 支持多条独立序列，默认 batch=1、position=0、每条序列一个可见 KV token；检查最后一层 FAI/gate/topk、最终 logits 和 K/V cache。它不能替代多 token attention、连续 decode、TP 通信和预训练权重上的后续验证。

2026-10-12，A3 `DEVICE_ID=14`：真实 BF16 权重的 1/2/4/8 层测试通过，静态、动态各执行 5 次，六项动静态输出逐位一致，CPU 参考校验通过。完整 48 层静态 forward 的 5 次输出一致，但修正前 final norm/logits 严格精度检查失败，logits 相对 L2 误差约 0.63%，top-1 与 CPU 参考均为 token 284。最后一层专家编号一致，用实际 final norm 重算 lm_head 的最大差异为 0.03125。动态完整模型另有重放差异，仍需排查。

定位中发现 BF16 MoE 汇总默认使用 `CAST_ROUND`，中点值会远离零舍入；已将 Qwen topK=8 所用的通用 CutH 分支改为 `CAST_RINT`。回归 `tests/integration/test_moe_finalize_rounding.py` 在修正前 1024/2048 元素不符，修正后静态、动态各 5 次与 CPU BF16 逐位一致。完整模型修正后的回归仍待完成；不能据此认定完整模型已通过。

修正后的 8 层静态路径，final norm/FAI/gate/topk/logits/K/V 七项 CPU 校验通过；联合测试仍检测到动态重放及动静态 final norm/logits 逐位差异（最大 logits 差异 0.00195312），因此联合测试整体返回失败。完整修正后测试在权重上传期间因另一个 VLLM 服务重新占用 14 号卡而 OOM，没有进入 forward。

进一步校正参考的 topk 同分规则后，8 层静态测试再次返回 `ALL PASSED`，专家编号完全一致；final norm 相对 L2 误差约 0.107%，logits 约 0.148%。日志位于服务器 `logs/qwen3-bf16-8layers-stable-reference.log`。完整 48 层使用此参考及舍入修正的验证尚未完成。

中点回归运行方式：

```bash
PYTHONPATH="$PWD/output/lib" python3 -u tests/integration/test_moe_finalize_rounding.py
```

构建模型 Python 绑定后，需将 `mega_pybind` 与 `libmega.so` 同步到 `MEGA_KERNEL_HOME` 对应的 output 目录。服务器开发环境已经安装 SHMEM；测试脚本不再依赖其他用户目录中的 SHMEM 路径。
