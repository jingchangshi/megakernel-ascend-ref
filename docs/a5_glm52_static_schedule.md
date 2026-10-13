# A5 GLM5.2 静态调度测试

分支：`codex/a3-static-scheduling`。运行配置仍只新增 `SCHEDULING_MODE=dynamic|static`，默认 dynamic，在 Python 入口导入时读取一次；切换模式需要重新启动进程。

## 实现

- A5/C310 使用与 A3 相同的 CSR 静态队列、记分板、通知合并和 HBM 耗时采样。静态 kernel 不启动 AICPU 调度，也不查询或设置 A3 FFTS 地址；复用现有 A5 AscendC 与 regbase Triton 设备调用 ABI。采样按 A3 50 MHz / A5 1000 MHz 转为微秒，profiling 随 raw 文件输出 clock 元数据，转换器自动识别。
- GLM target 与 MTP capture 共用 `moe_callback_options()`。静态图保留所有固定 MoE tiles，不使用 SkipInactive 回调；非活跃专家的算子内检查保持原样。动态图保留原有回调行为。
- 满宽 MIX 按 `tileId` 固定到物理 AIC 和配对的两个 AIV，轮转和加权编排都不依赖图节点的排列顺序。
- 原 `Glm52GraphPrewarmer.prewarm(..., warm_run=True)` 自动校准静态图并缓存结果。build-only/lazy prewarm 不执行图，也不校准。MTP 已支持静态构图和重放，尚未添加专门的 MTP staging/prewarm；普通 MTP forward 不额外执行校准。
- 独立 GLM forward 测试在每个 batch 图构建后，用已绑定的测试输入校准一次，再进入计时循环；TP ranks 在校准前后 barrier，使用相同的 batch 顺序。

## 编译与小图检查

在 A5 Docker 中进入仓库目录，配置本机 CANN、SHMEM 后执行：

```bash
git fetch origin
git switch codex/a3-static-scheduling
git pull --ff-only
source set_env.sh
bash build.sh -c -p A5
export PYTHONPATH="$PWD/python:$PWD/output/lib:${PYTHONPATH:-}"
```

静态 GLM 不需要安装 AICPU manager；对照动态模式及小图测试（同时覆盖动静态）前，沿用环境已有流程执行 `bash install.sh`。若验签配置只能在物理机修改，请按原开发流程在宿主机安装。

```bash
# 将 0 换成空闲卡；C++/Session 都查询设备核数，不写死 A3 的 24 核。
DEVICE_ID=0 bash tests/integration/run_static.sh A5
```

覆盖 VEC 链、A5 CUBE→VEC、轮转/加权、缓存重建、跨 stream 重放、IO 地址替换，以及 Python Session 静态校准缓存和 CPU 参考。保留原 `run_static_a3.sh` 兼容入口。

## GLM5.2 单卡测试

先用 4 层覆盖前三层 dense 和第一层 MoE，再增加到完整 78 层。将模型路径与设备号替换成实际值。

```bash
SCHEDULING_MODE=static python3 examples/models/glm_5_2/test_forward.py \
  --device_id 0 --tp_size 1 --num_layers 4 \
  --model-path /mnt/share/weights/GLM-5.2-W4A8C8-A5-0731 \
  --weights real --batch-sizes 1,2,4,8,16 --iterations 5
```

同样命令以 `SCHEDULING_MODE=dynamic` 单独启动进程做对照。日志中的 `static warmup` 给出候选是否采用及基线/候选耗时；SUMMARY 的稳态平均值跳过第一轮。`--weights synthetic` 使用未初始化权重，只适合执行 smoke，不能判断模型精度。当前 forward 驱动也不提供完整 GLM reference 精度判定。

TP 测试在每个 rank 启动相同模式、层数、batch 列表和迭代数，设置不同 `--rank`/`--device_id`、相同 `--tp_size`。沿用已有 HCCL/SHMEM 初始化；多卡首次验证建议使用超时，并先验证 4 层 BS8。

## 静态泳道

使用原有 profiling 开关单独运行短测试：

```bash
ENABLE_PROFILE=ON ENABLE_PROFILE_AICORE=ON SCHEDULING_MODE=static \
  python3 examples/models/glm_5_2/test_forward.py --device_id 0 \
  --num_layers 4 --batch-size 8 --iterations 2 --weights real \
  --model-path /mnt/share/weights/GLM-5.2-W4A8C8-A5-0731
python3 tools/profile/static_to_json.py static_profile
```

用 Perfetto 打开 `static_profile/*.json`。HBM warmup 采样本身不导出泳道；普通静态运行也不会打开 profiling。旧 A3 raw 没有 clock 文件，转换器仍按 50 MHz 兼容。

## 当前验证记录

2026-10-13，在 A3 开发容器的 CANN 9.1 工具链完成 A5 动态/静态 AIC、AIV 的 C310 编译、设备 binary 链接、host runtime 编译和 `libmega.so` 链接；另通过 A3 静态 AIC/AIV 编译。构建产物位于开发目录的隔离输出中，没有替换现有 A3 安装库。

CPU 模式/缓存、真实 target/MTP capture 方法与 trace 频率回归 11 项、MoE Session 回归 5 项、retained-output 回归 8 项、动静态完成协议回归 1 项通过。Host 编排测试通过，新增 32/36 核满宽 MIX 的乱序节点和加权/轮转配对覆盖。

A5 实机 GLM target/MTP、真实权重精度、SHMEM 多卡和性能待测试。上述编译与 CPU 回归不能替代设备验证。
