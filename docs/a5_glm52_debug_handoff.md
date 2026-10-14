# A5 GLM5.2 静态调度故障交接

更新：2026-10-14（Asia/Shanghai）。供在 A5 环境中启动的 Codex 直接接手。

## 目标与当前状态

修复 GLM5.2 静态 warmup 的 AICore 执行异常，完成环境侧复现、定位和必要回归，提交并推送到 `codex/a3-static-scheduling`。保持动态模式可用。当前故障尚未修复，最近提交只增加了 Debug 地址定位日志。

本地助手无法访问这台 A5 主机，以下实机证据来自用户粘贴。之前的编译和 CPU 检查不能视为 A5 实机通过。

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
