# A5 GLM5.2 静态调度故障交接

更新：2026-10-15（Asia/Shanghai）。供在 A5 环境中启动的 Codex 直接接手。

## 目标与当前状态

修复 GLM5.2 静态 warmup 的 AICore 执行异常，完成环境侧复现、定位和必要回归。用户最新要求：只保留 `SCHEDULING_MODE=dynamic|static`，默认 dynamic 开启跨算子 fusion，static 关闭 fusion，先打通静态模型；动态 fusion 原来稳定，不引入无必要的融合修改。真实权重 GLM 完整 78 层 TP8、BS1/2/4/8/16 静态 warmup/replay 与有限值检查已通过，八个 rank 正常退出；真实 NextN 权重 MTP TP1 三步图也通过 warmup/replay。原动态 fusion 实现已恢复，4 层 TP1 对照通过。模型静态执行已打通；完整框架精度验收、多卡 MTP 和正式服务请求验证不在本次已通过范围。提交至 `codex/a3-static-scheduling`，推送仍受凭据/DNS 限制。

以下旧故障证据来自用户日志；现场续测结果单独列出。CPU 检查和编译通过不代表设备执行通过。

## 现场续测进展（2026-10-14 22:30）

已在本机 A5 device 0 继续开发，用户明确授权环境测试无需再次询问。远程 `mega_rebuild` 已 fetch，并将 `66a2d93f` 合入开发分支，合并提交 `e6b6805e`。以下实机结果更新此前“本地助手无法访问主机”的描述；单层已通过执行回归，完整 GLM 模型尚未验证。

- 发现静态下游计数递减问题：`st_atomic(-1, uint8_t*)` 实机把初值 1 变成 256；仅改为 `int32_t*` 仍得到异常值 `0x7fff7fff`。改用 C310 原生 `AscendC::AtomicAdd<int32_t>` 后，Vector 依赖链完成 warmup 和 20 次变更输入 replay，CPU 精度通过。日志 `/tmp/a5-single-op/native-atomic-static-session.log`。
- 静态 wrapper 的重复 inline 调用也有异常：1025 行 add_rms_norm、单 group、多 tile 曾在第二次调用附近失败；wrapper 先等待并传字面量空 `MkSyncCtx{}` 后，该用例普通执行、warmup、5 次 replay 精度通过。确切编译器/指令原因仍待定位。
- 单个 BF16 `matmulA5`、Cube→Vector 和 Vector→Cube 依赖链都通过普通执行 CPU 精度、34 次 warmup launch、5 次 replay。日志 `/tmp/a5-single-op/matmul-timeout.log`、`matmul-cube-vec.log`、`matmul-vec-cube.log`。这些是小形状验证，不代表 GLM 中的量化/MIX 算子已验证。
- CPU completion/static scheduling 当前 13 项测试通过；A3/A5 四种 runtime device object 可编译。A3 没有实机验证。
- 单层真实权重 GLM BS8、确定性 RoPE/KV fixture 仍在第一次 baseline warmup 失败。PID 1201018 的 Cube PC `static_entry + 0x42c/0x5d0/0x5e4`，匹配完全相同 `.text` 的 DWARF 定位到 `mk_sync.h:85/93/90` 等待循环。日志 `/tmp/a5-static-debug/glm1-native-recheck.log`。原始与加 `-g` 版本 `.text` SHA256 均为 `87b3ddcd6bdc6bc64d268afcdf8ed15c226e1f7a202f7326055d78fc53cdf252`。
- `/tmp/a5-glm-wait-probe` 的临时诊断运行首轮返回，未发现未归零计数；该版本有额外等待/日志，主动返回 100000 中止后续校准，不能算模型通过。无日志的简单等待改写 `/tmp/a5-inline-poll` 能完成两次 baseline，但在第一次 HBM sampling 失败（PID 1202029）。日志 `/tmp/a5-static-debug/glm1-inline-poll.log`。继续检查局部 `MkSyncCtx` 与间接调用之间的代码生成差异，所有试验变体留在 `/tmp`。
- 真实单层权重加载的 `n_dense` 越过已加载层数问题已修正；请求 fixture 的未初始化 KV/RoPE 张量已改为确定性数据。动态模式、完整模型和 Release 回归仍待完成。

最新正式修复：A5 静态 wrapper 直接从 GM 的 `CounterSyncInfo.myCounter[]` 轮询，不再构造带依赖指针的局部 `MkSyncCtx`；已有 inline 算子继续接收字面量空上下文。采样计时扣除 wrapper 等待时间。正式 Debug 构建在真实权重单层 BS1/2/4/8/16 中分别完成 34 次 warmup 和 3 次 replay（日志 `/tmp/a5-static-debug/glm1-production-bs.log`）。该入口只报告执行与 shape，尚无模型级数值参考，不能据此宣称模型精度通过。

4 层数值检查运行在权重加载时 OOM（日志 `/tmp/a5-static-debug/glm4-static-checked.log`）。此时另一个 TP8 SGLang 服务 PID 1201799、worker PID 1202309～1202316 占用全部 8 张卡，每卡约 81.5 GB；没有终止服务或重置设备。空闲后需继续 4 层、多 BS、输出有限值及静态/动态输出对照。当前四种 A3 runtime device object 可编译，26 项 CPU 回归通过。独立 Release runtime 已在 `/tmp/a5-release-build` 编译成功，尚未执行 Release 设备回归。

环境注册的 AICPU manager 包已备份至 `/tmp/a5-static-debug/manager-package/`，并用当前编译产物更新 CANN compat/opp 两处包；注册配置、安全配置未改。用户原有 `set_env.sh` 修改和未跟踪资料均保留。

## 续测进展（2026-10-15）

- 已提交 runtime 修复 `63ae4103`。GitCode HTTPS 推送缺凭据，SSH 主机 DNS 解析失败，未推送。
- 设备曾空闲，真实权重 4 层（前三层 dense、第四层 MoE）、BS1/2/4/8/16 都完成实际 warmup 和 3 次 replay，最终 logits 均为有限值。Debug 日志 `/tmp/a5-static-debug/glm4-static-checked-retry.log`；独立动态进程在同一 fixture 下全部通过 `rtol=0.02, atol=0.05` 静态 logits 对照，日志 `glm4-dynamic-checked.log`。这是调度模式对照，不是完整模型的框架精度验收。
- 正式构建已切回 Release，并更新 runtime/builder Python 产物。Release 4 层上述多 BS 静态执行及有限值通过，日志 `glm4-release-static.log`；Release 动态 logits 对照全部通过，日志 `glm4-release-dynamic.log`。早期 `LD_PRELOAD` 混用 Debug/Release 库曾在退出时报 double free，统一正式 Release 构建后普通加载正常退出，日志 `/tmp/a5-single-op/static-dynamic-release-unified.log`。
- Release C++ smoke 8 个场景、共 160 次变更输入 replay 通过，覆盖单 group 长队列、Cube→Vector、轮转/加权、换流及地址/版本缓存更新，并与动态输出逐元素对照。日志 `/tmp/a5-static-debug/cpp-static-smoke-release.log`。Python static/dynamic 各 20 次精度 replay、真实 static warmup、重建及缓存限制也通过。
- 独立 TP2 `all_reduce` 和 `all_gather` 都通过 CPU 参考、warmup、5 次变更输入 replay，日志目录 `/tmp/a5-static-debug/collective-reduce-static/`、`collective-gather-static/`。
- 4 层 TP2 静态模式首次 warmup 超时，图中启用了 `all_reduce + add_rms_norm (+ dynamic_mx_quant)` fusion。发现生成器仍有旧 `st_atomic` scoreboard 操作，工作树已改为 typed `MK_ATOMIC_ADD_S32`；poll 已改为 GM bypass。两卡 `all_reduce→norm` 融合小图仍在普通执行超时（PID 1347593/1365027），不能将该 fusion 修复判为通过。PID 1347593 的 PC `fused_impl + 0x254` 由 `.text` 哈希一致的 DWARF 定位到旧 wrapper 的 scoreboard 等待 `dcci` 行。准备 `/tmp/a5-fused-notify-probe` 只运行 producer 并读回 scoreboard，但有效读回尚未获得。
- 当前另一个 TP8 SGLang 服务 PID 1365786 / workers 1366117～1366125 占用全部设备，每卡约 72.6 GB。本次通知探针遇到 HCCL port 16666 冲突，已结束我方测试进程，未终止服务。恢复空闲后继续；勿将端口冲突算作 scoreboard 诊断结果。
- 用户询问静态调度是否关闭 fusion：目前没有，`glm5_2.py` 显式 `enable_static_fusion=True`。关闭 fusion 的独立对照脚本已准备在 `/tmp/a5-static-debug/run_tp_nofusion.sh`，保留生产默认配置。命令参数同 `run_tp_checked.sh`：层数、BS 列表、模式、设备列表、日志目录名。
- 工作树额外改动：fusion 的字面量空上下文调用、`mk_sync.h` 内容纳入 fusion cache 签名、正式测试入口输出保存/参考比对选项、scoreboard 1000 epoch 的 CPU 回归。27 项 CPU 回归通过，新的 fusion 改动仍待实机验证；未替换为绕过 fusion 的验收目标。

正式入口新增 `--check-output`、`--output-dir DIR`、`--reference-dir DIR`，文件名为 `layersN-bsB-rankR.pt`，验证在计时循环外进行。相同 fixture 下先静态保存输出，再动态读参考；不要把不同层数、TP、checkpoint 或请求状态的输出当作同一参考。

以上“保留生产 fusion 配置”的记录是历史状态，已由下面的用户新要求取代。

## 配置收敛与静态 TP2 验证（2026-10-15）

- 仅保留 `dynamic|static`，环境变量仍在入口读取一次。`dynamic` 使用 AICPU 动态调度并默认开启跨算子静态 fusion；`static` 使用 CSR 静态调度、关闭跨算子 fusion 和 SkipInactive。Target/MTP 不再硬编码 fusion，Python runtime 不再提供独立 `enable_static_fusion` 参数。底层 Session 同样禁止静态调度与 fusion 同时启用。用户明确取消了讨论过的 `static_fusion` 第三种配置。
- 最初独立关闭 fusion 的 Release TP2、4 层、BS1/2/4/8/16 全部完成 warmup、3 次 replay 和有限值验证，两 rank 正常退出。日志 `glm4-release-tp2-nofusion/`；动态无 fusion 同 fixture 的 logits 对照全部通过，日志 `glm4-release-tp2-nofusion-dynamic/`。这两个临时 nofusion 脚本仍传旧 Python 参数，现在不可重新使用。
- 生产配置接通后，无 monkeypatch 的静态 TP2 同范围再次通过，日志 `/tmp/a5-static-debug/glm4-three-mode-static/`（目录名仅为历史测试标签）。当时的 dynamic 无 fusion 对照也通过，日志 `glm4-three-mode-dynamic/`；该结果不能代表当前默认开启 fusion 的 dynamic。
- 融合 producer 探针有效读回：两 rank 的 rowPtr 均为零，scoreboard 为 `[0,0,64]`，日志 `collective-three-mode-notify-probe/`。发现 `GraphBuilder::buildOpGraph()` 节点压缩丢失 `tensorInitData`；LaunchPlan 的复制、移动、跨 callback 类型转换及 typed planner 转换也遗漏此字段。试验修复通过 host 所有权/缓存测试、单卡融合 norm 链 20 次 CPU 精度、TP2 `all_reduce→norm` 5 次 CPU 精度及 4 层 TP2 五种 BS 的动态/静态 logits 对照，日志 `collective-dynamic-fusion-init-fixed/`、`glm4-release-tp2-dynamic-fusion-fixed/`。这些试验不代表恢复原实现后的动态验收。
- 用户要求审查 fusion 修改必要性后，已恢复原 `kernel_fusion.cpp`、`static_fusion_cache.cpp`、GraphBuilder 和 LaunchPlan 的实现，撤回试验专用集成测试改动。本次静态无 fusion 路径不依赖这些修改；原动态融合路径保持。初始化问题仅在使用 scoreboard 的融合形状上相关，lane-local pipeline 不读取这些依赖缓冲区。候选修复单独保存为 `/tmp/a5-static-debug/fusion-init-fix.patch`，生成器试验备份为 `kernel_fusion.cpp.trials` / `static_fusion_cache.cpp.trials`，均不纳入本次提交。
- 当前 28 项 Python CPU 回归通过。Release 重编译完成；user 原有 `set_env.sh` 和未跟踪资料保持不动。

## 完整静态 GLM 验证（2026-10-15）

真实 checkpoint `/mnt/share/weights/GLM-5.2-W4A8C8-A5-0731/`，完整 78 层 TP8，设备 0～7，BS1/2/4/8/16。每个 batch 的静态图实际完成 HBM warmup 和 3 次 replay，八个 rank 的最终 logits 都是有限值；父进程返回 `[0,0,0,0,0,0,0,0]`。日志目录 `/tmp/a5-static-debug/glm78-release-tp8-static-nofusion/`，输出参考目录 `tp8-static-outputs/`。确定性 fixture 使用 identity RoPE 与零 KV prefix，不能替代完整框架精度验收。

rank 0 两次稳态 replay 的平均耗时依次为 14.76 / 16.42 / 17.43 / 19.69 / 24.31 ms；样本仅 2 次，不作为稳定性能统计或动态收益结论。

完整动态 TP8 对照期间，另一个 SGLang TP8 服务（PID 63386 / workers 66743～66750）和 device 0 的 grouped-matmul-fusion 测试 PID 1016625 新启动。rank 0 权重加载停滞、其他 rank 等待通信；已终止我方 PID 1016779～1016786 并确认退出，未终止外部任务。这次运行未完成，不作为 fusion 回归失败证据。

恢复原融合实现后，4 层真实权重动态 TP1、BS1/2/4/8/16、每 BS 3 次 replay 与既有静态 logits 对照全部通过，进程正常退出。日志 `/tmp/a5-static-debug/glm4-dynamic-original-fusion.log`。未将试验融合生成器的结果当作最终代码验证。

追加 C++ smoke 时另一个 TP8 SGLang 服务已新启动（workers 84034～84041，每卡约 68.9 GB、利用率 100%）。本次附加运行仅输出算子注册记录，120 秒超时退出，没有获得用例 PASS；日志 `/tmp/a5-static-debug/cpp-static-final-mode.log`。不将其算作新增验证通过，也不据此推断代码故障；前述空闲设备上 Release 160 次回归的通过记录保留。

## MTP 验证边界（2026-10-15）

设备 4、TP1、BS1、3 个 speculative steps，使用同一 checkpoint 的真实 NextN layer 78 和共享 embedding。临时驱动 `/tmp/a5-static-debug/test_mtp_real.py` 仅读取 layer 78，临时重编号为 layer 0 复用生产 MoE/NZ 权重转换，再恢复 checkpoint 名称；`Glm52MTPMegaKernel` 严格绑定 39/39 权重，未使用未初始化 synthetic 参数。TP1 测试 embedding 复用已加载的真实权重地址。

静态图 133 个算子，完成实际 HBM warmup（3 个采样，保留基线）及 3 次 replay；final hidden states 和 3 步 logits 都是有限值，token IDs 在词表范围内，进程正常退出。日志 `/tmp/a5-static-debug/mtp-real-static-tp1.log`。fixture 为固定 target hidden states、identity RoPE 和零 KV prefix；只验证执行及有限值，未与完整框架参考比较，也未验证多卡 MTP 或 SGLang 服务路径。正式 MTP forward 未增加自动 warmup，临时驱动显式调用已有图校准接口。

后续若需要，分别开展完整模型框架精度、多卡 MTP 和正式服务验收；不要把执行通过扩写为这些范围都已通过。补充推送需要可用的 GitCode 凭据/网络。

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
