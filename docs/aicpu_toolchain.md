# AICPU 工具链与 ABI

AICPU manager/callback 运行在设备 OS，Host builder、Python binding 和 `libmega.so` 运行在容器/宿主机。这两组产物需要分别选择编译器和运行库。

## 构建方式

AICPU 产物统一使用 `${ASCEND_TOOLKIT_HOME}/tools/hcc/bin/aarch64-target-linux-gnu-g++`，与该 CANN 版本配套的 C++ headers、运行库和 sysroot 一起使用。无需额外安装固定版本的 GCC 10.3，也无需固定外部交叉编译器目录。Host 编译器保留 CMake 的 `CMAKE_CXX_COMPILER` 选择；`libmega.so` 的自定义编译命令也遵守该选择。

```bash
source set_env.sh
bash build.sh -c -p A3
bash install.sh  # 按原流程安装/注册 AICPU manager
```

旧 CMake cache 中的 `AICPU_MANAGER_GXX` 和旧 callback binary 会保留，因此升级时需要一次 clean build。后续增量构建沿用新的配置。

已有的 `AICPU_MANAGER_GXX` CMake cache 项可指定其他兼容设备编译器，例如 `cmake -S . -B build -DAICPU_MANAGER_GXX=/absolute/path/to/device-g++`。这属于构建选项，不是新增的运行环境变量。配置阶段检查编译器目标为 AArch64；没有 CANN HCC 时明确报错，不自动回退到可能不兼容的 host GCC。

`-march=armv8-a+nolse` 保持旧 AICPU 的指令兼容；仅在编译器支持时添加 `-mno-outline-atomics`。Manager 与三个 callback 都使用同一个设备编译器，避免只修 manager 而留下 callback 的新 ABI 依赖。Callback 原 native/cross 分支合并为同一构建函数，保留 `default_callback` 和 `build_default_callback` 等目标名称。

## 为什么不能仅更换 host GCC

本次 CANN 9.1/A3 环境的 `readelf` 审计：

| Manager 编译方式 | 最高 GLIBCXX 导入版本 | 最高 GLIBC 导入版本 |
| --- | --- | --- |
| 原外置 GCC 10.3 | 3.4.22 | 2.34 |
| 系统 GCC 11.4（系统 libstdc++） | 3.4.30 | 2.34 |
| CANN HCC 7.3 与配套 sysroot | 3.4.22 | 2.34 |

系统 GCC 11 的产物新增 `std::__throw_bad_array_new_length@GLIBCXX_3.4.29` 和 `std::condition_variable::wait@GLIBCXX_3.4.30`。这说明本环境的固定版本要求主要与 **libstdc++ ABI** 有关；现有 GCC 10.3 产物也导入 `GLIBC_2.34`，不能把 GCC 版本等同于 glibc 版本。

CANN HCC 的具体版本、sysroot 和导入上限随 CANN 版本变化。此次改动去掉外置 GCC 的固定路径依赖，仍要求工具链与实际设备 OS 兼容，并不承诺任意新 GCC/sysroot 的产物都能加载。这里不静态打包另一份 libstdc++，避免设备 callback 跨库传递 STL 对象时混用不同 C++ runtime。

唯一需要的源代码兼容修正是将 `tracer.h` 的部分 designated initializer 改为等价的标准聚合初始化，兼容配套 HCC 的 C++17 实现；调度逻辑未改变。

## 验证记录（2026-10-13）

- 新构建目录中明确选择 `/usr/bin/g++` 11.4 编译 host；A3 `libmega.so` 编译/链接通过。AICPU manager、default/print/SkipInactive callback 由 CANN HCC 编译，全部通过。
- A5 C310 配置下的 manager 与三个 callback 编译通过；没有增加 A5 实机验证。
- A3 卡 4 使用独立包名 `libaicpu_manager_hcc_probe.so` 加载候选 manager，并使用候选 callback；没有替换现有 manager 包。测试结束恢复原包注册文件并删除临时注册包。
- C++ 160 次变更输入重放（含静态/动态、轮转/加权、公开/内部缓存路径、VEC/CUBE 链）通过；Python Session 静态/动态各 20 次及校准缓存检查通过。
- Qwen3-30B-A3B 真实 BF16、1 层、BS8、动态模式单次执行：CPU 参考精度、专家选择和 KV cache 检查通过。既有动态严格重复精度漂移不属于此次工具链修复，完整模型精度没有重新判定。

构建日志为服务器仓库 `logs/hcc-a3-configure.log`、`logs/hcc-a3-device-build.log`、`logs/hcc-a3-host-build.log` 和 `logs/hcc-a5-device-build.log`；设备验证日志为 `logs/hcc-a3-device-probe.log`、`logs/hcc-a3-smoke.log`、`logs/hcc-a3-session.log`、`logs/hcc-a3-qwen_bs8.log`。审计与独立构建目录位于 `/home/x00464572/megakernel_dev/tmp/`，临时 probe 源码不进入仓库。
