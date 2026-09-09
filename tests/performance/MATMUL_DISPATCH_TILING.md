# Matmul 调度 Tile 对比

本次仅调整 `matmulA5_fp8_transB` 和 `matmul_lmheadA5` 的 Host tiling。
默认最多 32 个调度 Tile，原本不足 32 个的算子保持原数量。
L1/L0 计算块、K 循环及数据类型保持原样，由现有核内
`loopIdx = tileId; loopIdx < coreLoops; loopIdx += tileN` 分配计算块。
32 是实验性的调度预算，不是硬件核数检测结果。

## 上机

在已配置的 Ascend 构建环境中重新构建并安装 Host 注册库：

```bash
cmake --build build -j
cmake --install build
```

对同一模型、batch、权重、输入和核数，分别在**新进程**中运行原测试命令：

```bash
MK_MATMUL_MAX_TILES=0 <原测试命令>   # 原切分
MK_MATMUL_MAX_TILES=32 <原测试命令>  # 默认优化
MK_MATMUL_MAX_TILES=64 <原测试命令>  # 更多并行任务的对照
```

环境变量在构图 tiling 时读取，改变后必须重建 Session；不要在同一进程中
复用旧 GraphCache/LaunchPlan 做对比。若使用持久化图缓存，使用独立缓存路径
或禁用该缓存以确保重新 tiling。仅设置环境变量重放旧图不会生效。

构图时出现 `[mk][matmul-dispatch] ... M=... N=... K=... tiles=768->32`
表示优化生效；未减少数量的算子不打印此日志。若没有覆盖这两个注册入口，
此次开关不改变该 workload。

先验证输出，再 warmup 后测稳态 P50/P95、每算子实际下发数、计算块平均耗时、
核完成长尾和整层/整网时间。Profile 单独采集，避免把打点开销混入主性能对比。
覆盖小 M、大 M、大 N、非整除尾块；长 Tile 可能影响其他算子公平性，必须看整层结果。

## 本地检查

```bash
c++ -std=c++17 -O2 -Wall -Wextra -pedantic tests/unit/test_matmul_dispatch_tiling.cpp -o /tmp/test_matmul_dispatch_tiling
/tmp/test_matmul_dispatch_tiling
```

此测试验证调度预算解析、原模式恢复，以及核内步进规则的无遗漏/无重复和
计算块数量均衡；不替代 Ascend 编译、数值正确性或性能测试。
