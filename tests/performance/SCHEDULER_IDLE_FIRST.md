# 调度空闲状态与预通知协议验证

本版本统一 ENABLE_PRE_DISPATCH 的双通知协议：提前通知触发下游回调，
真正完成释放在途计数。utils.h 自动为预调度启用 LOAD_BALANCE，AICore 和
AICPU 必须一同重编译、安装并重启测试进程，不能混用旧 kernel 与新调度库。

其他调整：完整扫描本线程所有核后才处理回调；CUBE/VEC 空闲位图轮转选核；
跨线程空闲标志使用原子变量；distributed callback 的直接下发改走 lazy
准入路径，超出本地空闲容量的任务进入共享队列。真实完成数与回调事件数分别统计。

CPU 回归测试：

```bash
c++ -std=c++17 -O2 -Wall -Wextra -Werror -pedantic tests/unit/test_scheduler_policy.cpp -o /tmp/test_scheduler_policy
/tmp/test_scheduler_policy
```

在 Ascend 上分别以 ENABLE_PRE_DISPATCH=ON / OFF **重新配置并完整构建**，
使用相同 GLM-5.2 输入、32 AICore 和 2 AICPU 线程验证数值及端到端耗时。
同时检查 53 号 FP8 Matmul 的 tileId→cid 分布、每核排队时间与末核完成时间。
对照 1 个 AICPU 线程可帮助区分跨线程领取延迟与局部选核问题。

验收场景：32 个同时就绪的 CUBE Tile、部分核仍有前序任务、提前通知与真完成
被同一次轮询读取、MIX/CUBE/VEC 混合负载、连续多次 replay。
提前通知不能令 runningTaskCnt 减少；没有回调的真完成也必须计入全局完成数；
本地空闲位图中的目的核在一次批量分配内不能重复使用。

这仍是动态调度：其他算子占核或任务分批就绪时，不强制等待所有核形成整齐一轮。
旧 preTileLaunch/prefetch queue 接口并非当前 GLM callback 的调用路径，未改变其协议。
CPU 测试不替代 Ascend 编译、数值和时间线验证。
