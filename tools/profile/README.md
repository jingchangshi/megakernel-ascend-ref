# megakernel profiling工具

## 相关文件
- include/aicpu_prof.h：提供打点功能，包括INIT_PROFILE/PROFILE_BEGIN/PROFILE_END/PROFILE_DUMP等宏定义，生成原始打点数据。
- tools/profile/to_json.py：将host侧的原始打点转换为json文件，文件符合[Trace Event Format协议](https://docs.google.com/document/d/1CvAClvFfyA5R-PhYUmn5OOQtYMH4h6I0nSsKchNAySU/edit?pli=1&tab=t.0#heading=h.yr4qxyxotyw)，可以通过mindstudio查看泳道图。
- mega_profile.sh：按 run/device 隔离采集 device 原始数据，并调用 to_json.py 生成 JSON；已有 run 永不覆盖


## 原理介绍
打点流程如下图所示：
- profiling 打点始终编入产物；运行 workload 时通过 `ENABLE_PROFILE=ON` 开启，
  通过 `ENABLE_PROFILE_AICORE=ON` 开启 AICore 数据，并可用 `PROFILE_FILTER_LEVEL=0..5` 控制层级。

| `PROFILE_FILTER_LEVEL` | AICPU 内容 |
| --- | --- |
| 0 | 不记录 AICPU 事件；AICore 仍由 `ENABLE_PROFILE_AICORE` 独立控制 |
| 1 | 按旧版格式，每轮 forward 记录 `prepare`、`firstCB`、`work`、`quitLoop` |
| 2 | 增加 checkComplete、doLaunch、ready queue、callback 等调度事件 |
| 3 | 增加 dispatched-task handling 事件 |
| 4–5 | 保留给后续更细粒度的 AICPU 事件 |

同一进程的多轮 forward 会写入同一组原始文件：AICPU 每次覆盖写当前累计事件，
AICore 首轮截断旧文件、后续逐轮追加，因此最终 JSON 会完整保留各轮且不会重复历史事件。
- 修改需要打点测试的代码，
    - 引用头文件aicpu_prof.h
    - 调用宏 INIT_PROFILE，使用 AICPU 数量以及由 host 下发的运行时开关和过滤层级进行初始化
    - 在需要打点分析的代码段开头调用宏PROFILE_BEGIN(XXX)，其中XXX为用户对程序段定义的名字
    - 在需要打点分析的代码段结尾调用宏PROFILE_END(XXX, curTid)，其中XXX与PROFILE_BEGIN中的名字对应，curTid代表当前aicpu的编号
    - 在程序结束时，调用PROFILE_DUMP(curTid)，curTid代表当前aicpu的编号。这个宏定义将当前aicpu收集的数据打印到 device 侧 `/var/log/npu/slog/debug/raw_profile_{curTid}.data`
- 执行完上述代码修改后，编译运行测试代码。执行成功后执行脚本mega_profile.sh生成json文件，通过mindstudio可以查看泳道图。mega_profile.sh的工作流程如下：
    - 从 device 侧拷贝原始数据 `/var/log/npu/slog/debug/raw_profile_*.data` 到 host 侧目录 `tools/profile/data`
    - 调用to_json.py脚本，将原始数据中的每一行解析成一个json对象，最终所有json对象写入json文件mk_profile_{timestamp}.json
    - 将mk_profile_{timestamp}.json导入MindStudio即可查看打点数据的泳道图

![打点流程图](image.png)

## 使用方法

脚本可以直接并发调用 `msnpureport` 抓取多个 device，也可以解析已有 dump。每个 device 使用独立工作目录，避免工具的固定文件名互相覆盖：

```text
tools/profile/data/<run-id>/
├── manifest.json
├── capture/device0/              # msnpureport 完整原始输出
├── capture/device1/
├── raw/device0/
├── raw/device1/
├── trace/mk_profile_device0_<timestamp>.json
├── trace/mk_profile_device1_<timestamp>.json
└── reports/
```

任务完成后直接抓取、转换并生成合并 trace：

```bash
bash tools/profile/mega_profile.sh \
  --platform A5 \
  --devices 0,1,2,3,4,5,6,7 \
  --run-id tp8_decode_001 \
  --op-log /path/to/ophandle.log
```

默认执行 `msnpureport report --docker -d DEVICE`。非容器环境可加 `--no-docker`；工具不在 `PATH` 时使用 `--msnpureport /full/path/msnpureport` 或设置 `MSNPUREPORT`。

已有 dump 的离线模式：

```bash
bash tools/profile/mega_profile.sh \
  --platform A5 --dump-dir /path/to/msnpureport_dump \
  --run-id imported_001 --op-log /path/to/ophandle.log
```

也可以重复传入 `--device` 或 `--dump-dir`，也可用 `--op-names matmul,topk,norm` 指定算子名。算子信息可以省略，此时保留数字 op ID。省略 `--run-id` 时自动使用 UTC 时间和进程号；已有 run 不会被覆盖。

脚本会自动生成 `reports/combined.json`。如需重新解析整个 run：

```bash
RUN_DIR=tools/profile/data/tp8_decode_001
AICPU_DIR="$RUN_DIR/raw" AICORE_DIR="$RUN_DIR/raw" \
TRACE_DIR="$RUN_DIR/trace" MAP_DIR="$RUN_DIR/raw" \
bash tests/performance/run_profile_parse.sh \
  --chrome="$RUN_DIR/reports/combined.json"
```

解析器会递归读取所有 device 数据；合并 trace 中每个 device 使用独立 PID 泳道并显示 device 标签。
![matmul泳道图](matmul_profile.png)
