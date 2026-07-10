# CI 流水线

## 自动化

### PR 触发 — `ci.sh`

每次 PR 触发时，将代码打包通过 SCP 发送到 CI 机器，自动运行（编译 + 算子 + forward）：

```bash
# PR触发：
tar -czf megakernel_inside.tar.gz megakernel
tar -czf megakernel.tar.gz megakernel_inside.tar.gz
scp megakernel.tar.gz root@61.47.17.186:/data2/mega_ci/
bash /data2/mega_ci/ci.sh
# 内部调用: ci/pipeline.sh tp=4 deviceid=12,13,14,15 build ops forward
```

### 日构建 — `job.sh`

打包指定commit的代码放在`/data2/mega_ci/megakernel-daily.tar.gz`，每日凌晨通过`crontab`定时触发：

```bash
# 打包示例
git archive --prefix=megakernel/ --output=/data2/mega_ci/megakernel-daily.tar.gz COMMIT_HASH

# crontab示例
30 01 * * * bash /data2/mega_ci/job.sh build perf
30 02 * * * bash /data2/mega_ci/job.sh build acc
30 03 * * * bash /data2/mega_ci/job.sh build ops
30 04 * * * bash /data2/mega_ci/job.sh build forward
30 05 * * * bash /data2/mega_ci/job.sh
```

## 手动运行

```bash
# 完整流水线（编译 + 性能 + 精度 + 算子 + forward）
bash ci/pipeline.sh tp=4 deviceid=12,13,14,15

# 仅编译
bash ci/pipeline.sh tp=4 deviceid=12,13,14,15 build

# 仅性能测试
bash ci/pipeline.sh tp=4 deviceid=12,13,14,15 perf

# 仅精度测试
bash ci/pipeline.sh tp=4 deviceid=12,13,14,15 acc

# 仅算子测试
bash ci/pipeline.sh tp=4 deviceid=12,13,14,15 ops

# 仅 forward 测试
bash ci/pipeline.sh tp=4 deviceid=12,13,14,15 forward

# 组合
bash ci/pipeline.sh tp=4 deviceid=12,13,14,15 build ops forward

# 单独运行
bash ci/build.sh
bash ci/perf.sh tp=4 deviceid=12,13,14,15
bash ci/acc.sh tp=4 deviceid=12,13,14,15
bash ci/ops.sh tp=4 deviceid=12,13,14,15
bash ci/forward.sh tp=4 deviceid=12,13,14,15
```

## 环境变量

| 变量 | 默认值 | 说明 |
|---|---|---|
| `SGLANG_NPU_DIR` | 自动查找上级目录 | sglang_npu 代码目录（perf/acc 在此目录下运行） |
| `MODEL_PATH` | `/mnt/nfs_share/weights/Qwen3-30B-A3B` | 模型路径 |
| `HOST` | `0.0.0.0` | 服务监听地址 |
| `PORT_PERF` / `PORT_ACC` | `30001` / `30000` | 性能/精度测试端口 |
| `PERF_DATASET` | 见 `common.sh` | 性能数据集路径 |
| `ACC_DATASET` | 见 `common.sh` | 精度数据集路径 |
| `NUM_QUESTIONS` | `200` | 精度测试题目数 |
| `ENABLE_MEGA` | `true` | 是否启用 Megakernel |
| `FORWARD_TIMEOUT` | `600` | forward 测试超时（秒） |
| `OPS_TIMEOUT` | `300` | 单个算子测试超时（秒） |
| `OUTPUT_DIR` | `ci/results` | 结果输出目录 |

## 输出

```
ci/results/
├── ci_report.json          # 汇总报告
├── perf_results.json       # 性能数据
├── acc_results.json        # 精度数据
├── ops_results.json        # 算子测试结果
├── forward_results.json    # forward测试结果
├── build.log               # 编译日志
└── *.log                   # 其他原始日志
```

### ci_report.json 结构

```json
{
  "pipeline": "megakernel_ci",
  "timestamp": "...",
  "status": "completed",
  "build_status": "success",
  "config": { "tp": 4, ... },
  "perf": { "perf_results": [...] },
  "acc": { "acc_results": [...] },
  "ops": { "ops_results": [...] },
  "forward": { "forward_results": [{ "status": "PASS", "duration_ms": 123 }] }
}
```

查看报告：

```bash
# 查看整体状态
jq -r '.status' ci/results/ci_report.json

# 查看完整表格
bash ci/stats.sh ci/results/ci_report.json
```

## 附录

### CI 异常处理

```bash
# 进入容器查看进程
docker exec -it mega_ci bash
ps aux | grep ci
ps aux | grep pipeline
ps aux | grep sglang

# 确认后手动杀
pkill -f pipeline.sh
pkill -f sglang
```

### CI环境搭建

```bash
docker pull swr.cn-southwest-2.myhuaweicloud.com/base_image/dockerhub/lmsysorg/sglang:cann8.5.0-a3-B131
# docker load -i sglang-cann8.5.0-a3-B131.tar
docker tag swr.cn-southwest-2.myhuaweicloud.com/base_image/dockerhub/lmsysorg/sglang:cann8.5.0-a3-B131 sglang:cann8.5.0-a3-B131

docker run -itd --shm-size=16g --privileged=true --net=host \
  -v /home:/home \
  -v /mnt:/mnt \
  -v /data2/mega_ci:/data2/mega_ci \
  -v /var/queue_schedule:/var/queue_schedule \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /usr/local/sbin:/usr/local/sbin \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware \
  --device=/dev/davinci_manager:/dev/davinci_manager \
  --device=/dev/hisi_hdc:/dev/hisi_hdc \
  --entrypoint=bash \
  --name mega_ci \
  sglang:cann8.5.0-a3-B131

docker exec -it mega_ci bash

# 安装依赖
apt update
apt install bc sshpass -y
cd /workspace \
  && curl -L -x $http_proxy \
    https://raw.gitcode.com/cann/shmem/archive/refs/heads/v1.5.0.rc1.zip \
    -o shmem_v1.5.0.rc1.zip \
  && unzip -q shmem_v1.5.0.rc1.zip \
  && cd shmem-v1.5.0.rc1 \
  && bash scripts/build.sh \
  && cd install/aarch64 \
  && bash ./SHMEM_1.0.0_linux-aarch64.run --install \
  && cd /workspace \
  && rm -rf shmem-v1.5.0.rc1 shmem_v1.5.0.rc1.zip
```
