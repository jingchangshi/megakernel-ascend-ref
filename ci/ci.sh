#!/bin/bash
# ============================================================================
# usage:
#   cp to /data2/mega_ci/megakernel.tar.gz
#   bash /data2/mega_ci/ci.sh
#
# PR trigger
#   -> tar -czf megakernel_inside.tar.gz megakernel
#   -> tar -czf megakernel_inside.tar.gz megakernel.tar.gz
#   -> scp -r megakernel.tar.gz root@61.47.17.186:/data2/mega_ci/
#   -> ssh root@61.47.17.186 'sh -x /data2/mega_ci/ci.sh'
# ============================================================================

set -euo pipefail

LOCK_TIMEOUT=1000
LOCKFILE="/data2/mega_ci/ci.lock"
echo "等待最多1000秒"
exec 200>"$LOCKFILE"
if ! flock -w "$LOCK_TIMEOUT" 200; then
    echo "$(date +"%F-%H-%M-%S") [ERROR] 超时，另一个CI任务仍在运行"
    exit 1
fi

echo "清理旧 workspace..."
ls -d /data2/mega_ci/job-* 2>/dev/null | sort -r | tail -n +20 | xargs -r rm -rf

export WORKSPACE="/data2/mega_ci/job-$(date +"%F-%H-%M-%S-%N")"
echo "WORKSPACE=${WORKSPACE}"
mkdir -p "${WORKSPACE}"
cd "${WORKSPACE}"

mv /data2/mega_ci/megakernel.tar.gz .
tar -xzmf megakernel.tar.gz
ls -l
tar -xzmf megakernel_inside.tar.gz
ls -l

cd megakernel
ls -l

if [[ ! -d ci ]]; then
    echo "缺少 ci 目录，脚本退出"
    exit 0
fi

rm -rf 3rdparty/catlass
cp -r /data2/mega_ci/_deps/catlass-b50cad688e03281c9281e421edd01369b6dd2144 3rdparty/catlass

docker exec \
    -e SGLANG_NPU_DIR="/data2/mega_ci/_deps/sglang_npu-sglang_with_mega_rebuild" \
    mega_ci bash -c '
    cd "$1/megakernel" && bash ci/pipeline.sh tp=4 deviceid=12,13,14,15 build ops forward 2>&1 | tee "$1/run.log"
' bash "$WORKSPACE"

if [[ -f ci/results/ci_report.json ]]; then
    echo -e "\n==================== 统计报告 ===================="
    bash ci/stats.sh ci/results/ci_report.json | tee ci/results/stats.txt
    echo "统计表格已保存到 ci/results/stats.txt"
fi

echo "$(date +"%F-%H-%M-%S") 完成，工作目录: ${WORKSPACE}"

jq -e '.status == "completed"' ci/results/ci_report.json >/dev/null || exit 1
