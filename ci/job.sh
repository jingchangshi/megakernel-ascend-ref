#!/bin/bash
# ============================================================================
# usage:
#   bash ci/job.sh [build perf|acc|ops|forward|profile]
#
# crontab trigger
# 30 01 07 07 * bash /data2/mega_ci/job.sh build perf
# 30 02 07 07 * bash /data2/mega_ci/job.sh build acc
# 30 03 07 07 * bash /data2/mega_ci/job.sh build ops
# 30 04 07 07 * bash /data2/mega_ci/job.sh build forward
# 30 05 07 07 * bash /data2/mega_ci/job.sh profile
# 30 06 07 07 * bash /data2/mega_ci/job.sh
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
for d in $(ls -d /data2/mega_ci/job-* 2>/dev/null | sort -r | tail -n +5); do
    rm -rf "$d/megakernel" "$d"/*.tar.gz 2>/dev/null || true
done

WORKSPACE="/data2/mega_ci/job-$(date +"%F-%H-%M-%S-%N")"
echo "WORKSPACE=${WORKSPACE}"
mkdir -p "${WORKSPACE}"
cd "${WORKSPACE}"

SGLANG_REPO="https://szv-open.codehub.huawei.com/innersource/Computing_Technology_Innovation_Hub_G/AI_Infra/sglang_npu.git"
SGLANG_BRANCH="sglang_with_mega_rebuild"
SGLANG_DIR="/data2/mega_ci/_deps/sglang"
echo "更新 sglang 代码 (branch: ${SGLANG_BRANCH})..."
if [[ ! -d "${SGLANG_DIR}" ]]; then
    git clone --depth 1 --single-branch --branch "${SGLANG_BRANCH}" "${SGLANG_REPO}" "${SGLANG_DIR}"
fi
cd "${SGLANG_DIR}"
git fetch --depth 1 origin "${SGLANG_BRANCH}"
git reset --hard FETCH_HEAD
git clean -fd

MEGAKERNEL_REPO="https://szv-open.codehub.huawei.com/innersource/Computing_Technology_Innovation_Hub_G/AI_Infra/megakernel.git"
MEGAKERNEL_BRANCH="mega_rebuild"
MEGAKERNEL_CACHE="/data2/mega_ci/_deps/megakernel"
echo "更新 megakernel 代码 (branch: ${MEGAKERNEL_BRANCH})..."
if [[ ! -d "${MEGAKERNEL_CACHE}" ]]; then
    mkdir -p "${MEGAKERNEL_CACHE}"
    git clone --bare --depth 1 --single-branch --branch "${MEGAKERNEL_BRANCH}" "${MEGAKERNEL_REPO}" "${MEGAKERNEL_CACHE}"
fi
cd "${MEGAKERNEL_CACHE}"
git fetch --depth 1 origin "${MEGAKERNEL_BRANCH}"
git branch -f "${MEGAKERNEL_BRANCH}" FETCH_HEAD
git archive --prefix=megakernel/ "${MEGAKERNEL_BRANCH}" | tar -xf - -C "${WORKSPACE}"

cd "${WORKSPACE}/megakernel"
ls -l

if [[ ! -d ci ]]; then
    echo "缺少 ci 目录，脚本退出"
    exit 0
fi

rm -rf 3rdparty/catlass
cp -r /data2/mega_ci/_deps/catlass-b50cad688e03281c9281e421edd01369b6dd2144 3rdparty/catlass

mkdir -p "${WORKSPACE}/results"

docker exec \
    -e SGLANG_NPU_DIR="${SGLANG_DIR}" \
    mega_ci bash -c '
        cd "$1/megakernel" && bash ci/pipeline.sh tp=4 deviceid=12,13,14,15 "${@:2}" 2>&1 | tee "$1/results/run.log"
    ' bash "$WORKSPACE" "$@"

if [[ -f "${WORKSPACE}/results/ci_report.json" ]]; then
    echo -e "\n==================== 统计报告 ===================="
    bash ci/stats.sh "${WORKSPACE}/results/ci_report.json" | tee "${WORKSPACE}/results/stats.txt"
    echo "统计表格已保存到 ${WORKSPACE}/results/stats.txt"
fi

echo "$(date +"%F-%H-%M-%S") 完成，工作目录: ${WORKSPACE}"

jq -e '.status == "completed"' "${WORKSPACE}/results/ci_report.json" >/dev/null || exit 1
