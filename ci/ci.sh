#!/bin/bash
# ============================================================================
# usage:
#   cp to /data2/mega_ci/megakernel.tar.gz
#   bash /data2/mega_ci/ci.sh
#
# PR trigger
#   -> tar -czf megakernel_inside.tar.gz megakernel
#   -> tar -czf megakernel.tar.gz megakernel_inside.tar.gz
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
for d in $(ls -d /data2/mega_ci/ci-* 2>/dev/null | sort -r | tail -n +5); do
    rm -rf "$d/megakernel" "$d"/*.tar.gz 2>/dev/null || true
done

WORKSPACE="/data2/mega_ci/ci-$(date +"%F-%H-%M-%S-%N")"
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

if npu-smi info -t board -i 0 2>/dev/null | grep -q "Ascend950"; then
    CI_PLATFORM="A5"
else
    CI_PLATFORM="A3"
fi
echo "CI_PLATFORM=${CI_PLATFORM}"

select_devices() {
    local -a d
    if [[ "$CI_PLATFORM" == "A5" ]]; then
        for i in 3 2 1 0; do
            npu-smi info -t proc-mem -i $i 2>/dev/null | grep -q "Process id" || {
                echo "$i" && return 0
            }
        done
    else
        for i in 4 3 7 6 5 2 1 0; do
            for c in 0 1; do
                npu-smi info -t proc-mem -i $i -c $c 2>/dev/null | grep -q "Process id" || {
                    d+=($((i*2+c)))
                    ((${#d[@]}==2)) && echo "${d[0]},${d[1]}" && return 0
                }
            done
        done
    fi
    echo "无卡可用" >&2; return 1
}

DEVICE_IDS=$(select_devices) || exit 1
TP=$(echo "$DEVICE_IDS" | tr ',' '\n' | wc -l)
echo "TP=${TP} DEVICE_IDS=${DEVICE_IDS}"

rm -rf 3rdparty/catlass
cp -r /data2/mega_ci/_deps/catlass-b50cad688e03281c9281e421edd01369b6dd2144 3rdparty/catlass
if [[ "$CI_PLATFORM" == "A5" ]]; then
    rm -rf 3rdparty/catlass_a5
    cp -r /data2/mega_ci/_deps/catlass-1e0503c9f1cfd1098ab9d529b7eb7173a1df1bb8 3rdparty/catlass_a5
    cp -r /data2/mega_ci/_deps/op_data/* examples/operators/
fi

if [[ "$CI_PLATFORM" == "A5" ]]; then
    PIPELINE_STEPS="build ops"
else
    PIPELINE_STEPS="build ops forward"
fi
echo "PIPELINE_STEPS=${PIPELINE_STEPS}"

mkdir -p "${WORKSPACE}/results"

docker exec \
    mega_ci bash -c '
        cd "$1/megakernel" && bash ci/pipeline.sh tp="$2" deviceid="$3" $4 2>&1 | tee "$1/results/run.log"
    ' bash "$WORKSPACE" "${TP}" "${DEVICE_IDS}" "${PIPELINE_STEPS}"

if [[ -f "${WORKSPACE}/results/ci_report.json" ]]; then
    echo -e "\n==================== 统计报告 ===================="
    bash ci/stats.sh "${WORKSPACE}/results/ci_report.json" | tee "${WORKSPACE}/results/stats.txt"
    echo "统计表格已保存到 ${WORKSPACE}/results/stats.txt"
fi

echo "$(date +"%F-%H-%M-%S") 完成，工作目录: ${WORKSPACE}"

jq -e '.status == "completed"' "${WORKSPACE}/results/ci_report.json" >/dev/null || exit 1
