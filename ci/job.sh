#!/bin/bash
# 30 01 07 07 * /usr/bin/docker exec mega_dev_cl bash /home/c00959233/megakernel/ci/job.sh build perf
# 30 02 07 07 * /usr/bin/docker exec mega_dev_cl bash /home/c00959233/megakernel/ci/job.sh build acc
# 30 03 07 07 * /usr/bin/docker exec mega_dev_cl bash /home/c00959233/megakernel/ci/job.sh build ops
# 30 04 07 07 * /usr/bin/docker exec mega_dev_cl bash /home/c00959233/megakernel/ci/job.sh build forward
# 30 05 07 07 * /usr/bin/docker exec mega_dev_cl bash /home/c00959233/megakernel/ci/job.sh

export SGLANG_NPU_DIR="/workspace/sglang_npu-sglang_with_mega_rebuild"

export WORKSPACE="/workspace/$(date +"%F-%H-%M-%S")"
mkdir -p "${WORKSPACE}"
cd "${WORKSPACE}"

# docker cp megakernel-ea8d78.zip container_name:/workspace/
# git archive --prefix=megakernel/ --output=/workspace/megakernel-ea8d78.zip ea8d78
unzip -q /workspace/megakernel-b9ce0b.zip

cd megakernel
cp -r /home/c00959233/megakernel/ci . # temp
unzip -q /workspace/catlass-b50cad688e03281c9281e421edd01369b6dd2144.zip && rm -rf 3rdparty/catlass && mv catlass-b50cad688e03281c9281e421edd01369b6dd2144 3rdparty/catlass

bash ci/pipeline.sh tp=4 deviceid=12,13,14,15 "$@" 2>&1 | tee "${WORKSPACE}/run.log"

if [[ -f ci/results/ci_report.json ]]; then
    echo -e "\n==================== 统计报告 ===================="
    bash ci/stats.sh ci/results/ci_report.json | tee ci/results/stats.txt
    echo "统计表格已保存到 ci/results/stats.txt"
fi
