#!/bin/bash
# 30 01 07 07 * /usr/bin/docker exec mega_dev_cl bash /home/c00959233/ci/job.sh build perf
# 30 02 07 07 * /usr/bin/docker exec mega_dev_cl bash /home/c00959233/ci/job.sh build acc
# 30 03 07 07 * /usr/bin/docker exec mega_dev_cl bash /home/c00959233/ci/job.sh build op
# 30 04 07 07 * /usr/bin/docker exec mega_dev_cl bash /home/c00959233/ci/job.sh build

# docker cp megakernel-xxx.zip container_name:/workspace/

export RUN_ID="$(date +"%F-%H-%M-%S")"
export WORKSPACE="/workspace/${RUN_ID}"
mkdir -p "${WORKSPACE}"
cd "${WORKSPACE}"

#unzip -q /workspace/megakernel-mega_rebuild-787111.zip
unzip -q /home/c00959233/megakernel-br_personal-mega_ut-aec553.zip # tmp
unzip -q /workspace/sglang_npu-sglang_with_mega_rebuild.zip

#cd megakernel-mega_rebuild # tmp
cd megakernel-br_personal-mega_ut # tmp
cp /home/c00959233/ci . -r # temp

export SGLANG_NPU_DIR="${WORKSPACE}/sglang_npu-sglang_with_mega_rebuild"
bash ci/pipeline.sh tp=4 deviceid=12,13,14,15 "$@" 2>&1 | tee "${WORKSPACE}/run.log"
