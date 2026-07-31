.PHONY: all
SHELL:=/usr/bin/bash
SHMEM_HOME_PATH?=$(pwd)/../shmem/install
# Adapt to shmem1.7.0 which use shmem/src as include path
export CPLUS_INCLUDE_PATH=${SHMEM_HOME_PATH}/shmem/src:$CPLUS_INCLUDE_PATH
CANN_DIR?=${ASCEND_HOME_PATH}
DEVICE_ID?=1
NPU_ID?=1
SOC?=A5
ifeq ($(SOC),A5)
	SOC_SUFFIX:=A5
endif
examples:=$(filter-out all_gather_exe all_reduce_exe grouped_matmul%_exe matmul%exe moe%exe swiglu_group%exe,abs_exe add_exe add_rms_norm_exe all_gather_exe all_reduce_exe cumsum_exe dynamic_mx_quant_exe dynamic_quant_v2_exe gather_v2_exe grouped_matmul_w4a8_exe kv_quant_sparse_flash_attention_exe matmulA5_exe matmulA5_fp8_exe matmulA5_w4a8_exe matmul_mxfp8_exe matmul_rope_exe matmul_transpose_exe moe_finalize_routing_v2_exe moe_gating_topk_exe moe_init_routing_v3_exe moe_token_unpermute_exe quant_lightning_indexer_exe rms_norm_dynamic_mxfp8_exe rms_norm_exe rms_norm_rope_scatter_exe swiglu_group_quant_exe)
3rdparty/catlass:
	git submodule update --init --recursive
build_release: 3rdparty/catlass
	CANN_DIR=${CANN_DIR} SHMEM_HOME_PATH=${SHMEM_HOME_PATH} source set_env.sh && ENABLE_PRE_DISPATCH=OFF bash build.sh -c -p ${SOC}
build_debug: 3rdparty/catlass
	CANN_DIR=${CANN_DIR} SHMEM_HOME_PATH=${SHMEM_HOME_PATH} source set_env.sh && ENABLE_PRE_DISPATCH=OFF bash build.sh -c -p ${SOC} -t Debug
build_dump: 3rdparty/catlass
	CANN_DIR=${CANN_DIR} SHMEM_HOME_PATH=${SHMEM_HOME_PATH} source set_env.sh && ENABLE_PRE_DISPATCH=OFF bash build.sh -c -p ${SOC} -t Dump
install_so:
	chmod +w ${CANN_DIR}/opp/built-in/op_impl/aicpu/kernel
	chmod +w ${CANN_DIR}/compat
	chmod +w ${CANN_DIR}/conf/ascend_package_load.ini
	CANN_DIR=${CANN_DIR} SHMEM_HOME_PATH=${SHMEM_HOME_PATH} source set_env.sh && CANN_DIR=${CANN_DIR} SHMEM_HOME_PATH=${SHMEM_HOME_PATH} DEVICE_ID=${DEVICE_ID} NPU_ID=${NPU_ID} bash install.sh
run-%_exe:
	CANN_DIR=${CANN_DIR} SHMEM_HOME_PATH=${SHMEM_HOME_PATH} source set_env.sh && DEVICE_ID=${DEVICE_ID} NPU_ID=${NPU_ID} ./build/examples/operators/$*_exe
run-example: $(examples:%=run-%)

glm_forward:
	CANN_DIR=${CANN_DIR} SHMEM_HOME_PATH=${SHMEM_HOME_PATH} source set_env.sh && python3 examples/models/glm_5_2/test_forward.py --weights synthetic --num_layers 5 --batch-size 8 --device_id 0 --iterations 1
