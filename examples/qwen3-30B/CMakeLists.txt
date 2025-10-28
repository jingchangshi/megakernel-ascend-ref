set(MOE_CB_SRC ${MK_SOURCE_DIR}/src/cb.cpp)

add_library(qwen3-30B_cb SHARED ${MOE_CB_SRC})

install(TARGETS qwen3-30B_cb
    LIBRARY DESTINATION ${MK_OUTPUT_DIR}/examples/qwen3-30B
)

set(MOE_TEST_SRC
        ${MK_SOURCE_DIR}/examples/qwen3-30B/main.cpp
        ${MK_SOURCE_DIR}/examples/qwen3-30B/moe_init_routing/tiling/*
        ${MK_SOURCE_DIR}/examples/qwen3-30B/moe_compute_expert_tokens/tiling/*
        ${MK_SOURCE_DIR}/examples/qwen3-30B/swiglu_forward/tiling/*
        ${MK_SOURCE_DIR}/examples/qwen3-30B/moe_finalize_routing_v2/tiling/*
        ${MK_SOURCE_DIR}/examples/qwen3-30B/moe_gating_topk_softmax/tiling/*
        ${MK_SOURCE_DIR}/examples/qwen3-30B/attn_gqa/tiling/*
        ${MK_SOURCE_DIR}/examples/qwen3-30B/op/*
        ${MK_SOURCE_DIR}/examples/qwen3-30B/fai/fai_tiling.cpp
        #${MK_SOURCE_DIR}/examples/moe_init_routing/v35/*
)
set(MOE_TEST_FLAGS
    -O2
    -g
    -x cce
    -std=c++17
    --cce-aicore-arch=dav-c220-vec
)

set(MOE_TEST_INCLUDE_DIR
        -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include
        -I${ASCEND_TOOLKIT_HOME}/tools/tikicpulib/lib/include
        -I${MK_INCLUDE_DIR}
        -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/experiment/msprof
        -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/aclnn/opdev
        -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/aclnn
        -I${MK_SOURCE_DIR}/examples/qwen3-30B/common
        -I${MK_SOURCE_DIR}/examples/qwen3-30B/op
        -I${MK_SOURCE_DIR}/examples/qwen3-30B/fai
)

set(MOE_TEST_LINK_DIR
        -L${ASCEND_TOOLKIT_HOME}/aarch64-linux/lib64
        -L${MK_OUTPUT_DIR}/lib
        -L/usr/local/Ascend/driver/lib64/common/
)

set(MOE_TEST_LINK_LIBRARIES
        -lascendcl -lruntime -lmega -lstdc++ -lnnopbase -lm
        -lplatform -ltiling_api -lregister -lascendalog -lsecurec
)

set(MOE_TEST_EXE test_qwen3_30B)
set(MOE_TEST_BUILD_DIR ${MK_BUILD_DIR}/examples/qwen3-30B)

add_custom_target(build_test_qwen3-30B ALL
    COMMAND ${CCEC} ${MOE_TEST_FLAGS} ${MOE_TEST_INCLUDE_DIR} ${MOE_TEST_LINK_DIR}
            ${MOE_TEST_LINK_LIBRARIES} -o ${MOE_TEST_EXE} ${MOE_TEST_SRC}
    WORKING_DIRECTORY ${MOE_TEST_BUILD_DIR}
)

add_dependencies(build_test_qwen3-30B build_libmega)

install(PROGRAMS ${MOE_TEST_BUILD_DIR}/${MOE_TEST_EXE}
        DESTINATION ${MK_OUTPUT_DIR}/examples/qwen3-30B
)

# moe_init_routing 算子

set(MOE_INIT_KERNEL_SRC ${MK_SOURCE_DIR}/examples/qwen3-30B/moe_init_routing/moe_init_routing_apt.cpp)

set(MOE_INIT_KERNEL_FLAGS
        -c
        -O2
        -g
        -x cce
        -std=c++17
        --cce-aicore-only
        --cce-aicore-arch=dav-c220-vec
)

set(MOE_INIT_KERNEL_INCLUDE_DIR
        -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw
        -I${ASCEND_TOOLKIT_HOME}/acllib/include
        -I${ASCEND_TOOLKIT_HOME}/
        -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/impl
        -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/interface
        -I${MK_SOURCE_DIR}/examples/qwen3-30B/moe_init_routing/kernel/
        -I${MK_SOURCE_DIR}/examples/qwen3-30B/moe_init_routing/tiling/
        -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/aclnn/opdev
        -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/aclnn
)

set(MOE_INIT_KERNEL_OBJ ${MOE_TEST_BUILD_DIR}/moe_init_routing.o)
add_custom_target(build_moe_init_routing ALL
        COMMAND ${CCEC} ${MOE_INIT_KERNEL_FLAGS} ${MOE_INIT_KERNEL_INCLUDE_DIR} -o ${MOE_INIT_KERNEL_OBJ} ${MOE_INIT_KERNEL_SRC}
        WORKING_DIRECTORY ${MOE_TEST_BUILD_DIR}
)

install(FILES ${MOE_INIT_KERNEL_OBJ}
        DESTINATION ${MK_OUTPUT_DIR}/examples/qwen3-30B
)

#moe_compute_expert_tokens 算子

set(MOE_COMPUTE_EXPERT_TOKENS_KERNEL_SRC ${MK_SOURCE_DIR}/examples/qwen3-30B/moe_compute_expert_tokens/kernel/moe_compute_expert_tokens.cpp)
set(MOE_COMPUTE_EXPERT_TOKENS_KERNEL_FLAGS
        -c
        -O2
        -g
        -x cce
        -std=c++17
        --cce-aicore-only
        --cce-aicore-arch=dav-c220-vec
        --cce-enable-print
)

set(MOE_COMPUTE_EXPERT_TOKENS_KERNEL_INCLUDE_DIR
        -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw
        -I${ASCEND_TOOLKIT_HOME}/acllib/include
        -I${ASCEND_TOOLKIT_HOME}/
        -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/impl
        -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/interface
        -I${CATLASS_MK_SRC_DIR}/3rdparty/catlass/include
)

set(MOE_COMPUTE_EXPERT_TOKENS_KERNEL_OBJ ${MOE_TEST_BUILD_DIR}/moe_compute_expert_tokens.o)
add_custom_target(build_tile_moe_compute_expert_tokens_op ALL
        COMMAND ${CCEC} ${MOE_COMPUTE_EXPERT_TOKENS_KERNEL_FLAGS} ${MOE_COMPUTE_EXPERT_TOKENS_KERNEL_INCLUDE_DIR} -o ${MOE_COMPUTE_EXPERT_TOKENS_KERNEL_OBJ} ${MOE_COMPUTE_EXPERT_TOKENS_KERNEL_SRC}
        WORKING_DIRECTORY ${MOE_TEST_BUILD_DIR}
)

install(FILES ${MOE_COMPUTE_EXPERT_TOKENS_KERNEL_OBJ}
        DESTINATION ${MK_OUTPUT_DIR}/examples/qwen3-30B
)

# grouped matmul
set(GROUPED_MATMUL_KERNEL_SRC ${MK_SOURCE_DIR}/examples/qwen3-30B/grouped_matmul/tiled_grouped_matmul_op.cpp)
set(GROUPED_MATMUL_KERNEL_FLAGS
    -c
    -O2
    -g
    -x cce
    -std=c++17
    --cce-aicore-only
    --cce-aicore-arch=dav-c220-cube
)

set(CATLASS_MK_SRC_DIR ${3RDPARTY_SRD_DIR}/test/tileops)
set(GROUPED_MATMUL_KERNEL_INCLUDE_DIR
    -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw
    -I${ASCEND_TOOLKIT_HOME}/acllib/include
    -I${ASCEND_TOOLKIT_HOME}/
    -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/impl
    -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/interface
    -I${CATLASS_MK_SRC_DIR}/3rdparty/catlass/include
)

set(GROUPED_MATMUL_KERNEL_OBJ ${MOE_TEST_BUILD_DIR}/tiled_grouped_matmul_op.o)
add_custom_target(build_tiled_grouped_matmul_op ALL
    COMMAND ${CCEC} ${GROUPED_MATMUL_KERNEL_FLAGS} ${GROUPED_MATMUL_KERNEL_INCLUDE_DIR} -o ${GROUPED_MATMUL_KERNEL_OBJ} ${GROUPED_MATMUL_KERNEL_SRC}
    WORKING_DIRECTORY ${MOE_TEST_BUILD_DIR}
)

install(FILES ${GROUPED_MATMUL_KERNEL_OBJ}
    DESTINATION ${MK_OUTPUT_DIR}/examples/qwen3-30B/
)

#swiglu op

set(SWIGLU_KERNEL_SRC ${MK_SOURCE_DIR}/examples/qwen3-30B/swiglu_forward/kernel/swiglu_forward.cpp)
set(SWIGLU_KERNEL_FLAGS
        -c
        -O2
        -g
        -x cce
        -std=c++17
        --cce-aicore-only
#        --cce-aicore-arch=dav-c220-cube
        --cce-aicore-arch=dav-c220-vec
        --cce-enable-print
)

set(SWIGLU_KERNEL_INCLUDE_DIR
        -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw
        -I${ASCEND_TOOLKIT_HOME}/acllib/include
        -I${ASCEND_TOOLKIT_HOME}/
        -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/impl
        -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/interface
        -I${CATLASS_MK_SRC_DIR}/3rdparty/catlass/include
        -I${CATLASS_MK_SRC_DIR}/tileops/basic_matmul_tile
)

set(SWIGLU_KERNEL_OBJ ${MOE_TEST_BUILD_DIR}/swiglu_forward.o)
add_custom_target(build_tile_swiglu_op ALL
        COMMAND ${CCEC} ${SWIGLU_KERNEL_FLAGS} ${SWIGLU_KERNEL_INCLUDE_DIR} -o ${SWIGLU_KERNEL_OBJ} ${SWIGLU_KERNEL_SRC}
        WORKING_DIRECTORY ${MOE_TEST_BUILD_DIR}
)

install(FILES ${SWIGLU_KERNEL_OBJ}
        DESTINATION ${MK_OUTPUT_DIR}/examples/qwen3-30B
)

#Moe_finalize_routing_v2 op
set(MOE_FINAL_ROUTING_SRC ${MK_SOURCE_DIR}/examples/qwen3-30B/moe_finalize_routing_v2/kernel/moe_finalize_routing_v2.cpp)
set(MOE_FINAL_ROUTING_FLAGS
    -c 
    -O2
    -g 
    -x cce 
    -std=c++17
    --cce-aicore-only
    --cce-aicore-arch=dav-c220-vec
)

set(MOE_FINAL_ROUTING_INCLUDE_DIR
    -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw
    -I${ASCEND_TOOLKIT_HOME}/acllib/include
    -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/impl
    -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/interface
)

set(MOE_FINAL_ROUTING_OBJ ${MOE_TEST_BUILD_DIR}/moe_finalize_routing_demo.o)
add_custom_target(build_moe_final_routing_op ALL
    COMMAND ${CCEC} ${MOE_FINAL_ROUTING_FLAGS} ${MOE_FINAL_ROUTING_INCLUDE_DIR} -o ${MOE_FINAL_ROUTING_OBJ} ${MOE_FINAL_ROUTING_SRC}
    WORKING_DIRECTORY ${MOE_TEST_BUILD_DIR}
)

install(FILES ${MOE_FINAL_ROUTING_OBJ}
    DESTINATION ${MK_OUTPUT_DIR}/examples/qwen3-30B
)

# gate op
set(PROJ_KERNEL_SRC ${MK_SOURCE_DIR}/examples/qwen3-30B/ffn/kernels/tiled_matmul_op.cpp)
set(PROJ_KERNEL_FLAGS
        -c
        -O2
        -g
        -x cce
        -std=c++17
        --cce-aicore-only
        --cce-aicore-arch=dav-c220-cube
        --cce-enable-print
)

set(PROJ_KERNEL_INCLUDE_DIR
        -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw
        -I${ASCEND_TOOLKIT_HOME}/acllib/include
        -I${ASCEND_TOOLKIT_HOME}/
        -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/impl
        -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/interface
        -I${CATLASS_MK_SRC_DIR}/3rdparty/catlass/include
        -I${CATLASS_MK_SRC_DIR}/tileops/basic_matmul_tile
)

set(PROJ_KERNEL_OBJ ${MOE_TEST_BUILD_DIR}/tile_up_proj_op.o)
add_custom_target(build_tiled_up_proj_op ALL
        COMMAND ${CCEC} ${PROJ_KERNEL_FLAGS} ${PROJ_KERNEL_INCLUDE_DIR} -o ${PROJ_KERNEL_OBJ} ${PROJ_KERNEL_SRC}
        WORKING_DIRECTORY ${MOE_TEST_BUILD_DIR}
)

install(FILES ${PROJ_KERNEL_OBJ}
        DESTINATION ${MK_OUTPUT_DIR}/examples/qwen3-30B
)

# gating_topk_softmax

set(MOE_GATING_TOPK_SOFTMAX_KERNEL_SRC ${MK_SOURCE_DIR}/examples/qwen3-30B/moe_gating_topk_softmax/kernel/moe_gating_topk_softmax.cpp)
set(MOE_GATING_TOPK_SOFTMAX_KERNEL_FLAGS
        -c
        -O2
        -g
        -x cce
        -std=c++17
        --cce-aicore-only
#        --cce-aicore-arch=dav-c220-cube
        --cce-aicore-arch=dav-c220-vec
        --cce-enable-print
)

set(MOE_GATING_TOPK_SOFTMAX_KERNEL_INCLUDE_DIR
        -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw
        -I${ASCEND_TOOLKIT_HOME}/acllib/include
        -I${ASCEND_TOOLKIT_HOME}/
        -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/impl
        -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/interface
        -I${CATLASS_MK_SRC_DIR}/3rdparty/catlass/include
        -I${CATLASS_MK_SRC_DIR}/tileops/basic_matmul_tile
)

set(MOE_GATING_TOPK_SOFTMAX_KERNEL_OBJ ${MOE_TEST_BUILD_DIR}/moe_gating_topk_softmax.o)
add_custom_target(build_tile_moe_gating_topk_softmax_op ALL
        COMMAND ${CCEC} ${MOE_GATING_TOPK_SOFTMAX_KERNEL_FLAGS} ${MOE_GATING_TOPK_SOFTMAX_KERNEL_INCLUDE_DIR} -o ${MOE_GATING_TOPK_SOFTMAX_KERNEL_OBJ} ${MOE_GATING_TOPK_SOFTMAX_KERNEL_SRC}
        WORKING_DIRECTORY ${MOE_TEST_BUILD_DIR}
)

install(FILES ${MOE_GATING_TOPK_SOFTMAX_KERNEL_OBJ}
        DESTINATION ${MK_OUTPUT_DIR}/examples/qwen3-30B
)

# add_rms_norm op

set(ADD_RMS_NORM_SRC ${MK_SOURCE_DIR}/examples/qwen3-30B/add_rms_norm/kernel/add_rms_norm.cpp)
set(ADD_RMS_NORM_FLAGS
        -c
        -O2
        -g
        -x cce
        -std=c++17
        --cce-aicore-only
        --cce-aicore-arch=dav-c220-vec
)

set(ADD_RMS_NORM_INCLUDE_DIR
        -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw
        -I${ASCEND_TOOLKIT_HOME}/acllib/include
        -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/impl
        -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/interface
)

set(ADD_RMS_NORM_OBJ ${MOE_TEST_BUILD_DIR}/add_rms_norm_op.o)
add_custom_target(build_add_rms_norm_op ALL
        COMMAND ${CCEC} ${ADD_RMS_NORM_FLAGS} ${ADD_RMS_NORM_INCLUDE_DIR} -o ${ADD_RMS_NORM_OBJ} ${ADD_RMS_NORM_SRC}
        WORKING_DIRECTORY ${MOE_TEST_BUILD_DIR}
)

install(FILES ${ADD_RMS_NORM_OBJ}
        DESTINATION ${MK_OUTPUT_DIR}/examples/qwen3-30B
)

set(NORMROPE_KERNEL_SRC 
        ${MK_SOURCE_DIR}/examples/qwen3-30B/attn_gqa/kernel/tiled_rope.cpp)
set(NORMROPE_KERNEL_FLAGS
        -c
        -O2
        -g
        -x cce
        -std=c++17
        --cce-aicore-only
        --cce-aicore-arch=dav-c220-vec
        --cce-enable-print
)

set(ATTN_KERNEL_INCLUDE_DIR
        -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw
        -I${ASCEND_TOOLKIT_HOME}/acllib/include
        -I${ASCEND_TOOLKIT_HOME}/
        -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/impl
        -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/interface
        -I${CATLASS_MK_SRC_DIR}/3rdparty/catlass/include
)

set(NORMROPE_KERNEL_OBJ ${MOE_TEST_BUILD_DIR}/norm_rope.o)
add_custom_target(build_tile_norm_rope_op ALL
        COMMAND ${CCEC} ${NORMROPE_KERNEL_FLAGS} ${ATTN_KERNEL_INCLUDE_DIR} -o ${NORMROPE_KERNEL_OBJ} ${NORMROPE_KERNEL_SRC}
        WORKING_DIRECTORY ${MOE_TEST_BUILD_DIR}
)

install(FILES ${NORMROPE_KERNEL_OBJ}
        DESTINATION ${MK_OUTPUT_DIR}/examples/qwen3-30B
)

set(RESHAPE_CACHE_KERNEL_SRC ${MK_SOURCE_DIR}/examples/qwen3-30B/attn_gqa/kernel/tiled_reshape_and_cache_nd.cpp)
set(RESHAPE_CACHE_KERNEL_FLAGS
        -c
        -O2
        -g
        -x cce
        -std=c++17
        --cce-aicore-only
        --cce-aicore-arch=dav-c220-vec
        --cce-enable-print
)

set(RESHAPE_CACHE_KERNEL_OBJ ${MOE_TEST_BUILD_DIR}/reshape_cache.o)
add_custom_target(build_tile_reshape_cache_op ALL
        COMMAND ${CCEC} ${RESHAPE_CACHE_KERNEL_FLAGS} ${ATTN_KERNEL_INCLUDE_DIR} -o ${RESHAPE_CACHE_KERNEL_OBJ} ${RESHAPE_CACHE_KERNEL_SRC}
        WORKING_DIRECTORY ${MOE_TEST_BUILD_DIR}
)

install(FILES ${RESHAPE_CACHE_KERNEL_OBJ}
        DESTINATION ${MK_OUTPUT_DIR}/examples/qwen3-30B
)

set(FAI_KERNEL_SRC ${MK_SOURCE_DIR}/examples/qwen3-30B/attn_gqa/kernel/tiled_fai_op.cpp)
set(FAI_KERNEL_FLAGS
        -c
        -O2
        -g
        -x cce
        -std=c++17
        --cce-aicore-only
        --cce-aicore-arch=dav-c220
        --cce-enable-print
)

set(FAI_KERNEL_OBJ ${MOE_TEST_BUILD_DIR}/tiled_fai_op.o)
add_custom_target(build_fai ALL
        COMMAND ${CCEC} ${FAI_KERNEL_FLAGS} ${ATTN_KERNEL_INCLUDE_DIR} -o ${FAI_KERNEL_OBJ} ${FAI_KERNEL_SRC}
        WORKING_DIRECTORY ${MOE_TEST_BUILD_DIR}
)

install(FILES ${FAI_KERNEL_OBJ}
        DESTINATION ${MK_OUTPUT_DIR}/examples/qwen3-30B
)

# rms_norm op

set(RMS_NORM_SRC ${MK_SOURCE_DIR}/examples/qwen3-30B/rms_norm/kernel/rms_norm.cpp)
set(RMS_NORM_FLAGS
    -c 
    -O2
    -g 
    -x cce 
    -std=c++17
    --cce-aicore-only
    --cce-aicore-arch=dav-c220-vec
)

set(RMS_NORM_INCLUDE_DIR
    -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw
    -I${ASCEND_TOOLKIT_HOME}/acllib/include
    -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/impl
    -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/interface
)

set(RMS_NORM_OBJ ${MOE_TEST_BUILD_DIR}/rms_norm_op.o)
add_custom_target(build_rms_norm_op ALL
    COMMAND ${CCEC} ${RMS_NORM_FLAGS} ${RMS_NORM_INCLUDE_DIR} -o ${RMS_NORM_OBJ} ${RMS_NORM_SRC}
    WORKING_DIRECTORY ${MOE_TEST_BUILD_DIR}
)

install(FILES ${RMS_NORM_OBJ}
    DESTINATION ${MK_OUTPUT_DIR}/examples/qwen3-30B
)