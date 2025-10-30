set(MOE_CB_SRC ${MK_SOURCE_DIR}/src/cb.cpp)

add_library(qwen3-30B_cb SHARED ${MOE_CB_SRC})
target_compile_options(qwen3-30B_cb PRIVATE
        -O2
        -DENABLE_PROFILE
)
install(TARGETS qwen3-30B_cb
    LIBRARY DESTINATION ${MK_OUTPUT_DIR}/examples/qwen3-30B
)

set(MOE_TEST_SRC
        ${MK_SOURCE_DIR}/examples/qwen3-30B/main.cpp
        ${MK_SOURCE_DIR}/examples/moe_init_routing/tiling/*
        ${MK_SOURCE_DIR}/examples/moe_compute_expert_tokens/tiling/*
        ${MK_SOURCE_DIR}/examples/swiglu_forward/tiling/*
        ${MK_SOURCE_DIR}/examples/moe_finalize_routing_v2/tiling/*
        ${MK_SOURCE_DIR}/examples/moe_gating_topk_softmax/tiling/*
        ${MK_SOURCE_DIR}/examples/attn_gqa/tiling/*
        ${MK_SOURCE_DIR}/examples/qwen3-30B/op/*
        ${MK_SOURCE_DIR}/examples/fai/fai_tiling.cpp
        #${MK_SOURCE_DIR}/examples/moe_init_routing/v35/*
)
set(MOE_TEST_FLAGS
    -O2
#    -g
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
        -I${MK_SOURCE_DIR}/examples/fai
        -I${MK_SOURCE_DIR}/examples/add_rms_norm/tiling
        -I${MK_SOURCE_DIR}/examples/rms_norm/tiling
        -I${MK_SOURCE_DIR}/examples/attn_gqa/tiling
        -I${MK_SOURCE_DIR}/examples/moe_compute_expert_tokens/tiling
        -I${MK_SOURCE_DIR}/examples/moe_finalize_routing_v2/tiling
        -I${MK_SOURCE_DIR}/examples/moe_gating_topk_softmax/tiling
        -I${MK_SOURCE_DIR}/examples/moe_init_routing/tiling
        -I${MK_SOURCE_DIR}/examples/swiglu_forward/tiling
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
message(STATUS "BUILD_KERNELS = ${BUILD_KERNELS}")
if(BUILD_KERNELS STREQUAL "ON")
    add_subdirectory(kernel)
endif()
