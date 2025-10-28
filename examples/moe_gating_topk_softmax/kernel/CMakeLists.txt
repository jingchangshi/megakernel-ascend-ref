function(build_moe_gating_topk_softmax target_name install_path)
set(MOE_GATING_TOPK_SOFTMAX_KERNEL_SRC ${MK_SOURCE_DIR}/examples/moe_gating_topk_softmax/kernel/moe_gating_topk_softmax.cpp)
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

set(MOE_GATING_TOPK_SOFTMAX_KERNEL_OBJ ${MOE_TEST_BUILD_DIR}/${target_name}.o)
add_custom_target(build_${target_name} ALL
        COMMAND ${CCEC} ${MOE_GATING_TOPK_SOFTMAX_KERNEL_FLAGS} ${MOE_GATING_TOPK_SOFTMAX_KERNEL_INCLUDE_DIR} -o ${MOE_GATING_TOPK_SOFTMAX_KERNEL_OBJ} ${MOE_GATING_TOPK_SOFTMAX_KERNEL_SRC}
        WORKING_DIRECTORY ${MOE_TEST_BUILD_DIR}
)

install(FILES ${MOE_GATING_TOPK_SOFTMAX_KERNEL_OBJ}
        DESTINATION ${MK_OUTPUT_DIR}/${install_path}
)
ENDFUNCTION()