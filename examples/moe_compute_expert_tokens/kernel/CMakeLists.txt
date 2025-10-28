function(build_moe_compute_expert_tokens target_name install_path)
set(MOE_COMPUTE_EXPERT_TOKENS_KERNEL_SRC ${MK_SOURCE_DIR}/examples/moe_compute_expert_tokens/kernel/moe_compute_expert_tokens.cpp)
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

set(MOE_COMPUTE_EXPERT_TOKENS_KERNEL_OBJ ${MOE_TEST_BUILD_DIR}/${target_name}.o)
add_custom_target(build_${target_name} ALL
        COMMAND ${CCEC} ${MOE_COMPUTE_EXPERT_TOKENS_KERNEL_FLAGS} ${MOE_COMPUTE_EXPERT_TOKENS_KERNEL_INCLUDE_DIR} -o ${MOE_COMPUTE_EXPERT_TOKENS_KERNEL_OBJ} ${MOE_COMPUTE_EXPERT_TOKENS_KERNEL_SRC}
        WORKING_DIRECTORY ${MOE_TEST_BUILD_DIR}
)

install(FILES ${MOE_COMPUTE_EXPERT_TOKENS_KERNEL_OBJ}
        DESTINATION ${MK_OUTPUT_DIR}/${install_path}
)


ENDFUNCTION()