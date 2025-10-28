function(build_moe_init_routing target_name install_path)
set(MOE_INIT_KERNEL_SRC ${MK_SOURCE_DIR}/examples/moe_init_routing/moe_init_routing_apt.cpp)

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
        -I${MK_SOURCE_DIR}/examples/moe_init_routing/kernel/
        -I${MK_SOURCE_DIR}/examples/moe_init_routing/tiling/
        -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/aclnn/opdev
        -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/aclnn
)

set(MOE_INIT_KERNEL_OBJ ${MOE_TEST_BUILD_DIR}/${target_name}.o)
add_custom_target(build_${target_name} ALL
        COMMAND ${CCEC} ${MOE_INIT_KERNEL_FLAGS} ${MOE_INIT_KERNEL_INCLUDE_DIR} -o ${MOE_INIT_KERNEL_OBJ} ${MOE_INIT_KERNEL_SRC}
        WORKING_DIRECTORY ${MOE_TEST_BUILD_DIR}
)

install(FILES ${MOE_INIT_KERNEL_OBJ}
        DESTINATION ${MK_OUTPUT_DIR}/${install_path}
)
ENDFUNCTION()