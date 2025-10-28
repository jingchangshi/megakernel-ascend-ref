function(build_group_matmul target_name install_path)
set(GROUPED_MATMUL_KERNEL_SRC ${MK_SOURCE_DIR}/examples/grouped_matmul/tiled_grouped_matmul_op.cpp)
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

set(GROUPED_MATMUL_KERNEL_OBJ ${MOE_TEST_BUILD_DIR}/${target_name}.o)
add_custom_target(build_${target_name} ALL
        COMMAND ${CCEC} ${GROUPED_MATMUL_KERNEL_FLAGS} ${GROUPED_MATMUL_KERNEL_INCLUDE_DIR} -o ${GROUPED_MATMUL_KERNEL_OBJ} ${GROUPED_MATMUL_KERNEL_SRC}
        WORKING_DIRECTORY ${MOE_TEST_BUILD_DIR}
)

install(FILES ${GROUPED_MATMUL_KERNEL_OBJ}
        DESTINATION ${MK_OUTPUT_DIR}/${install_path}
)

ENDFUNCTION()