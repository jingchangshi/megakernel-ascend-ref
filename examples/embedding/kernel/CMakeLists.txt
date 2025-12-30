function(build_embedding target_name install_path)
set(GATHER_KERNEL_SRC ${MK_SOURCE_DIR}/examples/embedding/kernel/gather_v2.cpp)
set(GATHER_KERNEL_FLAGS
        -c
        -O2
        -g
        -x cce
        -std=c++17
        --cce-aicore-only
        --cce-aicore-arch=dav-c220-vec
        --cce-enable-print
)

set(GATHER_KERNEL_INCLUDE_DIR
        -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw
        -I${ASCEND_TOOLKIT_HOME}/acllib/include
        -I${ASCEND_TOOLKIT_HOME}/
        -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/impl
        -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/interface
        -I${CATLASS_MK_SRC_DIR}/3rdparty/catlass/include
        -I${CATLASS_MK_SRC_DIR}/tileops/basic_matmul_tile
)

set(GATHER_KERNEL_OBJ ${EMB_BUILD_DIR}/${target_name}.o)
add_custom_target(build_${target_name} ALL
        COMMAND ${CCEC} ${GATHER_KERNEL_FLAGS} ${GATHER_KERNEL_INCLUDE_DIR} -o ${GATHER_KERNEL_OBJ} ${GATHER_KERNEL_SRC}
        WORKING_DIRECTORY ${EMB_BUILD_DIR}
)

install(FILES ${GATHER_KERNEL_OBJ}
        DESTINATION ${MK_OUTPUT_DIR}/${install_path}
)
ENDFUNCTION()