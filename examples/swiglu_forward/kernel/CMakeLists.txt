function(build_swiglu_forward target_name install_path)
set(SWIGLU_KERNEL_SRC ${MK_SOURCE_DIR}/examples/swiglu_forward/kernel/swiglu_forward.cpp)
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

set(SWIGLU_KERNEL_OBJ ${MOE_TEST_BUILD_DIR}/${target_name}.o)
add_custom_target(build_${target_name} ALL
        COMMAND ${CCEC} ${SWIGLU_KERNEL_FLAGS} ${SWIGLU_KERNEL_INCLUDE_DIR} -o ${SWIGLU_KERNEL_OBJ} ${SWIGLU_KERNEL_SRC}
        WORKING_DIRECTORY ${MOE_TEST_BUILD_DIR}
)

install(FILES ${SWIGLU_KERNEL_OBJ}
        DESTINATION ${MK_OUTPUT_DIR}/${install_path}
)
ENDFUNCTION()