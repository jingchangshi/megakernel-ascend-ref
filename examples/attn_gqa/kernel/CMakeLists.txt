set(ATTN_KERNEL_INCLUDE_DIR
        -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw
        -I${ASCEND_TOOLKIT_HOME}/acllib/include
        -I${ASCEND_TOOLKIT_HOME}/
        -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/impl
        -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/interface
        -I${CATLASS_MK_SRC_DIR}/3rdparty/catlass/include
)
function(build_fai target_name install_path)
set(FAI_KERNEL_SRC ${MK_SOURCE_DIR}/examples/attn_gqa/kernel/tiled_fai_op.cpp)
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

set(FAI_KERNEL_OBJ ${ATTN_BUILD_DIR}/${target_name}.o)
add_custom_target(build_${target_name} ALL
        COMMAND ${CCEC} ${FAI_KERNEL_FLAGS} ${ATTN_KERNEL_INCLUDE_DIR} -o ${FAI_KERNEL_OBJ} ${FAI_KERNEL_SRC}
        WORKING_DIRECTORY ${ATTN_BUILD_DIR}
)

install(FILES ${FAI_KERNEL_OBJ}
        DESTINATION ${MK_OUTPUT_DIR}/${install_path}
)
ENDFUNCTION()

function(build_norm_rope target_name install_path)
set(NORMROPE_KERNEL_SRC
        ${MK_SOURCE_DIR}/examples/attn_gqa/kernel/tiled_rope.cpp)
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

set(NORMROPE_KERNEL_OBJ ${MOE_TEST_BUILD_DIR}/${target_name}.o)
add_custom_target(build_${target_name} ALL
        COMMAND ${CCEC} ${NORMROPE_KERNEL_FLAGS} ${ATTN_KERNEL_INCLUDE_DIR} -o ${NORMROPE_KERNEL_OBJ} ${NORMROPE_KERNEL_SRC}
        WORKING_DIRECTORY ${MOE_TEST_BUILD_DIR}
)

install(FILES ${NORMROPE_KERNEL_OBJ}
        DESTINATION ${MK_OUTPUT_DIR}/${install_path}
)
ENDFUNCTION()

function(build_reshape_cache target_name install_path)
set(RESHAPE_CACHE_KERNEL_SRC ${MK_SOURCE_DIR}/examples/attn_gqa/kernel/tiled_reshape_and_cache_nd.cpp)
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

set(RESHAPE_CACHE_KERNEL_OBJ ${MOE_TEST_BUILD_DIR}/${target_name}.o)
add_custom_target(build_${target_name} ALL
        COMMAND ${CCEC} ${RESHAPE_CACHE_KERNEL_FLAGS} ${ATTN_KERNEL_INCLUDE_DIR} -o ${RESHAPE_CACHE_KERNEL_OBJ} ${RESHAPE_CACHE_KERNEL_SRC}
        WORKING_DIRECTORY ${MOE_TEST_BUILD_DIR}
)

install(FILES ${RESHAPE_CACHE_KERNEL_OBJ}
        DESTINATION ${MK_OUTPUT_DIR}/${install_path}
)
ENDFUNCTION()