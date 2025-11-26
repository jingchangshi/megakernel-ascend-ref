set(ATTN_KERNEL_INCLUDE_DIR
        -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw
        -I${ASCEND_TOOLKIT_HOME}/acllib/include
        -I${ASCEND_TOOLKIT_HOME}/
        -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/impl
        -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/interface
        -I${CATLASS_MK_SRC_DIR}/3rdparty/catlass/include
        -I${CATLASS_MK_SRC_DIR}/tileops/flash_attention_infer_tile
)
function(build_fai target_name install_path)
set(FAI_KERNEL_SRC ${MK_SOURCE_DIR}/examples/fai/tiled_fai_op.cpp)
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