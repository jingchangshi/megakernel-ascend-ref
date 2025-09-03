set(CATLASS_MK_SRC_DIR ${3RDPARTY_SRD_DIR}/test/tileops)
set(FA_CB_SRC ${MK_SOURCE_DIR}/examples/flash_attention_infer/cb.cpp)

add_library(fa_cb SHARED ${FA_CB_SRC})

install(TARGETS fa_cb
    LIBRARY DESTINATION ${MK_OUTPUT_DIR}/examples/flash_attention_infer
)

set(FA_SRC ${MK_SOURCE_DIR}/examples/flash_attention_infer/mega_tiled_flash_attention.cpp)
set(FA_FLAGS
        -O0
        -g
        -x cce
        -std=c++17
        --cce-aicore-arch=dav-c220
)

set(FA_INCLUDE_DIR
        -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include
        -I${ASCEND_TOOLKIT_HOME}/tools/tikicpulib/lib/include
        -I${MK_INCLUDE_DIR}
        -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/experiment/msprof
        -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/aclnn/opdev
        -I${CATLASS_MK_SRC_DIR}/tileops/flash_attention_infer_tile
)

set(FA_LINK_DIR
        -L${ASCEND_TOOLKIT_HOME}/aarch64-linux/lib64
        -L${MK_OUTPUT_DIR}/lib
)

set(FA_LINK_LIBRARIES
        -lascendcl -lruntime -lmega -lstdc++ -lnnopbase -lm
)

set(FA_EXE fa_exe)
set(FA_BUILD_DIR ${MK_BUILD_DIR}/examples/flash_attention_infer)

add_custom_target(build_fa ALL
        COMMAND ${CCEC} ${FA_FLAGS} ${FA_INCLUDE_DIR} ${FA_LINK_DIR}
        ${FA_LINK_LIBRARIES} -o ${FA_EXE} ${FA_SRC}
        WORKING_DIRECTORY ${FA_BUILD_DIR}
)

add_dependencies(build_fa build_libmega)

install(PROGRAMS ${FA_BUILD_DIR}/${FA_EXE}
        DESTINATION ${MK_OUTPUT_DIR}/examples/flash_attention_infer
)

set(FA_KERNEL_SRC ${MK_SOURCE_DIR}/examples/flash_attention_infer/tile_flash_attention_op.cpp)
set(FA_KERNEL_FLAGS
        -c
        -O2
        -g
        -x cce
        -std=c++17
        --cce-aicore-only
        --cce-aicore-arch=dav-c220
)

set(FA_KERNEL_INCLUDE_DIR
        -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw
        -I${ASCEND_TOOLKIT_HOME}/acllib/include
        -I${ASCEND_TOOLKIT_HOME}/
        -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/impl
        -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/interface
        -I${CATLASS_MK_SRC_DIR}/3rdparty/catlass/include
        -I${CATLASS_MK_SRC_DIR}/tileops/flash_attention_infer_tile
)

set(FA_KERNEL_OBJ ${FA_BUILD_DIR}/flash_attention_op.o)
add_custom_target(build_flash_attention_infer_op ALL
        COMMAND ${CCEC} ${FA_KERNEL_FLAGS} ${FA_KERNEL_INCLUDE_DIR} -o ${FA_KERNEL_OBJ} ${FA_KERNEL_SRC}
        WORKING_DIRECTORY ${FA_BUILD_DIR}
)

install(FILES ${FA_KERNEL_OBJ}
        DESTINATION ${MK_OUTPUT_DIR}/examples/flash_attention_infer
)