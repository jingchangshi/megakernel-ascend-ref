set(ATTN_CB_SRC ${MK_SOURCE_DIR}/src/cb.cpp)
set(CATLASS_MK_SRC_DIR ${3RDPARTY_SRD_DIR}/test/tileops)

add_library(attn_cb SHARED ${ATTN_CB_SRC})

target_compile_options(attn_cb PRIVATE -std=c++17)

install(TARGETS attn_cb
        LIBRARY DESTINATION ${MK_OUTPUT_DIR}/examples/attn_gqa
)

set(ATTN_SRC
        ${MK_SOURCE_DIR}/examples/attn_gqa/mega_attn.cpp
        ${MK_SOURCE_DIR}/examples/attn_gqa/tiling/*
)
set(ATTN_FLAGS
        -O2
        -g
        -x cce
        -std=c++17
        --cce-aicore-arch=dav-c220-vec
)

set(ATTN_INCLUDE_DIR
        -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include
        -I${ASCEND_TOOLKIT_HOME}/tools/tikicpulib/lib/include
        -I${MK_INCLUDE_DIR}
        -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/experiment/msprof
        -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/aclnn/opdev
        -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/aclnn
)

set(ATTN_LINK_DIR
        -L${ASCEND_TOOLKIT_HOME}/aarch64-linux/lib64
        -L${MK_OUTPUT_DIR}/lib
)

set(ATTN_LINK_LIBRARIES
        -lascendcl -lruntime -lmega -lstdc++ -lnnopbase -lm
)

set(ATTN_EXE attn_exe)
set(ATTN_BUILD_DIR ${MK_BUILD_DIR}/examples/attn_gqa)

add_custom_target(build_attn ALL
    COMMAND ${CCEC} ${ATTN_FLAGS} ${ATTN_INCLUDE_DIR} ${ATTN_LINK_DIR}
            ${ATTN_LINK_LIBRARIES} -o ${ATTN_EXE} ${ATTN_SRC}
    WORKING_DIRECTORY ${ATTN_BUILD_DIR}
)

add_dependencies(build_attn build_libmega)

install(PROGRAMS ${ATTN_BUILD_DIR}/${ATTN_EXE}
        DESTINATION ${MK_OUTPUT_DIR}/examples/attn_gqa
)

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

set(NORMROPE_KERNEL_OBJ ${ATTN_BUILD_DIR}/norm_rope.o)
add_custom_target(build_tile_norm_rope_op ALL
        COMMAND ${CCEC} ${NORMROPE_KERNEL_FLAGS} ${ATTN_KERNEL_INCLUDE_DIR} -o ${NORMROPE_KERNEL_OBJ} ${NORMROPE_KERNEL_SRC}
        WORKING_DIRECTORY ${ATTN_BUILD_DIR}
)

install(FILES ${NORMROPE_KERNEL_OBJ}
        DESTINATION ${MK_OUTPUT_DIR}/examples/attn_gqa
)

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

set(RESHAPE_CACHE_KERNEL_OBJ ${ATTN_BUILD_DIR}/reshape_cache.o)
add_custom_target(build_tile_reshape_cache_op ALL
        COMMAND ${CCEC} ${RESHAPE_CACHE_KERNEL_FLAGS} ${ATTN_KERNEL_INCLUDE_DIR} -o ${RESHAPE_CACHE_KERNEL_OBJ} ${RESHAPE_CACHE_KERNEL_SRC}
        WORKING_DIRECTORY ${ATTN_BUILD_DIR}
)

install(FILES ${RESHAPE_CACHE_KERNEL_OBJ}
        DESTINATION ${MK_OUTPUT_DIR}/examples/attn_gqa
)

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

set(FAI_KERNEL_OBJ ${ATTN_BUILD_DIR}/tiled_fai_op.o)
add_custom_target(build_fai ALL
        COMMAND ${CCEC} ${FAI_KERNEL_FLAGS} ${ATTN_KERNEL_INCLUDE_DIR} -o ${FAI_KERNEL_OBJ} ${FAI_KERNEL_SRC}
        WORKING_DIRECTORY ${ATTN_BUILD_DIR}
)

install(FILES ${FAI_KERNEL_OBJ}
        DESTINATION ${MK_OUTPUT_DIR}/examples/attn_gqa
)

set(PROJ_KERNEL_SRC ${MK_SOURCE_DIR}/examples/ffn/kernels/tiled_matmul_op.cpp)
set(PROJ_KERNEL_FLAGS
        -c
        -O2
        -g
        -x cce
        -std=c++17
        --cce-aicore-only
        --cce-aicore-arch=dav-c220-cube
        --cce-enable-print
)

set(PROJ_KERNEL_INCLUDE_DIR
        -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw
        -I${ASCEND_TOOLKIT_HOME}/acllib/include
        -I${ASCEND_TOOLKIT_HOME}/
        -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/impl
        -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/interface
        -I${CATLASS_MK_SRC_DIR}/3rdparty/catlass/include
        -I${CATLASS_MK_SRC_DIR}/tileops/basic_matmul_tile
)

set(PROJ_KERNEL_OBJ ${ATTN_BUILD_DIR}/tiled_matmul_op.o)
add_custom_target(build_tiled_up_proj_op ALL
        COMMAND ${CCEC} ${PROJ_KERNEL_FLAGS} ${PROJ_KERNEL_INCLUDE_DIR} -o ${PROJ_KERNEL_OBJ} ${PROJ_KERNEL_SRC}
        WORKING_DIRECTORY ${ATTN_BUILD_DIR}
)

install(FILES ${PROJ_KERNEL_OBJ}
        DESTINATION ${MK_OUTPUT_DIR}/examples/attn_gqa
)