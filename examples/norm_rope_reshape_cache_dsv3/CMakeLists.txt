# set(CATLASS_MK_SRC_DIR ${3RDPARTY_SRD_DIR}/test/tileops)
set(NORM_ROPE_CB_SRC ${MK_SOURCE_DIR}/examples/norm_rope_reshape_cache_dsv3/cb.cpp)

add_library(norm_rope_cb SHARED ${NORM_ROPE_CB_SRC})

target_compile_options(norm_rope_cb PRIVATE -std=c++17)

install(TARGETS norm_rope_cb
        LIBRARY DESTINATION ${MK_OUTPUT_DIR}/examples/norm_rope_reshape_cache_dsv3
)

set(NORM_ROPE_SRC
        ${MK_SOURCE_DIR}/examples/norm_rope_reshape_cache_dsv3/mega_norm_rope_reshape_cache_demo.cpp
        ${MK_SOURCE_DIR}/examples/norm_rope_reshape_cache_dsv3/tiling/*
)
set(ATTN_FLAGS
        -O2
        -g
        -x cce
        -std=c++17
        --cce-aicore-arch=dav-c220-vec
)

set(NORM_ROPE_INCLUDE_DIR
        -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include
        -I${ASCEND_TOOLKIT_HOME}/tools/tikicpulib/lib/include
        -I${MK_INCLUDE_DIR}
        -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/experiment/msprof
        -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/aclnn/opdev
)

set(NORM_ROPE_LINK_DIR
        -L${ASCEND_TOOLKIT_HOME}/aarch64-linux/lib64
        -L${MK_OUTPUT_DIR}/lib
)

set(NORM_ROPE_LINK_LIBRARIES
        -lascendcl -lruntime -lmega -lstdc++ -lnnopbase -lm
)

set(NORM_ROPE_EXE norm_rope_exe)
set(NORM_ROPE_BUILD_DIR ${MK_BUILD_DIR}/examples/norm_rope_reshape_cache_dsv3)

add_custom_target(build_norm_rope ALL
    COMMAND ${CCEC} ${ATTN_FLAGS} ${NORM_ROPE_INCLUDE_DIR} ${NORM_ROPE_LINK_DIR}
            ${NORM_ROPE_LINK_LIBRARIES} -o ${NORM_ROPE_EXE} ${NORM_ROPE_SRC}
    WORKING_DIRECTORY ${NORM_ROPE_BUILD_DIR}
)

add_dependencies(build_norm_rope build_libmega)

install(PROGRAMS ${NORM_ROPE_BUILD_DIR}/${NORM_ROPE_EXE}
        DESTINATION ${MK_OUTPUT_DIR}/examples/norm_rope_reshape_cache_dsv3
)

set(NORMROPE_KERNEL_SRC ${MK_SOURCE_DIR}/examples/norm_rope_reshape_cache_dsv3/mega_kernel/mega_norm_rope_reshape_cache_kernel.cpp)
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

set(NORMROPE_KERNEL_INCLUDE_DIR
        -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw
        -I${ASCEND_TOOLKIT_HOME}/acllib/include
        -I${ASCEND_TOOLKIT_HOME}/
        -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/impl
        -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/interface
        -I${CATLASS_MK_SRC_DIR}/3rdparty/catlass/include
        -I${CATLASS_MK_SRC_DIR}/tileops/basic_matmul_tile
)

set(NORMROPE_KERNEL_OBJ ${NORM_ROPE_BUILD_DIR}/norm_rope.o)
add_custom_target(build_tile_norm_rope_op_dsv3 ALL
        COMMAND ${CCEC} ${NORMROPE_KERNEL_FLAGS} ${NORMROPE_KERNEL_INCLUDE_DIR} -o ${NORMROPE_KERNEL_OBJ} ${NORMROPE_KERNEL_SRC}
        WORKING_DIRECTORY ${NORM_ROPE_BUILD_DIR}
)

install(FILES ${NORMROPE_KERNEL_OBJ}
        DESTINATION ${MK_OUTPUT_DIR}/examples/norm_rope_reshape_cache_dsv3
)

