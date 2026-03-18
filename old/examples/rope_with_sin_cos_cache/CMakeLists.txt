set(ROPE_CB_SRC ${MK_SOURCE_DIR}/src/cb.cpp)

add_library(rope_cache_cb SHARED ${ROPE_CB_SRC})

target_compile_options(rope_cache_cb PRIVATE -std=c++17)

install(TARGETS rope_cache_cb
        LIBRARY DESTINATION ${MK_OUTPUT_DIR}/examples/rope_with_sin_cos_cache
)

set(ROPE_SRC
        ${MK_SOURCE_DIR}/examples/rope_with_sin_cos_cache/mega_rope.cpp
        ${MK_SOURCE_DIR}/examples/rope_with_sin_cos_cache/tiling/*
)
set(ROPE_FLAGS
        -O2
        -g
        -x cce
        -std=c++17
        --cce-aicore-arch=dav-c220-vec
)

set(ROPE_INCLUDE_DIR
        -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include
        -I${ASCEND_TOOLKIT_HOME}/tools/tikicpulib/lib/include
        -I${MK_INCLUDE_DIR}
        -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/experiment/msprof
        -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/aclnn/opdev
)

set(ROPE_LINK_DIR
        -L${ASCEND_TOOLKIT_HOME}/aarch64-linux/lib64
        -L${MK_OUTPUT_DIR}/lib
)

set(ROPE_LINK_LIBRARIES
        -lascendcl -lruntime -lmega -lstdc++ -lnnopbase -lm
)

set(ROPE_EXE rope_cache_exe)
set(ROPE_BUILD_DIR ${MK_BUILD_DIR}/examples/rope_with_sin_cos_cache)

add_custom_target(build_rope_cache ALL
    COMMAND ${CCEC} ${ROPE_FLAGS} ${ROPE_INCLUDE_DIR} ${ROPE_LINK_DIR}
            ${ROPE_LINK_LIBRARIES} -o ${ROPE_EXE} ${ROPE_SRC}
    WORKING_DIRECTORY ${ROPE_BUILD_DIR}
)

add_dependencies(build_rope_cache build_libmega)

install(PROGRAMS ${ROPE_BUILD_DIR}/${ROPE_EXE}
        DESTINATION ${MK_OUTPUT_DIR}/examples/rope_with_sin_cos_cache
)

set(NORMROPE_KERNEL_SRC ${MK_SOURCE_DIR}/examples/rope_with_sin_cos_cache/kernel/tiled_rope.cpp)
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
)

set(NORMROPE_KERNEL_OBJ ${ROPE_BUILD_DIR}/norm_rope.o)
add_custom_target(build_tile_norm_rope_op ALL
        COMMAND ${CCEC} ${NORMROPE_KERNEL_FLAGS} ${NORMROPE_KERNEL_INCLUDE_DIR} -o ${NORMROPE_KERNEL_OBJ} ${NORMROPE_KERNEL_SRC}
        WORKING_DIRECTORY ${ROPE_BUILD_DIR}
)

install(FILES ${NORMROPE_KERNEL_OBJ}
        DESTINATION ${MK_OUTPUT_DIR}/examples/rope_with_sin_cos_cache
)

