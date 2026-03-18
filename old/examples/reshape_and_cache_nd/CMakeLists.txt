set(RESHAPE_CACHE_CB_SRC ${MK_SOURCE_DIR}/src/cb.cpp)

add_library(reshape_cache_cb SHARED ${RESHAPE_CACHE_CB_SRC})

target_compile_options(reshape_cache_cb PRIVATE -std=c++17)

install(TARGETS reshape_cache_cb
        LIBRARY DESTINATION ${MK_OUTPUT_DIR}/examples/reshape_and_cache_nd
)

set(RESHAPE_CACHE_SRC
        ${MK_SOURCE_DIR}/examples/reshape_and_cache_nd/mega_reshape_and_cache_nd.cpp
        ${MK_SOURCE_DIR}/examples/reshape_and_cache_nd/tiling/*
)
set(RESHAPE_CACHE_FLAGS
        -O2
        -g
        -x cce
        -std=c++17
        --cce-aicore-arch=dav-c220-vec
)

set(RESHAPE_CACHE_INCLUDE_DIR
        -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include
        -I${ASCEND_TOOLKIT_HOME}/tools/tikicpulib/lib/include
        -I${MK_INCLUDE_DIR}
        -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/experiment/msprof
        -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/aclnn/opdev
)

set(RESHAPE_CACHE_LINK_DIR
        -L${ASCEND_TOOLKIT_HOME}/aarch64-linux/lib64
        -L${MK_OUTPUT_DIR}/lib
)

set(RESHAPE_CACHE_LINK_LIBRARIES
        -lascendcl -lruntime -lmega -lstdc++ -lnnopbase -lm
)

set(RESHAPE_CACHE_EXE reshape_cache_exe)
set(RESHAPE_CACHE_BUILD_DIR ${MK_BUILD_DIR}/examples/reshape_and_cache_nd)

add_custom_target(build_reshape_cache ALL
    COMMAND ${CCEC} ${RESHAPE_CACHE_FLAGS} ${RESHAPE_CACHE_INCLUDE_DIR} ${RESHAPE_CACHE_LINK_DIR}
            ${RESHAPE_CACHE_LINK_LIBRARIES} -o ${RESHAPE_CACHE_EXE} ${RESHAPE_CACHE_SRC}
    WORKING_DIRECTORY ${RESHAPE_CACHE_BUILD_DIR}
)

add_dependencies(build_reshape_cache build_libmega)

install(PROGRAMS ${RESHAPE_CACHE_BUILD_DIR}/${RESHAPE_CACHE_EXE}
        DESTINATION ${MK_OUTPUT_DIR}/examples/reshape_and_cache_nd
)

set(RESHAPE_CACHE_KERNEL_SRC ${MK_SOURCE_DIR}/examples/reshape_and_cache_nd/kernel/tiled_reshape_and_cache_nd.cpp)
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

set(RESHAPE_CACHE_KERNEL_INCLUDE_DIR
        -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw
        -I${ASCEND_TOOLKIT_HOME}/acllib/include
        -I${ASCEND_TOOLKIT_HOME}/
        -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/impl
        -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/interface
)

set(RESHAPE_CACHE_KERNEL_OBJ ${RESHAPE_CACHE_BUILD_DIR}/reshape_cache.o)
add_custom_target(build_tile_reshape_cache_op ALL
        COMMAND ${CCEC} ${RESHAPE_CACHE_KERNEL_FLAGS} ${RESHAPE_CACHE_KERNEL_INCLUDE_DIR} -o ${RESHAPE_CACHE_KERNEL_OBJ} ${RESHAPE_CACHE_KERNEL_SRC}
        WORKING_DIRECTORY ${RESHAPE_CACHE_BUILD_DIR}
)

install(FILES ${RESHAPE_CACHE_KERNEL_OBJ}
        DESTINATION ${MK_OUTPUT_DIR}/examples/reshape_and_cache_nd
)

