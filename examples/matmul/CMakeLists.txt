set(CATLASS_SRC_DIR ${3RDPARTY_SRD_DIR}/catlass)
set(MATMUL_CB_SRC ${MK_SOURCE_DIR}/src/cb.cpp)

add_library(matmul_cb SHARED ${MATMUL_CB_SRC})
target_compile_options(matmul_cb PRIVATE
        -O2
        -DENABLE_PROFILE
        ${LIBMEGA_EXTRA_FLAGS}
)

target_include_directories(matmul_cb PRIVATE
        "${ASCEND_TOOLKIT_HOME}/aarch64-linux/include"
        "${ASCEND_TOOLKIT_HOME}/tools/tikicpulib/lib/include"
        "${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/experiment/msprof"
        "${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/aclnn/opdev"
        "${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/aclnn"
        "${ASCEND_TOOLKIT_HOME}/include"
        "${ASCEND_TOOLKIT_HOME}/include/experiment/runtime"
        "${ASCEND_TOOLKIT_HOME}/include/experiment/msprof"
        "${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/interface"
        "${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw"
        "${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/impl"
)

install(TARGETS matmul_cb
    LIBRARY DESTINATION ${MK_OUTPUT_DIR}/examples/matmul
)

set(MATMUL_SRC ${MK_SOURCE_DIR}/examples/matmul/mega_tiled_matmul.cpp)
set(MATMUL_FLAGS
    -O2
    -g
    -xcce
    -std=c++17
    --cce-aicore-arch=dav-c220-vec
)

set(MATMUL_INCLUDE_DIR
    -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include
    -I${ASCEND_TOOLKIT_HOME}/tools/tikicpulib/lib/include
    -I${MK_INCLUDE_DIR}
    -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/experiment/msprof
    -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/aclnn/opdev
    -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/aclnn
    -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw
    -I${ASCEND_TOOLKIT_HOME}/acllib/include
    -I${ASCEND_TOOLKIT_HOME}
    -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/impl
    -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/interface
)

set(MATMUL_LINK_DIR
        -L${ASCEND_TOOLKIT_HOME}/aarch64-linux/lib64
        -L${MK_OUTPUT_DIR}/lib
)

set(MATMUL_LINK_LIBRARIES
        -lascendcl -lruntime -lmega -lstdc++ -lnnopbase
)

set(MATMUL_EXE matmul_exe)
set(MATMUL_BUILD_DIR ${MK_BUILD_DIR}/examples/matmul)

add_custom_target(build_matmul ALL
    COMMAND ${CCEC} ${MATMUL_FLAGS}
            ${MATMUL_INCLUDE_DIR} ${MATMUL_LINK_DIR}
            ${MATMUL_LINK_LIBRARIES} -o ${MATMUL_EXE} ${MATMUL_SRC}
    WORKING_DIRECTORY ${MATMUL_BUILD_DIR}
)

add_dependencies(build_matmul build_libmega)

install(PROGRAMS ${MATMUL_BUILD_DIR}/${MATMUL_EXE}
        DESTINATION ${MK_OUTPUT_DIR}/examples/matmul
)

set(MATMUL_KERNEL_SRC ${MK_SOURCE_DIR}/examples/matmul/tiled_matmul_op.cpp)
set(MATMUL_KERNEL_FLAGS
        -c
        -O2
        # -g
        -x cce
        -std=c++17
        --cce-aicore-only
        --cce-aicore-arch=dav-c220-cube
)

set(MATMUL_KERNEL_INCLUDE_DIR
        -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw
        -I${ASCEND_TOOLKIT_HOME}/acllib/include
        -I${ASCEND_TOOLKIT_HOME}/
        -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/impl
        -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/interface
        -I${CATLASS_SRC_DIR}/include
)

set(MATMUL_KERNEL_OBJ ${MATMUL_BUILD_DIR}/tiled_matmul_op.o)
add_custom_target(build_tiled_matmul_op ALL
        COMMAND ${CCEC} ${MATMUL_KERNEL_FLAGS} ${MATMUL_KERNEL_INCLUDE_DIR} -o ${MATMUL_KERNEL_OBJ} ${MATMUL_KERNEL_SRC}
        WORKING_DIRECTORY ${MATMUL_BUILD_DIR}
)

install(FILES ${MATMUL_KERNEL_OBJ}
        DESTINATION ${MK_OUTPUT_DIR}/examples/matmul
)