set(CB_SRC ${MK_SOURCE_DIR}/src/cb.cpp)

add_library(cb SHARED ${CB_SRC})

install(TARGETS cb
    LIBRARY DESTINATION ${MK_OUTPUT_DIR}/examples/grouped_matmul
)

set(GROUPED_MATMUL_SRC ${MK_SOURCE_DIR}/examples/grouped_matmul/mega_grouped_matmul.cpp)
set(GROUPED_MATMUL_FLAGS
    -O2
    -g
    -x cce
    -std=c++17
    --cce-aicore-arch=dav-c220-vec
)

set(GROUPED_MATMUL_INCLUDE_DIR
    -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include
    -I${ASCEND_TOOLKIT_HOME}/tools/tikicpulib/lib/include
    -I${MK_INCLUDE_DIR}
    -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/experiment/msprof
    -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/aclnn/opdev
    -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/aclnn
)

set(GROUPED_MATMUL_LINK_DIR
    -L${ASCEND_TOOLKIT_HOME}/aarch64-linux/lib64
    -L${MK_OUTPUT_DIR}/lib
)

set(GROUPED_MATMUL_LINK_LIBRARIES
    -lascendcl -lruntime -lmega -lstdc++ -lnnopbase
)

set(GROUPED_MATMUL_EXE grouped_matmul_exe)
set(GROUPED_MATMUL_BUILD_DIR ${MK_BUILD_DIR}/examples/grouped_matmul)

add_custom_target(build_grouped_matmul ALL
    COMMAND ${CCEC} ${GROUPED_MATMUL_FLAGS}
            ${GROUPED_MATMUL_INCLUDE_DIR} ${GROUPED_MATMUL_LINK_DIR}
            ${GROUPED_MATMUL_LINK_LIBRARIES} -o ${GROUPED_MATMUL_EXE} ${GROUPED_MATMUL_SRC}
    WORKING_DIRECTORY ${GROUPED_MATMUL_BUILD_DIR}
)

add_dependencies(build_grouped_matmul build_libmega)

install(PROGRAMS ${GROUPED_MATMUL_BUILD_DIR}/${GROUPED_MATMUL_EXE}
        DESTINATION ${MK_OUTPUT_DIR}/examples/grouped_matmul
)

set(GROUPED_MATMUL_KERNEL_SRC ${MK_SOURCE_DIR}/examples/grouped_matmul/tiled_grouped_matmul_op.cpp)
set(GROUPED_MATMUL_KERNEL_FLAGS
    -c
    -O2
    -g
    -x cce
    -std=c++17
    --cce-aicore-only
    --cce-aicore-arch=dav-c220-cube
)

set(CATLASS_MK_SRC_DIR ${3RDPARTY_SRD_DIR}/test/tileops)
set(GROUPED_MATMUL_KERNEL_INCLUDE_DIR
    -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw
    -I${ASCEND_TOOLKIT_HOME}/acllib/include
    -I${ASCEND_TOOLKIT_HOME}/
    -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/impl
    -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/interface
    -I${CATLASS_MK_SRC_DIR}/3rdparty/catlass/include
)

set(GROUPED_MATMUL_KERNEL_OBJ ${GROUPED_MATMUL_BUILD_DIR}/tiled_grouped_matmul_op.o)
add_custom_target(build_tiled_grouped_matmul_op ALL
    COMMAND ${CCEC} ${GROUPED_MATMUL_KERNEL_FLAGS} ${GROUPED_MATMUL_KERNEL_INCLUDE_DIR} -o ${GROUPED_MATMUL_KERNEL_OBJ} ${GROUPED_MATMUL_KERNEL_SRC}
    WORKING_DIRECTORY ${GROUPED_MATMUL_BUILD_DIR}
)

install(FILES ${GROUPED_MATMUL_KERNEL_OBJ}
    DESTINATION ${MK_OUTPUT_DIR}/examples/grouped_matmul
)