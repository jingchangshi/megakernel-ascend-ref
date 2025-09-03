set(CATLASS_MK_SRC_DIR ${3RDPARTY_SRD_DIR}/test/tileops)
set(MATMUL_ADD_CB_SRC ${MK_SOURCE_DIR}/examples/matmul_add/cb.cpp)

add_library(matmuladd_cb SHARED ${MATMUL_ADD_CB_SRC})

set(MatrixM "2048" CACHE STRING "M dimension")
set(MatrixN "2048" CACHE STRING "N dimension")
set(MatrixK "2048" CACHE STRING "K dimension")
set(MatrixTM "256" CACHE STRING "Tile Shape at M dimension")
set(MatrixTN "512" CACHE STRING "Tile Shape at N dimension")

target_compile_definitions(matmuladd_cb PRIVATE
        MatrixM=${MatrixM}
        MatrixN=${MatrixN}
        MatrixTM=${MatrixTM}
        MatrixTN=${MatrixTN}
)

install(TARGETS matmuladd_cb
        LIBRARY DESTINATION ${MK_OUTPUT_DIR}/examples/matmul_add
)

set(MATMUL_ADD_SRC ${MK_SOURCE_DIR}/examples/matmul_add/mega_tiled_matmul_add.cpp)
set(MATMUL_ADD_FLAGS
        -O0
        -g
        -x cce
        -std=c++17
        --cce-aicore-arch=dav-c220
)

set(MATMUL_ADD_INCLUDE_DIR
        -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include
        -I${ASCEND_TOOLKIT_HOME}/tools/tikicpulib/lib/include
        -I${MK_INCLUDE_DIR}
        -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/experiment/msprof
        -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/aclnn/opdev
)

set(MATMUL_ADD_LINK_DIR
        -L${ASCEND_TOOLKIT_HOME}/aarch64-linux/lib64
        -L${MK_OUTPUT_DIR}/lib
)

set(MATMUL_ADD_LINK_LIBRARIES
        -lascendcl -lruntime -lmega -lstdc++ -lnnopbase
)

set(MATMUL_ADD_EXE matmul_add_exe)
set(MATMUL_ADD_BUILD_DIR ${MK_BUILD_DIR}/examples/matmul_add)

set(MATMUL_ADD_MACROS
        -DMatrixM=${MatrixM}
        -DMatrixN=${MatrixN}
        -DMatrixK=${MatrixK}
        -DMatrixTM=${MatrixTM}
        -DMatrixTN=${MatrixTN}
)

add_custom_target(build_matmul_add ALL
        COMMAND ${CCEC} ${MATMUL_ADD_FLAGS} ${MATMUL_ADD_MACROS} ${MATMUL_ADD_INCLUDE_DIR} ${MATMUL_ADD_LINK_DIR}
        ${MATMUL_ADD_LINK_LIBRARIES} -o ${MATMUL_ADD_EXE} ${MATMUL_ADD_SRC}
        WORKING_DIRECTORY ${MATMUL_BUILD_DIR}
)

add_dependencies(build_matmul_add build_libmega)

install(PROGRAMS ${MATMUL_ADD_BUILD_DIR}/${MATMUL_ADD_EXE}
        DESTINATION ${MK_OUTPUT_DIR}/examples/matmul_add
)

set(MATMUL_ADD_KERNEL_SRC ${MK_SOURCE_DIR}/examples/matmul_add/tiled_matmul_add_op.cpp)
set(MATMUL_ADD_KERNEL_FLAGS
        -c
        -O2
        -g
        -x cce
        -std=c++17
        --cce-aicore-only
        --cce-aicore-arch=dav-c220
)

set(MATMUL_ADD_KERNEL_INCLUDE_DIR
        -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw
        -I${ASCEND_TOOLKIT_HOME}/acllib/include
        -I${ASCEND_TOOLKIT_HOME}/
        -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/impl
        -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/interface
        -I${CATLASS_MK_SRC_DIR}/3rdparty/catlass/include
        -I${CATLASS_MK_SRC_DIR}/tileops/matmul_add_tile
)

set(MATMUL_ADD_KERNEL_OBJ ${MATMUL_ADD_BUILD_DIR}/tiled_matmul_add_op.o)
add_custom_target(build_tiled_matmul_add_op ALL
        COMMAND ${CCEC} ${MATMUL_ADD_KERNEL_FLAGS} ${MATMUL_ADD_KERNEL_INCLUDE_DIR} -o ${MATMUL_ADD_KERNEL_OBJ} ${MATMUL_ADD_KERNEL_SRC}
        WORKING_DIRECTORY ${MATMUL_ADD_BUILD_DIR}
)

install(FILES ${MATMUL_ADD_KERNEL_OBJ}
        DESTINATION ${MK_OUTPUT_DIR}/examples/matmul_add
)