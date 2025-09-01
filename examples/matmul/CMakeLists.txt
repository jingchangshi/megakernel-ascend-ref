set(CATLASS_MK_SRC_DIR ${3RDPARTY_SRD_DIR}/test/catlass-mk)

set(MATMUL_CB_SRC ${MK_SOURCE_DIR}/examples/matmul/cb.cpp)

set(MATMUL_BUILD_DIR ${CMAKE_CURRENT_BINARY_DIR})
add_library(matmul_cb SHARED ${MATMUL_CB_SRC})

install(TARGETS matmul_cb
    LIBRARY DESTINATION ${MK_OUTPUT_DIR}/examples/matmul
)

set(MATMUL_KERNEL_FLAGS
    -c
    -O0
    -g
    -x cce
    -std=c++17
    --cce-aicore-only
    --cce-aicore-arch=dav-c220-cube
)

set(MATMUL_KERNEL_INCLUDE_DIR
    -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw
    -I${ASCEND_TOOLKIT_HOME}/acllib/include
    -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/impl
    -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/interface
    -I${CATLASS_MK_SRC_DIR}/3rdparty/catlass/include
    -I${CATLASS_MK_SRC_DIR}/tileops/basic_matmul_tile
)

set(MATMUL_KERNEL_SRC 
    ${MK_SOURCE_DIR}/examples/matmul/tile_up_proj.cpp
    #${MK_SOURCE_DIR}/examples/matmul/up_proj.cpp
)

set(MATMUL_KERNEL_OBJ ${MATMUL_BUILD_DIR}/matmul_kernel_op.o)
add_custom_target(build_matmul_kernel ALL
    COMMAND ${CCEC} ${MATMUL_KERNEL_FLAGS} ${MATMUL_KERNEL_INCLUDE_DIR}  -o ${MATMUL_KERNEL_OBJ} ${MATMUL_KERNEL_SRC}
    WORKING_DIRECTORY ${MATMUL_BUILD_DIR}
)


install(FILES ${MATMUL_KERNEL_OBJ}
    DESTINATION ${MK_OUTPUT_DIR}/examples/matmul/
)

