set(KERNEL_TEST_FLAGS
    -c
    -O0
    -g
    -x cce
    -std=c++17
    --cce-aicore-only
    --cce-aicore-arch=dav-c220-cube
)

set(KERNEL_TEST_INCLUDE_DIR
    -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw
    -I${ASCEND_TOOLKIT_HOME}/acllib/include
    -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/impl
    -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/interface
)

set(KERNEL_TEST_SRC ${MK_SOURCE_DIR}/old/add_test.cpp)
add_custom_target(build_kernel_test ALL
    COMMAND ${CCEC} ${KERNEL_TEST_FLAGS} ${KERNEL_TEST_INCLUDE_DIR}  -o kernel_test.o ${KERNEL_TEST_SRC}
    WORKING_DIRECTORY ${MK_BUILD_DIR}
)

