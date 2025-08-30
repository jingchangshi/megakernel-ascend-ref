cmake_minimum_required(VERSION 3.20.0)
project(megakernel)


if (NOT ASCEND_TOOLKIT_HOME)
    message(FATAL_ERROR "ASCEND_TOOLKIT_HOME is not specified!!")
endif()

set(CCEC ${ASCEND_TOOLKIT_HOME}/compiler/ccec_compiler/bin/ccec)
set(ASCEND_LD ${ASCEND_TOOLKIT_HOME}/compiler/ccec_compiler/bin/ld.lld)

set(MK_SOURCE_DIR ${CMAKE_SOURCE_DIR})
set(MK_BUILD_DIR ${MK_SOURCE_DIR}/build)


set(AICORE_FLAGS
    -c 
    -O0
    -g
    -x cce 
    -std=c++17
    --cce-aicore-only
    -fno-finite-loops
    -mllvm -cce-aicore-stack-size=0x8000
    -mllvm -cce-aicore-function-stack-size=0x8000
    -mllvm -cce-aicore-record-overflow=false
    -mllvm -cce-aicore-addr-transform
    -mllvm -cce-aicore-dcci-insert-for-scalar=false
    -D__MIX__
)

set(AICORE_INCLUDE_DIR
    -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw
    -I${ASCEND_TOOLKIT_HOME}/acllib/include
    -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/impl
    -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/interface
)

set(AICORE_AIC_FLAGS
    -D__AIC__ 
    --cce-aicore-arch=dav-c220-cube
)

set(AICORE_AIV_FLAGS
    -D__AIV__ 
    --cce-aicore-arch=dav-c220-vec
)

set(AI_KERNEL_SRC ${MK_SOURCE_DIR}/aicore.cpp)
add_custom_target(build_kernel_host ALL
    COMMAND ${CCEC} ${AICORE_FLAGS} ${AICORE_INCLUDE_DIR} ${AICORE_AIC_FLAGS} -o kernel_aic.o ${AI_KERNEL_SRC}
    COMMAND ${CCEC} ${AICORE_FLAGS} ${AICORE_INCLUDE_DIR} ${AICORE_AIV_FLAGS} -o kernel_aiv.o ${AI_KERNEL_SRC}
    COMMAND ${ASCEND_LD} -m aicorelinux -Ttext=0 -static -n -o  kernel.o kernel_aic.o kernel_aiv.o
    COMMAND ld -r -b binary -o kernel_host.o kernel.o
    WORKING_DIRECTORY ${MK_BUILD_DIR}
)


set(LIBMEGA_FLAGS
    -g
    -O0
    -fPIC
    -std=c++17 
)

set(LIBMEGA_INCLUDE_DIR
    -I${MK_SOURCE_DIR}
    -I${ASCEND_TOOLKIT_HOME}/tools/tikicpulib/lib/include
    -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include
    -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/experiment/msprof
)

set(LIBMEGA_LINK_DIR
    -L${ASCEND_TOOLKIT_HOME}/aarch64-linux/lib64
    -L/usr/lib/gcc/aarch64-linux-gnu/10.3.1
)

set(LIBMEGA_SRC ${MK_SOURCE_DIR}/megakernel.cpp)
add_custom_target(build_libmega ALL
    COMMAND g++ ${LIBMEGA_FLAGS} ${LIBMEGA_INCLUDE_DIR} -o libmega_cpu.o -c ${LIBMEGA_SRC}
    COMMAND ld -shared -o libmega.so libmega_cpu.o kernel_host.o ${LIBMEGA_LINK_DIR} -lascendcl -lstdc++ -lruntime
    WORKING_DIRECTORY ${MK_BUILD_DIR}
)

set(TEST_LIB_SRC ${MK_SOURCE_DIR}/test_lib.cpp)
add_custom_target(build_test_lib ALL
    COMMAND g++ -fPIC -shared ${TEST_LIB_SRC} -o test_lib.so
    WORKING_DIRECTORY ${MK_BUILD_DIR}
)

set(LIBCB_SRC ${MK_SOURCE_DIR}/cb.cpp)
# gcc????
add_custom_target(build_libcb ALL
    COMMAND gcc -fPIC -shared ${LIBCB_SRC} -o libcb.so
    WORKING_DIRECTORY ${MK_BUILD_DIR}
)

set(A_OUT_SRC ${MK_SOURCE_DIR}/test.cpp)
set(A_OUT_FLAGS
    -g
    -O0
    --cce-aicore-arch=dav-c220-vec
    -xcce 
    -std=c++17
)

set(A_OUT_INCLUDE_DIR
    -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include 
    -I${ASCEND_TOOLKIT_HOME}/tools/tikicpulib/lib/include 
    -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/experiment/msprof 
)

set(A_OUT_LINK_DIR
    -L${ASCEND_TOOLKIT_HOME}/aarch64-linux/lib64
    -L${MK_BUILD_DIR}
)

set(A_OUT_LINK_LIBRARIES
    -lascendcl -lruntime -lstdc++  -lmega
)

add_custom_target(build_a_out ALL
    COMMAND ${CCEC} ${A_OUT_FLAGS} ${A_OUT_INCLUDE_DIR} ${A_OUT_SRC} ${A_OUT_LINK_DIR} ${A_OUT_LINK_LIBRARIES}
    WORKING_DIRECTORY ${MK_BUILD_DIR}
)

add_subdirectory(old)
add_subdirectory(fake)
add_subdirectory(mod)