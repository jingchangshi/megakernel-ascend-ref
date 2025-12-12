project(MegaKernel)
cmake_minimum_required(VERSION 3.22)
set(AICORE_FLAGS
    -c 
    -O2
    #-g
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
    -I${MK_INCLUDE_DIR}
)

set(AICORE_AIC_FLAGS
    -D__AIC__ 
    --cce-aicore-arch=dav-c220-cube
)

set(AICORE_AIV_FLAGS
    -D__AIV__ 
    --cce-aicore-arch=dav-c220-vec
)


set(LIBMEGA_EXTRA_FLAGS "")
if ($ENV{ENABLE_PROFILE} MATCHES "ON")
    message(STATUS "ENABLE_PROFILE is ON")
    set(LIBMEGA_EXTRA_FLAGS ${LIBMEGA_EXTRA_FLAGS} -DENABLE_PROFILE)
endif()
if ($ENV{ENABLE_PROFILE_AICORE} MATCHES "ON")
    message(STATUS "ENABLE_PROFILE is ON")
    set(LIBMEGA_EXTRA_FLAGS ${LIBMEGA_EXTRA_FLAGS} -DENABLE_PROFILE_AICORE)
endif()
if ($ENV{ENABLE_PLATFORM_A3} MATCHES "ON")
    message(STATUS "ENABLE_PROFILE is ON")
    set(LIBMEGA_EXTRA_FLAGS ${LIBMEGA_EXTRA_FLAGS} -DENABLE_PLATFORM_A3)
endif()

set(AI_KERNEL_SRC ${MK_SOURCE_DIR}/src/aicore.cpp)
set(MEGA_KERNEL_BUILD_DIR ${CMAKE_CURRENT_BINARY_DIR})

add_custom_target(build_kernel_host ALL
    COMMAND ${CCEC} ${AICORE_FLAGS} ${LIBMEGA_EXTRA_FLAGS} ${AICORE_INCLUDE_DIR} ${AICORE_AIC_FLAGS} -o kernel_aic.o ${AI_KERNEL_SRC}
    COMMAND ${CCEC} ${AICORE_FLAGS} ${LIBMEGA_EXTRA_FLAGS} ${AICORE_INCLUDE_DIR} ${AICORE_AIV_FLAGS} -DTILING_KEY_VAR -o kernel_aiv.o ${AI_KERNEL_SRC}
    COMMAND ${ASCEND_LD} -m aicorelinux -Ttext=0 -static -n -o  kernel.o kernel_aic.o kernel_aiv.o
    COMMAND ld -r -b binary -o kernel_host.o kernel.o
    WORKING_DIRECTORY ${MEGA_KERNEL_BUILD_DIR}
)

set(LIBMEGA_FLAGS
    #-g
    -O2
    -fPIC
    -std=c++17 
)

set(LIBMEGA_INCLUDE_DIR
        -I${MK_INCLUDE_DIR}
        -I${ASCEND_TOOLKIT_HOME}/tools/tikicpulib/lib/include
        -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include
        -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/experiment/msprof
)

set(LIBMEGA_LINK_DIR
        -L${ASCEND_TOOLKIT_HOME}/aarch64-linux/lib64
)

set(LIBMEGA_SRC ${MK_SOURCE_DIR}/src/megakernel.cpp)
set(LIBMEGA_PATH ${MEGA_KERNEL_BUILD_DIR}/libmega.so)
add_custom_target(build_libmega ALL
        COMMAND g++ ${LIBMEGA_FLAGS} ${LIBMEGA_EXTRA_FLAGS} ${LIBMEGA_INCLUDE_DIR} -o libmega_cpu.o -c ${LIBMEGA_SRC}
        COMMAND ld -shared -o ${LIBMEGA_PATH} libmega_cpu.o kernel_host.o ${LIBMEGA_LINK_DIR} -lascendcl -lruntime
        COMMAND mkdir -p  ${MK_OUTPUT_DIR}/lib
        COMMAND cp ${LIBMEGA_PATH} ${MK_OUTPUT_DIR}/lib
        WORKING_DIRECTORY ${MEGA_KERNEL_BUILD_DIR}
)

add_dependencies(build_libmega build_kernel_host)

set(AICPU_MANAGER_SRC ${MK_SOURCE_DIR}/src/aicpu_manager.cpp)
set(AICPU_MANAGER_INCLUDE_DIR 
    -I${MK_INCLUDE_DIR}
)

set(AICPU_MANAGER_LIB_PATH ${MEGA_KERNEL_BUILD_DIR}/libaicpu_manager.so)
add_custom_target(build_aicpu_manager_lib ALL
    COMMAND g++ ${LIBMEGA_FLAGS} -shared ${LIBMEGA_EXTRA_FLAGS} ${AICPU_MANAGER_INCLUDE_DIR} ${AICPU_MANAGER_SRC} -o ${AICPU_MANAGER_LIB_PATH}
    WORKING_DIRECTORY ${MEGA_KERNEL_BUILD_DIR}
)


install(FILES ${AICPU_MANAGER_LIB_PATH}
    DESTINATION ${MK_OUTPUT_DIR}/lib/
)


install(FILES ${MK_SOURCE_DIR}/include/megakernel.h
    DESTINATION ${MK_OUTPUT_DIR}/include/
)
