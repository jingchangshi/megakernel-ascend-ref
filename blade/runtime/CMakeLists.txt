# this is to build the aicore kernel
# !! --cce-enable-print/-D__ENABLE_ASCENDC_PRINTF__/-DASCENDC_DUMP编译选项接入sglang后aicore Kernel调用会有问题，仅在单算子调试可用 !!
set(AICORE_FLAGS
    -c 
    -O2
    -xcce 
    -std=c++17
    --cce-aicore-only
    -fno-finite-loops
    -mllvm -cce-aicore-stack-size=0x8000
    -mllvm -cce-aicore-function-stack-size=0x8000
    -mllvm -cce-aicore-record-overflow=false
    -mllvm -cce-aicore-addr-transform
    -mllvm -cce-aicore-dcci-insert-for-scalar=false
    -D__MIX__
    # --cce-enable-print
    # -D__ENABLE_ASCENDC_PRINTF__
    # -DASCENDC_DUMP
)

if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64")
    set(ARCH_PREFIX "aarch64-linux")
    set(CROSS_COMPILE ON)
else()
    set(ARCH_PREFIX "x86_64-linux")
    set(CROSS_COMPILE OFF)
endif()

set(AICORE_INCLUDE_DIR
    -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw
    -I${ASCEND_TOOLKIT_HOME}/acllib/include
    -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/impl
    -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/interface
    -I${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/pkg_inc/runtime/runtime
    -I${MK_SOURCE_DIR}/blade/builder/include
    -I${MK_SOURCE_DIR}/blade/runtime/include
)

option(AICORE_ARCH "AI Core architecture: c220 or c310" "c310")

if(AICORE_ARCH STREQUAL "c220")
    set(AICORE_AIC_FLAGS
        -D__AIC__
        --cce-aicore-arch=dav-c220-cube
        # -D__ENABLE_ASCENDC_PRINTF__
        # -DASCENDC_DUMP
    )
    set(AICORE_AIV_FLAGS
        -D__AIV__
        --cce-aicore-arch=dav-c220-vec
        # -D__ENABLE_ASCENDC_PRINTF__
        # -DASCENDC_DUMP
    )
elseif(AICORE_ARCH STREQUAL "c310")
    set(AICORE_AIC_FLAGS
        -D__AIC__
        --cce-aicore-arch=dav-c310-cube
        # -D__ENABLE_ASCENDC_PRINTF__
        # -DASCENDC_DUMP
    )
    set(AICORE_AIV_FLAGS
        -D__AIV__
        --cce-aicore-arch=dav-c310-vec
        # -D__ENABLE_ASCENDC_PRINTF__
        # -DASCENDC_DUMP
    )
endif()

set(AICORE_KERNEL_SRC ${MK_SOURCE_DIR}/blade/runtime/core/aicore.cpp)
set(STATIC_AICORE_KERNEL_SRC ${MK_SOURCE_DIR}/blade/runtime/core/static_aicore.cpp)
set(MEGA_KERNEL_BUILD_DIR ${CMAKE_CURRENT_BINARY_DIR})

add_custom_target(build_kernel_host ALL
    COMMAND ${CCEC} ${AICORE_FLAGS} ${LIBMEGA_EXTRA_FLAGS} ${AICORE_INCLUDE_DIR} ${AICORE_AIC_FLAGS} -o kernel_aic.o ${AICORE_KERNEL_SRC}
    COMMAND ${CCEC} ${AICORE_FLAGS} ${LIBMEGA_EXTRA_FLAGS} ${AICORE_INCLUDE_DIR} ${AICORE_AIV_FLAGS} -DTILING_KEY_VAR -o kernel_aiv.o ${AICORE_KERNEL_SRC}
    COMMAND ${ASCEND_LD} -m aicorelinux -Ttext=0 -static -o kernel.o kernel_aic.o kernel_aiv.o
    COMMAND ld -r -b binary -o kernel_host.o kernel.o
    COMMAND ${CCEC} ${AICORE_FLAGS} ${LIBMEGA_EXTRA_FLAGS} ${AICORE_INCLUDE_DIR} ${AICORE_AIC_FLAGS} -o static_aic.o ${STATIC_AICORE_KERNEL_SRC}
    COMMAND ${CCEC} ${AICORE_FLAGS} ${LIBMEGA_EXTRA_FLAGS} ${AICORE_INCLUDE_DIR} ${AICORE_AIV_FLAGS} -DTILING_KEY_VAR -o static_aiv.o ${STATIC_AICORE_KERNEL_SRC}
    COMMAND ${ASCEND_LD} -m aicorelinux -Ttext=0 -static -o static_kernel.o static_aic.o static_aiv.o
    COMMAND ld -r -b binary -o static_kernel_host.o static_kernel.o
    WORKING_DIRECTORY ${MEGA_KERNEL_BUILD_DIR}
)

# this is to build the megakernel
set(LIBMEGA_FLAGS
    # -g
    -O2
    -fPIC
    -std=c++17 
)

set(LIBMEGA_INCLUDE_DIR
    -I${MK_SOURCE_DIR}/blade/builder/include
    -I${MK_SOURCE_DIR}/blade/runtime/include
    -I${ASCEND_TOOLKIT_HOME}/tools/tikicpulib/lib/include
    -I${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/include
    -I${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/include/experiment/msprof
    -I${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/include/experiment/msprof/toolchain
    -I${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/pkg_inc
    -I${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/pkg_inc/profiling
)

set(LIBMEGA_LINK_DIR
    -L${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/lib64
    -L/home/gcc-10.3.0-home/lib64/
)

set(LIBMEGA_SRC ${MK_SOURCE_DIR}/blade/runtime/core/megakernel.cpp)
set(LIBMEGA_PATH ${MEGA_KERNEL_BUILD_DIR}/libmega.so)

add_custom_target(build_libmega ALL
    COMMAND g++ ${LIBMEGA_FLAGS} ${LIBMEGA_EXTRA_FLAGS} ${LIBMEGA_INCLUDE_DIR} -o libmega_cpu.o -c ${LIBMEGA_SRC}
    COMMAND g++ -shared -o ${LIBMEGA_PATH} libmega_cpu.o kernel_host.o static_kernel_host.o ${LIBMEGA_LINK_DIR} -lascendcl -lruntime -lasrtc -lascendalog -lacl_rtc -lascend_dump -lascendc_runtime -lc -lgcc_s -lc_sec
    WORKING_DIRECTORY ${MEGA_KERNEL_BUILD_DIR}
)

add_dependencies(build_libmega build_kernel_host)

# this is to build the libaicpumanager.so
set(AICPU_MANAGER_SRC ${MK_SOURCE_DIR}/blade/runtime/core/aicpu_manager.cpp)
set(AICPU_MANAGER_LIB_PATH ${MEGA_KERNEL_BUILD_DIR}/libaicpu_manager.so)

if(DEFINED ENV{ENABLE_PLATFORM_A5} AND "$ENV{ENABLE_PLATFORM_A5}" STREQUAL "ON" AND NOT CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64")
    set(AICPU_MANAGER_GXX
        "${AARCH64_CROSS_CXX}"
        CACHE FILEPATH "Path to aarch64-none-linux-gnu-g++ for aicpu_manager"
        FORCE
    )
endif()

if(DEFINED ENV{ENABLE_PLATFORM_A5} AND "$ENV{ENABLE_PLATFORM_A5}" STREQUAL "ON" AND CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64")
    set(AICPU_MANAGER_GXX
        "g++"
        CACHE FILEPATH "Path to g++ for aicpu_manager"
        FORCE
    )
endif()


if (DEFINED ENV{ENABLE_PLATFORM_A3} AND "$ENV{ENABLE_PLATFORM_A3}" STREQUAL "ON")
    set(AICPU_MANAGER_GXX
        "/home/gcc-10.3.0-home/bin/g++"
        CACHE FILEPATH "Path to g++ 10.3.x for aicpu_manager"
    )
    if (NOT EXISTS "${AICPU_MANAGER_GXX}")
        message(FATAL_ERROR
            "AICPU_MANAGER_GXX does not exist: ${AICPU_MANAGER_GXX}"
        )
    endif()
endif()

add_custom_command(
    OUTPUT ${AICPU_MANAGER_LIB_PATH}
    COMMAND ${AICPU_MANAGER_GXX}
            #${AARCH64_CROSS_B_FLAGS}
            ${LIBMEGA_FLAGS}
            -march=armv8-a+nolse
            -mno-outline-atomics
            -shared
            #-static-libstdc++ -static-libgcc
            ${LIBMEGA_EXTRA_FLAGS}
            -I${MK_SOURCE_DIR}/blade/builder/include
            -I${MK_SOURCE_DIR}/blade/runtime/include
            -I${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/include
            ${AICPU_MANAGER_SRC}
            -o ${AICPU_MANAGER_LIB_PATH}
    DEPENDS
        ${AICPU_MANAGER_SRC}
        ${MK_SOURCE_DIR}/blade/runtime/include/utils.h
        ${MK_SOURCE_DIR}/blade/runtime/include/aicpu_prof.h
        ${MK_SOURCE_DIR}/blade/runtime/include/aicpu_manager.h
        ${MK_SOURCE_DIR}/blade/runtime/include/mix_core_selection.h
    WORKING_DIRECTORY ${MEGA_KERNEL_BUILD_DIR}
    VERBATIM
)

add_custom_target(build_aicpu_manager_lib ALL
    DEPENDS ${AICPU_MANAGER_LIB_PATH}
)

install(FILES ${AICPU_MANAGER_LIB_PATH}
    DESTINATION ${MK_OUTPUT_DIR}
)

install(PROGRAMS ${LIBMEGA_PATH}
    DESTINATION ${MK_OUTPUT_DIR}/lib
)
