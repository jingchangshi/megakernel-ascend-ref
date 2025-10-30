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

set(LIBMEGA_EXTRA_FLAGS "")
if ($ENV{ENABLE_PROFILE} MATCHES "ON")
    message(STATUS "ENABLE_PROFILE is ON")
    set(LIBMEGA_EXTRA_FLAGS ${LIBMEGA_EXTRA_FLAGS} -DENABLE_PROFILE)
endif()

set(LIBMEGA_INCLUDE_DIR
    ${MK_INCLUDE_DIR}
    ${ASCEND_TOOLKIT_HOME}/tools/tikicpulib/lib/include
    ${ASCEND_TOOLKIT_HOME}/aarch64-linux/include
    ${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/experiment/msprof
)

set(LIBMEGA_LINK_DIR
    ${ASCEND_TOOLKIT_HOME}/aarch64-linux/lib64
)
set(MK_INCLUDE_DIR "${CMAKE_SOURCE_DIR}/include" CACHE PATH "主头文件目录")
# 设置输出目录
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${MK_OUTPUT_DIR}/lib)
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${MK_OUTPUT_DIR}/lib)

# 定义共享库目标
add_library(build_libmega SHARED
        ${MK_SOURCE_DIR}/src/megakernel.cpp
)

# 设置目标属性
set_target_properties(build_libmega PROPERTIES
        OUTPUT_NAME "mega"          # 输出文件名
        CXX_STANDARD 17            # C++标准
        POSITION_INDEPENDENT_CODE ON
)

# 包含目录配置
target_include_directories(build_libmega PUBLIC
        ${LIBMEGA_INCLUDE_DIR}
        # 可添加其他公共头文件路径
)

# 链接配置
target_link_directories(build_libmega PUBLIC
        ${LIBMEGA_LINK_DIR}
        "$ENV{ASCEND_TOOLKIT_HOME}/runtime/lib64"  # Ascend环境路径
)

# 依赖库链接
target_link_libraries(build_libmega PUBLIC
        ascendcl
        runtime
        ${MEGA_KERNEL_BUILD_DIR}/kernel_host.o
)

# 自动处理输出目录
add_custom_command(TARGET build_libmega POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E make_directory ${MK_OUTPUT_DIR}/lib
        COMMENT "Creating output directory"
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
