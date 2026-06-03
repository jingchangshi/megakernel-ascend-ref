set(MQ_OUTPUT_DIR ${MK_OUTPUT_DIR}/examples/qwen3-30B)
set(MOE_CB_SRC ${MK_SOURCE_DIR}/src/cb.cpp)

# 生成lib文件给pybind使用
set(TARGET_NAME "qwen3_30B_mk")
set(BUILD_DIR "${MK_BUILD_DIR}/examples/qwen3-30B")
set(SHMEM_INSTALL_DIR "$ENV{SHMEM_HOME_PATH}")
message("SHMEM_INSTALL_DIR:${SHMEM_INSTALL_DIR}")

file(GLOB_RECURSE SOURCE_FILES
        "${MK_SOURCE_DIR}/examples/qwen3-30B/common/*.cpp"
        "${MK_SOURCE_DIR}/examples/qwen3-30B/qwen3_model.cpp"
)

# add_executable(${TARGET_NAME} ${SOURCE_FILES})
add_library(${TARGET_NAME} SHARED ${SOURCE_FILES})

# 编译选项
target_compile_options(${TARGET_NAME} PRIVATE
        -O2
        -std=c++17
        -g
        ${LIBMEGA_EXTRA_FLAGS}
)

target_include_directories(${TARGET_NAME} PRIVATE
        "${ASCEND_TOOLKIT_HOME}/aarch64-linux/include"
        "${ASCEND_TOOLKIT_HOME}/tools/tikicpulib/lib/include"
        "${MK_INCLUDE_DIR}"
        "${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/experiment/msprof"
        "${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/aclnn/opdev"
        "${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/aclnn"
        "${ASCEND_TOOLKIT_HOME}/aarch64-linux/pkg_inc"
        "${MK_SOURCE_DIR}/examples/qwen3-30B/common"
        "${MK_SOURCE_DIR}/examples/qwen3-30B/op"
        "${MK_SOURCE_DIR}/operators"
        "${SHMEM_INSTALL_DIR}/shmem/include"
        "${SHMEM_INSTALL_DIR}/shmem/include/host"
        "${SHMEM_INSTALL_DIR}/shmem/include/host_device"
        "${SHMEM_INSTALL_DIR}/shmem/include/device"
        "${SHMEM_INSTALL_DIR}/shmem/include/internal/host"
        "${SHMEM_INSTALL_DIR}/shmem/include/internal/device"
        "${SHMEM_INSTALL_DIR}/shmem/src/device"
        "${SHMEM_INSTALL_DIR}/memfabric_hybrid/include/smem/host/"
        "${SHMEM_INSTALL_DIR}/memfabric_hybrid/include/smem/device/"
        "${ASCEND_TOOLKIT_HOME}/include"
        "${ASCEND_TOOLKIT_HOME}/include/experiment/runtime"
        "${ASCEND_TOOLKIT_HOME}/include/experiment/msprof"
        "${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/interface"
        "${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw"
        "${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/impl"
        "${SHMEM_INSTALL_DIR}/3rdparty/memfabric_hybrid/output/smem/include/smem/host/"
        "${SHMEM_INSTALL_DIR}/3rdparty/memfabric_hybrid/output/smem/include/smem/device/"
)

target_link_directories(${TARGET_NAME} PRIVATE
        "${ASCEND_TOOLKIT_HOME}/aarch64-linux/lib64"
        "${MK_OUTPUT_DIR}/lib"
        "/usr/local/Ascend/driver/lib64/common/"
        "${SHMEM_INSTALL_DIR}/shmem/lib"
        "${SHMEM_INSTALL_DIR}/memfabric_hybrid/lib"
        "${CMAKE_BINARY_DIR}/system/src/core"
        "${CMAKE_BINARY_DIR}/system/src/atrt"
        "${CMAKE_BINARY_DIR}/operators"
)

target_link_libraries(${TARGET_NAME} PRIVATE
        ascendcl
        runtime
        stdc++
        mega
        nnopbase
        m
        platform
        tiling_api
        register
        ascendalog
        shmem
        mk_system_atrt
        -Wl,--whole-archive mk_operators -Wl,--no-whole-archive
)

add_dependencies(${TARGET_NAME} build_libmega)

set_target_properties(${TARGET_NAME} PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${BUILD_DIR}"
        BUILD_RPATH "${CMAKE_BINARY_DIR}/system/src/core;${CMAKE_BINARY_DIR}/system/src/atrt;${CMAKE_BINARY_DIR}/operators;${MK_OUTPUT_DIR}/lib;${ASCEND_TOOLKIT_HOME}/aarch64-linux/lib64"
        INSTALL_RPATH "$ORIGIN;$ORIGIN/../../lib;${ASCEND_TOOLKIT_HOME}/aarch64-linux/lib64"
)

install(TARGETS ${TARGET_NAME}
        DESTINATION "${MK_OUTPUT_DIR}/examples/qwen3-30B"
)

# pybind
list(APPEND CMAKE_PREFIX_PATH ${pybind11_DIR})
find_package(pybind11 REQUIRED)

pybind11_add_module(mega_pybind service.cpp qwen3_model.cpp common/communication.cpp)

# 确保包含 Python 头文件目录
target_include_directories(mega_pybind PRIVATE
    "${ASCEND_TOOLKIT_HOME}/aarch64-linux/include"
    "${ASCEND_TOOLKIT_HOME}/tools/tikicpulib/lib/include"
    "${MK_INCLUDE_DIR}"
    "${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/experiment/msprof"
    "${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/aclnn/opdev"
    "${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/aclnn"
    "${MK_SOURCE_DIR}/examples/qwen3-30B/common"
    "${MK_SOURCE_DIR}/examples/qwen3-30B/op"
    "${MK_SOURCE_DIR}/operators"
    "${SHMEM_INSTALL_DIR}/shmem/include"
    "${SHMEM_INSTALL_DIR}/shmem/include/host"
    "${SHMEM_INSTALL_DIR}/shmem/include/host_device"
    "${SHMEM_INSTALL_DIR}/shmem/include/device"
    "${SHMEM_INSTALL_DIR}/shmem/include/internal/host"
    "${SHMEM_INSTALL_DIR}/shmem/include/internal/device"
    "${SHMEM_INSTALL_DIR}/memfabric_hybrid/include/smem/host/"
    "${SHMEM_INSTALL_DIR}/memfabric_hybrid/include/smem/device/"
    "${ASCEND_TOOLKIT_HOME}/include"
    "${ASCEND_TOOLKIT_HOME}/include/experiment/runtime"
    "${ASCEND_TOOLKIT_HOME}/include/experiment/msprof"
    "${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/interface"
    "${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw"
    "${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/impl"
    "${SHMEM_INSTALL_DIR}/3rdparty/memfabric_hybrid/output/smem/include/smem/host/"
    "${SHMEM_INSTALL_DIR}/3rdparty/memfabric_hybrid/output/smem/include/smem/device/"
)

target_link_directories(mega_pybind PRIVATE
    "${ASCEND_TOOLKIT_HOME}/aarch64-linux/lib64"
    "${MK_OUTPUT_DIR}/lib"
    "/usr/local/Ascend/driver/lib64/common/"
    "${CMAKE_BINARY_DIR}/system/src/core"
    "${CMAKE_BINARY_DIR}/system/src/atrt"
    "${CMAKE_BINARY_DIR}/operators"
    "${SHMEM_INSTALL_DIR}/shmem/lib"
    "${SHMEM_INSTALL_DIR}/memfabric_hybrid/lib"
)

target_compile_options(mega_pybind PRIVATE
        -O2
        -std=c++17
        -fvisibility=default
        -g
        ${LIBMEGA_EXTRA_FLAGS}
)

target_link_libraries(mega_pybind PRIVATE
        ascendcl
        runtime
        stdc++
        mega
        nnopbase
        m
        platform
        tiling_api
        register
        ascendalog
        shmem
        -Wl,--whole-archive mk_system_atrt -Wl,--no-whole-archive
        -Wl,--whole-archive mk_operators -Wl,--no-whole-archive
)

add_dependencies(mega_pybind build_libmega)

set_target_properties(mega_pybind PROPERTIES
    BUILD_RPATH "${CMAKE_BINARY_DIR}/system/src/core;${CMAKE_BINARY_DIR}/system/src/atrt;${CMAKE_BINARY_DIR}/operators;${MK_OUTPUT_DIR}/lib;${MK_OUTPUT_DIR}/examples/qwen3-30B;${ASCEND_TOOLKIT_HOME}/aarch64-linux/lib64"
    INSTALL_RPATH "$ORIGIN;$ORIGIN/../../lib;$ORIGIN/../../../lib;${ASCEND_TOOLKIT_HOME}/aarch64-linux/lib64"
)

install(TARGETS mega_pybind LIBRARY DESTINATION ${MQ_OUTPUT_DIR})

message(STATUS "BUILD_KERNELS = ${BUILD_KERNELS}")
if(BUILD_KERNELS STREQUAL "ON")
    add_subdirectory(kernel)
endif()
