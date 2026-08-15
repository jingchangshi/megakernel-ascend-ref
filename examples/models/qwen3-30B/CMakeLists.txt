set(QWEN3_OUTPUT_DIR ${MK_OUTPUT_DIR}/examples/models/qwen3-30B)

# set(PYTHON_SITE_PACKAGES "/usr/local/python3.11.15/lib/python3.11/site-packages")
# set(TORCH_LIB_DIR   "/usr/local/python3.11.15/lib/python3.11/site-packages/torch/lib")
# set(TORCH_NPU_LIB_DIR "/usr/local/python3.11.15/lib/python3.11/site-packages/torch_npu/lib")


# 生成lib文件给pybind使用
set(TARGET_NAME "qwen3_30B_mk")
set(QWEN3_BUILD_DIR "${MK_BUILD_DIR}/examples/models/qwen3-30B")
set(SHMEM_INSTALL_DIR "$ENV{SHMEM_HOME_PATH}")
message("SHMEM_INSTALL_DIR:${SHMEM_INSTALL_DIR}")

file(GLOB_RECURSE SOURCE_FILES
    "${MK_SOURCE_DIR}/examples/models/qwen3-30B/common/*.cpp"
    "${MK_SOURCE_DIR}/examples/models/qwen3-30B/qwen3_model.cpp"
)

# skip_inactive_prepare.cpp provides SkipInactiveCtx::prepare(), which is
# instantiated by LaunchPlan<SkipInactiveCtx>::syncSerializedCbCtx() via SFINAE
# (has_prepare).  qwen3_model.cpp calls syncSerializedCbCtx() directly, so the
# symbol must be available at link time.  buildGraph.so compiles this file for
# the blockrt/glm5 path, but mega_pybind and qwen3_30B_mk bypass buildGraph,
# so they must compile it themselves.
set(SKIP_INACTIVE_PREPARE_SRC
    "${MK_SOURCE_DIR}/blade/builder/src/launch_plan/skip_inactive_prepare.cpp")

# add_executable(${TARGET_NAME} ${SOURCE_FILES})
add_library(${TARGET_NAME} SHARED ${SOURCE_FILES} ${SKIP_INACTIVE_PREPARE_SRC})

# 编译选项
target_compile_options(${TARGET_NAME} PRIVATE
    -O2
    -std=c++17
    -g
    ${LIBMEGA_EXTRA_FLAGS}
)

target_include_directories(${TARGET_NAME} PRIVATE
    "${MK_SOURCE_DIR}/blade/builder/include"
    "${MK_SOURCE_DIR}/examples/callbacks"
    "${MK_SOURCE_DIR}/blade/runtime/include"
    "${MK_SOURCE_DIR}/examples/models/qwen3-30B/common"
    "${MK_SOURCE_DIR}/examples/operators"
    "${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/include"
    "${ASCEND_TOOLKIT_HOME}/tools/tikicpulib/lib/include"
    "${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/include/experiment/msprof"
    "${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/include/aclnn/opdev"
    "${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/include/aclnn"
    "${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/pkg_inc"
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
    "${MK_OUTPUT_DIR}/lib"
    "${CMAKE_BINARY_DIR}/blade/runtime"
    "${CMAKE_BINARY_DIR}/blade/builder/src"
    "${CMAKE_BINARY_DIR}/examples/operators"
    "${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/lib64"
    "${SHMEM_INSTALL_DIR}/shmem/lib"
    "${SHMEM_INSTALL_DIR}/memfabric_hybrid/lib"
    "/usr/local/Ascend/driver/lib64/common/"
)

# message(STATUS "PYTHON_SITE_PACKAGES = ${PYTHON_SITE_PACKAGES}")
# message(STATUS "TORCH_LIB_DIR = ${TORCH_LIB_DIR}")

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
    mk_system_builder
    # ${PYTHON_SITE_PACKAGES}/torch/lib/libc10.so
    # ${PYTHON_SITE_PACKAGES}/torch/lib/libtorch.so
    # ${PYTHON_SITE_PACKAGES}/torch/lib/libtorch_python.so
    # ${PYTHON_SITE_PACKAGES}/torch_npu/lib/libtorch_npu.so
    -Wl,--whole-archive mk_operators -Wl,--no-whole-archive
)

add_dependencies(${TARGET_NAME} build_libmega)

set_target_properties(${TARGET_NAME} PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${QWEN3_BUILD_DIR}"
    BUILD_RPATH "${CMAKE_BINARY_DIR}/blade/runtime/core;${CMAKE_BINARY_DIR}/blade/builder/src;${CMAKE_BINARY_DIR}/examples/operators;${MK_OUTPUT_DIR}/lib;${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/lib64"
    INSTALL_RPATH "$ORIGIN;$ORIGIN/../../../lib;${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/lib64"
)

install(TARGETS ${TARGET_NAME}
    DESTINATION "${MK_OUTPUT_DIR}/examples/models/qwen3-30B"
)

pybind11_add_module(mega_pybind service.cpp qwen3_model.cpp common/communication.cpp ${SKIP_INACTIVE_PREPARE_SRC})

# 确保包含 Python 头文件目录
target_include_directories(mega_pybind PRIVATE
    "${MK_SOURCE_DIR}/blade/builder/include"
    "${MK_SOURCE_DIR}/blade/runtime/include"
    "${MK_SOURCE_DIR}/examples/callbacks"
    "${MK_SOURCE_DIR}/examples/models/qwen3-30B/common"
    "${MK_SOURCE_DIR}/examples/operators"
    "${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/include"
    "${ASCEND_TOOLKIT_HOME}/tools/tikicpulib/lib/include"
    "${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/include/experiment/msprof"
    "${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/include/aclnn/opdev"
    "${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/include/aclnn"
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
    "${MK_OUTPUT_DIR}/lib"
    "${CMAKE_BINARY_DIR}/blade/runtime"
    "${CMAKE_BINARY_DIR}/blade/builder/src"
    "${CMAKE_BINARY_DIR}/examples/operators"
    "${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/lib64"
    "${SHMEM_INSTALL_DIR}/shmem/lib"
    "${SHMEM_INSTALL_DIR}/memfabric_hybrid/lib"
    "/usr/local/Ascend/driver/lib64/common/"
    # "${TORCH_LIB_DIR}"
    # "${PYTHON_SITE_PACKAGES}/torch_npu/lib"
)

target_compile_options(mega_pybind PRIVATE
    # -g
    -O2
    -std=c++17
    -fvisibility=default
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
    # ${PYTHON_SITE_PACKAGES}/torch/lib/libc10.so
    # ${PYTHON_SITE_PACKAGES}/torch/lib/libtorch.so
    # ${PYTHON_SITE_PACKAGES}/torch/lib/libtorch_python.so
    # ${PYTHON_SITE_PACKAGES}/torch_npu/lib/libtorch_npu.so
    -Wl,--whole-archive mk_system_builder -Wl,--no-whole-archive
    -Wl,--whole-archive mk_operators -Wl,--no-whole-archive
)

add_dependencies(mega_pybind build_libmega)

set_target_properties(mega_pybind PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${QWEN3_BUILD_DIR}"
    BUILD_RPATH "${CMAKE_BINARY_DIR}/blade/runtime/core;${CMAKE_BINARY_DIR}/blade/builder/src;${CMAKE_BINARY_DIR}/examples/operators;${MK_OUTPUT_DIR}/lib;${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/lib64"
    INSTALL_RPATH "$ORIGIN;$ORIGIN/../../../lib;${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/lib64"
)

install(TARGETS mega_pybind LIBRARY DESTINATION ${QWEN3_OUTPUT_DIR})
