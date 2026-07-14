if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64")
    set(ARCH_PREFIX "aarch64-linux")
    set(CROSS_COMPILE ON)
else()
    set(ARCH_PREFIX "x86_64-linux")
    set(CROSS_COMPILE OFF)
endif()

set(LIBREGISTRY_INCLUDE_DIR
    -I${MK_SOURCE_DIR}/blade/builder/include
    -I${MK_SOURCE_DIR}/blade/runtime/include
    -I${MK_SOURCE_DIR}/examples/callbacks
    -I${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/include
)

set(LIBREGISTRY_PATH ${CMAKE_CURRENT_BINARY_DIR}/libregistry.so)

add_library(registry SHARED
    ${MK_SOURCE_DIR}/blade/builder/src/registry/op_registry.cpp
    ${MK_SOURCE_DIR}/blade/builder/src/registry/op_builder.cpp
    ${MK_SOURCE_DIR}/blade/builder/src/registry/op_schema.cpp
    ${MK_SOURCE_DIR}/blade/builder/src/registry/kernel_operator.cpp
    ${MK_SOURCE_DIR}/examples/operators/matmul/register/register_matmul.cpp
)

include(CheckCXXCompilerFlag)
check_cxx_compiler_flag("-mno-outline-atomics" SUPPORTS_MNO_OUTLINE_ATOMICS)

if (SUPPORTS_MNO_OUTLINE_ATOMICS)
    target_compile_options(registry PRIVATE -mno-outline-atomics)
else()
    message(WARNING "-mno-outline-atomics is not supported by the current compiler")
endif()

target_compile_options(registry PRIVATE
    -std=c++17
    -fPIC
    ${LIBMEGA_FLAGS}
    ${LIBMEGA_EXTRA_FLAGS}
    ${LIBREGISTRY_INCLUDE_DIR}
)

set_target_properties(registry PROPERTIES
    OUTPUT_NAME registry
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
)

set(LIBBUILDGRAPH_INCLUDE_DIR
    -I${MK_SOURCE_DIR}/blade/builder/include
    -I${MK_SOURCE_DIR}/blade/runtime/include
    -I${MK_SOURCE_DIR}/examples/callbacks
    -I${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/include
)

set(LIBBUILDGRAPH_PATH ${CMAKE_CURRENT_BINARY_DIR}/libbuildGraph.so)

add_library(buildGraph SHARED
    ${MK_SOURCE_DIR}/blade/builder/src/graph/graph.cpp
    ${MK_SOURCE_DIR}/blade/builder/src/launch_planner.cpp
    ${MK_SOURCE_DIR}/blade/builder/src/memory_planner.cpp
    ${MK_SOURCE_DIR}/blade/builder/src/optimizer/op_graph_optimizer.cpp
    ${MK_SOURCE_DIR}/blade/builder/src/optimizer/tile_graph_optimizer.cpp
    ${MK_SOURCE_DIR}/blade/builder/src/tiling/tile_graph_builder.cpp
    ${MK_SOURCE_DIR}/blade/builder/src/tiling/partition.cpp
    ${MK_SOURCE_DIR}/blade/builder/src/graph_cache.cpp
    ${MK_SOURCE_DIR}/blade/builder/src/tiling/tile_graph_debug.cpp
    ${MK_SOURCE_DIR}/blade/builder/src/buffer/buffer_manager.cpp
    ${MK_SOURCE_DIR}/blade/builder/src/fusion/kernel_fusion.cpp
)

if (SUPPORTS_MNO_OUTLINE_ATOMICS)
    target_compile_options(buildGraph PRIVATE -mno-outline-atomics)
else()
    message(WARNING "-mno-outline-atomics is not supported by the current compiler")
endif()

target_compile_options(buildGraph PRIVATE
    -std=c++17
    -fPIC
    ${LIBMEGA_FLAGS}
    ${LIBMEGA_EXTRA_FLAGS}
    ${LIBBUILDGRAPH_INCLUDE_DIR}
)

set_target_properties(buildGraph PROPERTIES
    OUTPUT_NAME buildGraph
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
)

# ==========================================
# Python Binding 编译 (新增部分)
# ==========================================

# 查找 Python 和 Pybind11
# 需要确保环境中安装了 pybind11 (pip install pybind11)
find_package(Python3 COMPONENTS Interpreter Development REQUIRED)
find_package(pybind11 REQUIRED)
find_library(ATEN_LIBRARY ATen HINTS /path/to/aten/lib)
 
execute_process(
    COMMAND ${Python3_EXECUTABLE} -c
    "import torch; print(torch.__path__[0])"
    OUTPUT_VARIABLE TORCH_PYTHON_PATH
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET
)

execute_process(
    COMMAND ${Python3_EXECUTABLE} -c
    "from distutils.sysconfig import get_python_lib; print(get_python_lib())"
    OUTPUT_VARIABLE PYTHON_SITE_PACKAGES
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET
)

if (DEFINED ENV{ENABLE_PLATFORM_A5} AND $ENV{ENABLE_PLATFORM_A5} STREQUAL "ON" AND NOT CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64")
    set(PYTHON_SITE_PACKAGES "/usr/local/lib64/python3.11/site-packages")
endif()

if(TORCH_PYTHON_PATH)
    set(TORCH_PYTHON_INCLUDE_DIR "${TORCH_PYTHON_PATH}/include")
    set(TORCH_LIB_DIR "${TORCH_PYTHON_PATH}/lib")
    message(STATUS "Found torch include at ${TORCH_PYTHON_INCLUDE_DIR}")
else()
    message(FATAL_ERROR "torch not found via Python")
endif()

# 绑定注册、组图和运行接口
pybind11_add_module(ascendmk_rt
    ${MK_SOURCE_DIR}/blade/builder/python/rt_bind.cpp
)
 
# 设置 C++17 标准
target_compile_features(ascendmk_rt PRIVATE cxx_std_17)

# 添加包含路径 (binding.cpp 需要访问 ACL 头文件和 megakernel 头文件)

target_include_directories(ascendmk_rt PRIVATE
    ${MK_SOURCE_DIR}/blade/builder/include
    ${MK_SOURCE_DIR}/blade/runtime/include
    ${MK_SOURCE_DIR}/examples/callbacks
    ${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/include
    ${ASCEND_TOOLKIT_HOME}/tools/tikicpulib/lib/include
    ${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/include/experiment/msprof
    ${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/include/experiment/msprof/toolchain
    ${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/include/aclnn/opdev
    ${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/include/aclnn
    ${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw
    ${ASCEND_TOOLKIT_HOME}/acllib/include
    ${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/impl
    ${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/interface
    ${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/pkg_inc
    ${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/tikcpp/tikcfw
    ${PYTHON_SITE_PACKAGES}/torch/include
    ${PYTHON_SITE_PACKAGES}/torch/include/torch/csrc/api/include
    ${TORCH_PYTHON_INCLUDE_DIR}
    ${TORCH_PYTHON_INCLUDE_DIR}/torch/csrc/api/include
)

# 链接 libmega.so 和 ACL 库
# 注意：ascendmk_rt 必须依赖 build_libmega，否则链接时找不到 libmega.so
add_dependencies(ascendmk_rt build_libmega registry buildGraph)
 
target_link_libraries(ascendmk_rt PRIVATE
    ${CMAKE_BINARY_DIR}/blade/runtime/libmega.so
    ${CMAKE_CURRENT_BINARY_DIR}/libregistry.so
    ${CMAKE_CURRENT_BINARY_DIR}/libbuildGraph.so
    ${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/lib64/libascendcl.so
    ${PYTHON_SITE_PACKAGES}/torch/lib/libc10.so
    ${PYTHON_SITE_PACKAGES}/torch/lib/libtorch.so
    ${PYTHON_SITE_PACKAGES}/torch/lib/libtorch_python.so
    ${PYTHON_SITE_PACKAGES}/torch_npu/lib/libtorch_npu.so
)

# 绑定依赖语义接口
pybind11_add_module(ascendmk_dp
    ${MK_SOURCE_DIR}/blade/builder/python/dp_bind.cpp
)

# 设置 C++17 标准
target_compile_features(ascendmk_dp PRIVATE cxx_std_17)

target_include_directories(ascendmk_dp PRIVATE
    ${MK_SOURCE_DIR}/blade/builder/include
    ${MK_SOURCE_DIR}/blade/runtime/include
    ${MK_SOURCE_DIR}/examples/callbacks
    ${PYTHON_SITE_PACKAGES}/torch/include
    ${PYTHON_SITE_PACKAGES}/torch/include/torch/csrc/api/include
    ${TORCH_PYTHON_INCLUDE_DIR}
    ${TORCH_PYTHON_INCLUDE_DIR}/torch/csrc/api/include
)
add_dependencies(ascendmk_dp build_libmega registry buildGraph)

target_link_libraries(ascendmk_dp PRIVATE
    ${CMAKE_BINARY_DIR}/blade/runtime/libmega.so
    ${CMAKE_CURRENT_BINARY_DIR}/libregistry.so
    ${CMAKE_CURRENT_BINARY_DIR}/libbuildGraph.so
    ${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/lib64/libascendcl.so
    ${PYTHON_SITE_PACKAGES}/torch/lib/libc10.so
    ${PYTHON_SITE_PACKAGES}/torch/lib/libtorch.so
    ${PYTHON_SITE_PACKAGES}/torch/lib/libtorch_python.so
    ${PYTHON_SITE_PACKAGES}/torch_npu/lib/libtorch_npu.so
)

# 安装 Python 模块
install(TARGETS ascendmk_rt LIBRARY DESTINATION ${MK_OUTPUT_DIR}/lib)
install(TARGETS ascendmk_dp LIBRARY DESTINATION ${MK_OUTPUT_DIR}/lib)
install(TARGETS registry DESTINATION ${MK_OUTPUT_DIR}/lib)
install(TARGETS buildGraph DESTINATION ${MK_OUTPUT_DIR}/lib)