set(LIBREGISTRY_INCLUDE_DIR
        -I${MK_SRC_DIR}
        -I${MK_SRC_DIR}/atrt
        -I${MK_SRC_DIR}/atrt/registry
        -I${MK_INCLUDE_DIR}
        -I${MK_INCLUDE_DIR}/atrt
        -I${MK_INCLUDE_DIR}/atrt/registry
        -I${MK_INCLUDE_DIR}/atrt/graph
        -I${MK_OPERATOR_DIR}/matmul
        -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include
        )

set(LIBREGISTRY_PATH ${CMAKE_CURRENT_BINARY_DIR}/libregistry.so)

add_custom_target(build_libregistry ALL
        COMMAND g++ -std=c++17 -mno-outline-atomics -fPIC ${LIBMEGA_FLAGS} ${LIBMEGA_EXTRA_FLAGS} ${LIBREGISTRY_INCLUDE_DIR} -o libregistry.o -c ${MK_SRC_DIR}/atrt/registry/op_registry.cpp
        COMMAND g++ -std=c++17 -mno-outline-atomics -fPIC ${LIBMEGA_FLAGS} ${LIBMEGA_EXTRA_FLAGS} ${LIBREGISTRY_INCLUDE_DIR} -o libopBuilder.o -c ${MK_SRC_DIR}/atrt/registry/op_builder.cpp
        COMMAND g++ -std=c++17 -mno-outline-atomics -fPIC ${LIBMEGA_FLAGS} ${LIBMEGA_EXTRA_FLAGS} ${LIBREGISTRY_INCLUDE_DIR} -o libopSchema.o -c ${MK_SRC_DIR}/atrt/registry/op_schema.cpp
        COMMAND g++ -std=c++17 -mno-outline-atomics -fPIC ${LIBMEGA_FLAGS} ${LIBMEGA_EXTRA_FLAGS} ${LIBREGISTRY_INCLUDE_DIR} -o libkernelOperator.o -c ${MK_SRC_DIR}/atrt/registry/kernel_operator.cpp
        COMMAND g++ -std=c++17 -mno-outline-atomics -fPIC ${LIBMEGA_FLAGS} ${LIBMEGA_EXTRA_FLAGS} ${LIBREGISTRY_INCLUDE_DIR} -o liboperators.o -c ${MK_OPERATOR_DIR}/matmul/register_matmul.cpp
        COMMAND g++ -std=c++17 -shared -fPIC -static-libgcc -o libregistry.so libregistry.o libopBuilder.o libopSchema.o liboperators.o libkernelOperator.o
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        )

set(LIBBUILDGRAPH_INCLUDE_DIR
        -I${MK_SRC_DIR}
        -I${MK_SRC_DIR}/atrt
        -I${MK_SRC_DIR}/atrt/registry
        -I${MK_SRC_DIR}/atrt/tiling
        -I${MK_INCLUDE_DIR}
        -I${MK_INCLUDE_DIR}/atrt
        -I${MK_INCLUDE_DIR}/atrt/registry
        -I${MK_INCLUDE_DIR}/atrt/graph
        -I${MK_OPERATOR_DIR}/matmul
        -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include
        )

set(LIBBUILDGRAPH_PATH ${CMAKE_CURRENT_BINARY_DIR}/libbuildGraph.so)

add_custom_target(build_libbuildGraph ALL
        COMMAND g++ -std=c++17 -mno-outline-atomics -fPIC ${LIBMEGA_FLAGS} ${LIBMEGA_EXTRA_FLAGS} ${LIBBUILDGRAPH_INCLUDE_DIR} -o libgraph.o -c ${MK_SRC_DIR}/atrt/graph/graph.cpp
        COMMAND g++ -std=c++17 -mno-outline-atomics -fPIC ${LIBMEGA_FLAGS} ${LIBMEGA_EXTRA_FLAGS} ${LIBBUILDGRAPH_INCLUDE_DIR} -o liblaunchPlanner.o -c ${MK_SRC_DIR}/atrt/launch_planner.cpp
        COMMAND g++ -std=c++17 -mno-outline-atomics -fPIC ${LIBMEGA_FLAGS} ${LIBMEGA_EXTRA_FLAGS} ${LIBBUILDGRAPH_INCLUDE_DIR} -o libmemoryPlanner.o -c ${MK_SRC_DIR}/atrt/memory_planner.cpp
        COMMAND g++ -std=c++17 -mno-outline-atomics -fPIC ${LIBMEGA_FLAGS} ${LIBMEGA_EXTRA_FLAGS} ${LIBBUILDGRAPH_INCLUDE_DIR} -o libopGraphOptimizer.o -c ${MK_SRC_DIR}/atrt/optimizer/op_graph_optimizer.cpp
        COMMAND g++ -std=c++17 -mno-outline-atomics -fPIC ${LIBMEGA_FLAGS} ${LIBMEGA_EXTRA_FLAGS} ${LIBBUILDGRAPH_INCLUDE_DIR} -o libtileGraphOptimizer.o -c ${MK_SRC_DIR}/atrt/optimizer/tile_graph_optimizer.cpp
        COMMAND g++ -std=c++17 -mno-outline-atomics -fPIC ${LIBMEGA_FLAGS} ${LIBMEGA_EXTRA_FLAGS} ${LIBBUILDGRAPH_INCLUDE_DIR} -o libtileGraphBuilder.o -c ${MK_SRC_DIR}/atrt/tiling/tile_graph_builder.cpp
        COMMAND g++ -std=c++17 -mno-outline-atomics -fPIC ${LIBMEGA_FLAGS} ${LIBMEGA_EXTRA_FLAGS} ${LIBBUILDGRAPH_INCLUDE_DIR} -o libpartition.o -c ${MK_SRC_DIR}/atrt/tiling/partition.cpp
        COMMAND g++ -std=c++17 -mno-outline-atomics -fPIC ${LIBMEGA_FLAGS} ${LIBMEGA_EXTRA_FLAGS} ${LIBBUILDGRAPH_INCLUDE_DIR} -o libcbCtx.o -c ${MK_SRC_DIR}/atrt/runtime/cb_ctx.cpp
        COMMAND g++ -std=c++17 -mno-outline-atomics -fPIC ${LIBMEGA_FLAGS} ${LIBMEGA_EXTRA_FLAGS} ${LIBBUILDGRAPH_INCLUDE_DIR} -o libgraphCache.o -c ${MK_SRC_DIR}/atrt/graph_cache.cpp
        COMMAND g++ -std=c++17 -mno-outline-atomics -fPIC ${LIBMEGA_FLAGS} ${LIBMEGA_EXTRA_FLAGS} ${LIBBUILDGRAPH_INCLUDE_DIR} -o libtileGraphDebug.o -c ${MK_SRC_DIR}/atrt/tiling/tile_graph_debug.cpp
        COMMAND g++ -std=c++17 -mno-outline-atomics -fPIC ${LIBMEGA_FLAGS} ${LIBMEGA_EXTRA_FLAGS} ${LIBBUILDGRAPH_INCLUDE_DIR} -o libbufferManager.o -c ${MK_SRC_DIR}/atrt/buffer/buffer_manager.cpp
        COMMAND g++ -std=c++17 -mno-outline-atomics -fPIC ${LIBMEGA_FLAGS} ${LIBMEGA_EXTRA_FLAGS} ${LIBBUILDGRAPH_INCLUDE_DIR} -o libkernelFusion.o -c ${MK_SRC_DIR}/atrt/fusion/kernel_fusion.cpp
        COMMAND g++ -std=c++17 -shared -fPIC -static-libgcc -o ${LIBBUILDGRAPH_PATH} libgraph.o liblaunchPlanner.o libmemoryPlanner.o libopGraphOptimizer.o libtileGraphOptimizer.o libtileGraphBuilder.o libpartition.o libcbCtx.o libgraphCache.o libtileGraphDebug.o libbufferManager.o libkernelFusion.o
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        )

add_dependencies(build_libregistry build_libbuildGraph)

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

if(TORCH_PYTHON_PATH)
    set(TORCH_PYTHON_INCLUDE_DIR "${TORCH_PYTHON_PATH}/include")
    set(TORCH_LIB_DIR "${TORCH_PYTHON_PATH}/lib")
    message(STATUS "Found torch include at ${TORCH_PYTHON_INCLUDE_DIR}")
else()
    message(FATAL_ERROR "torch not found via Python")
endif()

# 绑定注册、组图和运行接口
pybind11_add_module(ascendmk_rt
        ${MK_SOURCE_DIR}/system/python/rtBind.cpp
        )

# 设置 C++17 标准
target_compile_features(ascendmk_rt PRIVATE cxx_std_17)

# 添加包含路径 (binding.cpp 需要访问 ACL 头文件和 megakernel 头文件)

target_include_directories(ascendmk_rt PRIVATE
        ${MK_INCLUDE_DIR}
        ${MK_SRC_DIR}
        ${MK_SRC_DIR}/atrt/registry
        ${MK_SOURCE_DIR}
        ${ASCEND_TOOLKIT_HOME}/aarch64-linux/include
        ${ASCEND_TOOLKIT_HOME}/tools/tikicpulib/lib/include
        ${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/experiment/msprof
        ${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/aclnn/opdev
        ${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/aclnn
        ${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw
        ${ASCEND_TOOLKIT_HOME}/acllib/include
        ${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/impl
        ${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/interface
        ${ASCEND_TOOLKIT_HOME}/aarch64-linux/pkg_inc
        ${ASCEND_TOOLKIT_HOME}/aarch64-linux/tikcpp/tikcfw
        ${PYTHON_SITE_PACKAGES}/torch/include
        ${PYTHON_SITE_PACKAGES}/torch/include/torch/csrc/api/include
        ${TORCH_PYTHON_INCLUDE_DIR}
        ${TORCH_PYTHON_INCLUDE_DIR}/torch/csrc/api/include
        )

# 链接 libmega.so 和 ACL 库
# 注意：ascendmk_rt 必须依赖 build_libmega，否则链接时找不到 libmega.so
add_dependencies(ascendmk_rt build_libmega build_libregistry)

target_link_libraries(ascendmk_rt PRIVATE
        ${LIBMEGA_BUILD_DIR}/libmega.so
        ${CMAKE_CURRENT_BINARY_DIR}/libregistry.so
        ${CMAKE_CURRENT_BINARY_DIR}/libbuildGraph.so
        ${ASCEND_TOOLKIT_HOME}/aarch64-linux/lib64/libascendcl.so
        ${PYTHON_SITE_PACKAGES}/torch/lib/libc10.so
        ${PYTHON_SITE_PACKAGES}/torch/lib/libtorch.so
        ${PYTHON_SITE_PACKAGES}/torch/lib/libtorch_python.so
        ${PYTHON_SITE_PACKAGES}/torch_npu/lib/libtorch_npu.so
        )

# 安装 Python 模块
install(TARGETS ascendmk_rt
        LIBRARY DESTINATION ${MK_OUTPUT_DIR}/lib/
        )

# 绑定依赖语义接口
pybind11_add_module(ascendmk_dp
        ${MK_SOURCE_DIR}/system/python/dpBind.cpp
        )

# 设置 C++17 标准
target_compile_features(ascendmk_dp PRIVATE cxx_std_17)

target_include_directories(ascendmk_dp PRIVATE
        ${MK_INCLUDE_DIR}
        ${MK_SRC_DIR}
        ${MK_SRC_DIR}/atrt/registry
        ${MK_SOURCE_DIR}
        ${PYTHON_SITE_PACKAGES}/torch/include
        ${PYTHON_SITE_PACKAGES}/torch/include/torch/csrc/api/include
        ${TORCH_PYTHON_INCLUDE_DIR}
        ${TORCH_PYTHON_INCLUDE_DIR}/torch/csrc/api/include
        )

# 链接 libmega.so 和 ACL 库
# 注意：ascendmk_rt 必须依赖 build_libmega，否则链接时找不到 libmega.so
add_dependencies(ascendmk_dp build_libmega build_libregistry)

target_link_libraries(ascendmk_dp PRIVATE
        ${LIBMEGA_BUILD_DIR}/libmega.so
        ${CMAKE_CURRENT_BINARY_DIR}/libregistry.so
        ${CMAKE_CURRENT_BINARY_DIR}/libbuildGraph.so
        ${ASCEND_TOOLKIT_HOME}/aarch64-linux/lib64/libascendcl.so
        ${PYTHON_SITE_PACKAGES}/torch/lib/libc10.so
        ${PYTHON_SITE_PACKAGES}/torch/lib/libtorch.so
        ${PYTHON_SITE_PACKAGES}/torch/lib/libtorch_python.so
        ${PYTHON_SITE_PACKAGES}/torch_npu/lib/libtorch_npu.so
        )

# 安装 Python 模块
install(TARGETS ascendmk_dp
        LIBRARY DESTINATION ${MK_OUTPUT_DIR}/lib/
        )