 # this is to build the aicore kernel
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
    #--cce-enable-print
    #-D__ENABLE_ASCENDC_PRINTF__
    #-DASCENDC_DUMP
)
# !! --cce-enable-print/-D__ENABLE_ASCENDC_PRINTF__/-DASCENDC_DUMP编译选项接入sglang后aicore Kernel调用会有问题，仅在单算子调试可用 !!

set(AICORE_INCLUDE_DIR
    -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw
    -I${ASCEND_TOOLKIT_HOME}/acllib/include
    -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/impl
    -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/interface
    -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/pkg_inc/runtime/runtime
    -I${MK_INCLUDE_DIR}
    -I${MK_INCLUDE_DIR}/core
)

set(AICORE_AIC_FLAGS
    -D__AIC__ 
    --cce-aicore-arch=dav-c220-cube
)

set(AICORE_AIV_FLAGS
    -D__AIV__ 
    --cce-aicore-arch=dav-c220-vec
)

set(AI_KERNEL_SRC ${MK_SOURCE_DIR}/system/src/core/aicore.cpp)
set(MEGA_KERNEL_BUILD_DIR ${CMAKE_CURRENT_BINARY_DIR})

add_custom_target(build_kernel_host ALL
    COMMAND ${CCEC} ${AICORE_FLAGS} ${LIBMEGA_EXTRA_FLAGS} ${AICORE_INCLUDE_DIR} ${AICORE_AIC_FLAGS} -o kernel_aic.o ${AI_KERNEL_SRC}
    COMMAND ${CCEC} ${AICORE_FLAGS} ${LIBMEGA_EXTRA_FLAGS} ${AICORE_INCLUDE_DIR} ${AICORE_AIV_FLAGS} -DTILING_KEY_VAR -o kernel_aiv.o ${AI_KERNEL_SRC}
    COMMAND ${ASCEND_LD} -m aicorelinux -Ttext=0 -static -o kernel.o kernel_aic.o kernel_aiv.o
    COMMAND ld -r -b binary -o kernel_host.o kernel.o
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
    -I${MK_INCLUDE_DIR}
    -I${MK_INCLUDE_DIR}/core
    -I${ASCEND_TOOLKIT_HOME}/tools/tikicpulib/lib/include
    -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include
    -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/experiment/msprof
    -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/pkg_inc
)

set(LIBMEGA_LINK_DIR
    -L${ASCEND_TOOLKIT_HOME}/aarch64-linux/lib64
)

set(LIBMEGA_SRC ${MK_SOURCE_DIR}/system/src/core/megakernel.cpp)
set(LIBMEGA_PATH ${MEGA_KERNEL_BUILD_DIR}/libmega.so)

add_custom_target(build_libmega ALL
    COMMAND g++ ${LIBMEGA_FLAGS} ${LIBMEGA_EXTRA_FLAGS} ${LIBMEGA_INCLUDE_DIR} -o libmega_cpu.o -c ${LIBMEGA_SRC}
    COMMAND ld -shared -o ${LIBMEGA_PATH} libmega_cpu.o kernel_host.o ${LIBMEGA_LINK_DIR} -lascendcl -lruntime -lasrtc -lascendalog -lacl_rtc -lascend_dump -lascendc_runtime
    WORKING_DIRECTORY ${MEGA_KERNEL_BUILD_DIR}
)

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

set(LIBREGISTRY_PATH ${REGISTRY_BUILD_DIR}/libregistry.so)

add_custom_target(build_libregistry ALL
COMMAND g++ -mno-outline-atomics ${LIBMEGA_FLAGS} ${LIBMEGA_EXTRA_FLAGS} ${LIBREGISTRY_INCLUDE_DIR} -o libregistry.o -c ${MK_SRC_DIR}/atrt/registry/op_registry.cpp
COMMAND g++ -mno-outline-atomics ${LIBMEGA_FLAGS} ${LIBMEGA_EXTRA_FLAGS} ${LIBREGISTRY_INCLUDE_DIR} -o libopBuilder.o -c ${MK_SRC_DIR}/atrt/registry/op_builder.cpp
COMMAND g++ -mno-outline-atomics ${LIBMEGA_FLAGS} ${LIBMEGA_EXTRA_FLAGS} ${LIBREGISTRY_INCLUDE_DIR} -o libopSchema.o -c ${MK_SRC_DIR}/atrt/registry/op_schema.cpp
COMMAND g++ -mno-outline-atomics -DENABLE_MK_DEFINE_OP ${LIBMEGA_FLAGS} ${LIBMEGA_EXTRA_FLAGS} ${LIBREGISTRY_INCLUDE_DIR} -o liboperators.o -c ${MK_OPERATOR_DIR}/matmul/register_matmul.cpp
COMMAND g++ -shared -static-libgcc -o ${LIBREGISTRY_PATH} libregistry.o libopBuilder.o libopSchema.o liboperators.o
WORKING_DIRECTORY ${REGISTRY_BUILD_DIR}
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

set(LIBBUILDGRAPH_PATH ${REGISTRY_BUILD_DIR}/libbuildGraph.so)

add_custom_target(build_libbuildGraph ALL
COMMAND g++ -mno-outline-atomics ${LIBMEGA_FLAGS} ${LIBMEGA_EXTRA_FLAGS} ${LIBBUILDGRAPH_INCLUDE_DIR} -o libgraph.o -c ${MK_SRC_DIR}/atrt/graph/graph.cpp
COMMAND g++ -mno-outline-atomics ${LIBMEGA_FLAGS} ${LIBMEGA_EXTRA_FLAGS} ${LIBBUILDGRAPH_INCLUDE_DIR} -o liblaunchPlanner.o -c ${MK_SRC_DIR}/atrt/launch_planner.cpp
COMMAND g++ -mno-outline-atomics ${LIBMEGA_FLAGS} ${LIBMEGA_EXTRA_FLAGS} ${LIBBUILDGRAPH_INCLUDE_DIR} -o libmemoryPlanner.o -c ${MK_SRC_DIR}/atrt/memory_planner.cpp
COMMAND g++ -mno-outline-atomics ${LIBMEGA_FLAGS} ${LIBMEGA_EXTRA_FLAGS} ${LIBBUILDGRAPH_INCLUDE_DIR} -o libopGraphOptimizer.o -c ${MK_SRC_DIR}/atrt/optimizer/op_graph_optimizer.cpp
COMMAND g++ -mno-outline-atomics ${LIBMEGA_FLAGS} ${LIBMEGA_EXTRA_FLAGS} ${LIBBUILDGRAPH_INCLUDE_DIR} -o libtileGraphOptimizer.o -c ${MK_SRC_DIR}/atrt/optimizer/tile_graph_optimizer.cpp
COMMAND g++ -mno-outline-atomics ${LIBMEGA_FLAGS} ${LIBMEGA_EXTRA_FLAGS} ${LIBBUILDGRAPH_INCLUDE_DIR} -o libtileGraphBuilder.o -c ${MK_SRC_DIR}/atrt/tiling/tile_graph_builder.cpp
COMMAND g++ -mno-outline-atomics ${LIBMEGA_FLAGS} ${LIBMEGA_EXTRA_FLAGS} ${LIBBUILDGRAPH_INCLUDE_DIR} -o libpartition.o -c ${MK_SRC_DIR}/atrt/tiling/partition.cpp
COMMAND g++ -mno-outline-atomics ${LIBMEGA_FLAGS} ${LIBMEGA_EXTRA_FLAGS} ${LIBBUILDGRAPH_INCLUDE_DIR} -o libcbCtx.o -c ${MK_SRC_DIR}/atrt/runtime/cb_ctx.cpp
COMMAND g++ -mno-outline-atomics ${LIBMEGA_FLAGS} ${LIBMEGA_EXTRA_FLAGS} ${LIBBUILDGRAPH_INCLUDE_DIR} -o libgraphCache.o -c ${MK_SRC_DIR}/atrt/graph_cache.cpp
COMMAND g++ -mno-outline-atomics ${LIBMEGA_FLAGS} ${LIBMEGA_EXTRA_FLAGS} ${LIBBUILDGRAPH_INCLUDE_DIR} -o libtileGraphDebug.o -c ${MK_SRC_DIR}/atrt/tiling/tile_graph_debug.cpp
COMMAND g++ -mno-outline-atomics ${LIBMEGA_FLAGS} ${LIBMEGA_EXTRA_FLAGS} ${LIBBUILDGRAPH_INCLUDE_DIR} -o libbufferManager.o -c ${MK_SRC_DIR}/atrt/buffer/buffer_manager.cpp
COMMAND g++ -mno-outline-atomics ${LIBMEGA_FLAGS} ${LIBMEGA_EXTRA_FLAGS} ${LIBBUILDGRAPH_INCLUDE_DIR} -o libkernelFusion.o -c ${MK_SRC_DIR}/atrt/fusion/kernel_fusion.cpp
COMMAND g++ -shared -static-libgcc -o ${LIBBUILDGRAPH_PATH} libgraph.o liblaunchPlanner.o libmemoryPlanner.o libopGraphOptimizer.o libtileGraphOptimizer.o libtileGraphBuilder.o libpartition.o libcbCtx.o libgraphCache.o libtileGraphDebug.o libbufferManager.o libkernelFusion.o
WORKING_DIRECTORY ${REGISTRY_BUILD_DIR}
)

add_dependencies(build_libmega build_kernel_host build_libregistry build_libbuildGraph)

# this is to build the libaicpumanager.so
set(AICPU_MANAGER_SRC ${MK_SOURCE_DIR}/system/src/core/aicpu_manager.cpp)
set(AICPU_MANAGER_LIB_PATH ${MEGA_KERNEL_BUILD_DIR}/libaicpu_manager.so)

set(AICPU_MANAGER_GXX
    "/home/gcc-10.3.0-home/bin/g++"
    CACHE FILEPATH "Path to g++ 10.3.x for aicpu_manager"
)

if (NOT EXISTS "${AICPU_MANAGER_GXX}")
    message(FATAL_ERROR
        "AICPU_MANAGER_GXX does not exist: ${AICPU_MANAGER_GXX}"
    )
endif()

add_custom_command(
    OUTPUT ${AICPU_MANAGER_LIB_PATH}
    COMMAND ${AICPU_MANAGER_GXX}
            ${LIBMEGA_FLAGS}
            -march=armv8-a+nolse
            -mno-outline-atomics
            -shared
            ${LIBMEGA_EXTRA_FLAGS}
            -I${MK_INCLUDE_DIR}
            -I${MK_INCLUDE_DIR}/core
            ${AICPU_MANAGER_SRC}
            -o ${AICPU_MANAGER_LIB_PATH}
    DEPENDS ${AICPU_MANAGER_SRC}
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
         OUTPUT_VARIABLE TORCH_PYTHON_PATH_RAW
         OUTPUT_STRIP_TRAILING_WHITESPACE
         ERROR_QUIET
)
# torch import 可能向 stdout 输出 TDT 日志，只取第一行
string(REGEX MATCH "^[^\n]+" TORCH_PYTHON_PATH "${TORCH_PYTHON_PATH_RAW}")
if(TORCH_PYTHON_PATH)
     set(TORCH_PYTHON_INCLUDE_DIR "${TORCH_PYTHON_PATH}/include")
     set(TORCH_LIB_DIR "${TORCH_PYTHON_PATH}/lib")
     message(STATUS "Found torch include at ${TORCH_PYTHON_INCLUDE_DIR}")
else()
     message(FATAL_ERROR "torch not found via Python")
endif()

# 定义 Python 模块名 (生成的文件名为 ascendmk_rt.cpython-xxx.so)
pybind11_add_module(ascendmk_rt
        ${MK_SOURCE_DIR}/python/binding.cpp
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
        ${Python3_LIBRARY_DIRS}/python3.11/site-packages/torch/include
        ${Python3_LIBRARY_DIRS}/python3.11/site-packages/torch/include/torch/csrc/api/include
        ${TORCH_PYTHON_INCLUDE_DIR}
        ${TORCH_PYTHON_INCLUDE_DIR}/torch/csrc/api/include
)

# 链接 libmega.so 和 ACL 库
# 注意：ascendmk_rt 必须依赖 build_libmega，否则链接时找不到 libmega.so
add_dependencies(ascendmk_rt build_libmega build_libregistry)

target_link_libraries(ascendmk_rt PRIVATE
        ${MEGA_KERNEL_BUILD_DIR}/libmega.so
        ${REGISTRY_BUILD_DIR}/libregistry.so
        ${REGISTRY_BUILD_DIR}/libbuildGraph.so
        ${ASCEND_TOOLKIT_HOME}/aarch64-linux/lib64/libascendcl.so
        ${Python3_LIBRARY_DIRS}/python3.11/site-packages/torch/lib/libc10.so
        ${Python3_LIBRARY_DIRS}/python3.11/site-packages/torch/lib/libtorch.so
        ${Python3_LIBRARY_DIRS}/python3.11/site-packages/torch/lib/libtorch_python.so
        ${Python3_LIBRARY_DIRS}/python3.11/site-packages/torch_npu/lib/libtorch_npu.so
)

# 安装 Python 模块
install(TARGETS ascendmk_rt
        LIBRARY DESTINATION ${MK_OUTPUT_DIR}/lib/
)