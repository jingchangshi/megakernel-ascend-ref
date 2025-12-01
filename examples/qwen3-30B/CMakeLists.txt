set(MOE_CB_SRC ${MK_SOURCE_DIR}/src/cb.cpp)

add_library(qwen3-30B_cb SHARED ${MOE_CB_SRC})
target_compile_options(qwen3-30B_cb PRIVATE
        -O2
        -DENABLE_PROFILE
)
install(TARGETS qwen3-30B_cb
    LIBRARY DESTINATION ${MK_OUTPUT_DIR}/examples/qwen3-30B
)

set(TARGET_NAME "test_qwen3_30B")
set(BUILD_DIR "${MK_BUILD_DIR}/examples/qwen3-30B")
set(SHMEM_INSTALL_DIR /usr/local/Ascend/shmem/latest)

file(GLOB_RECURSE SOURCE_FILES
        "${MK_SOURCE_DIR}/examples/qwen3-30B/main.cpp"
        "${MK_SOURCE_DIR}/examples/moe_init_routing/tiling/*.cpp"
        "${MK_SOURCE_DIR}/examples/moe_compute_expert_tokens/tiling/*.cpp"
        "${MK_SOURCE_DIR}/examples/moe_compute_expert_tokens/tiling/*.cc"
        "${MK_SOURCE_DIR}/examples/swiglu_forward/tiling/*.cpp"
        "${MK_SOURCE_DIR}/examples/moe_finalize_routing_v2/tiling/*.cpp"
        "${MK_SOURCE_DIR}/examples/moe_gating_topk_softmax/tiling/*.cpp"
        "${MK_SOURCE_DIR}/examples/attn_gqa/tiling/*.cpp"
        "${MK_SOURCE_DIR}/examples/qwen3-30B/op/*.cpp"
        "${MK_SOURCE_DIR}/examples/fai/fai_tiling.cpp"
        "${MK_SOURCE_DIR}/examples/qwen3-30B/common/*.cpp"
        "${MK_SOURCE_DIR}/examples/qwen3-30B/graph/*.cpp"
)

## -------------------------- 步骤 2：单独定义 op_fai.cpp 路径，并标记为需要 Python 依赖--------------------------
#set(OP_FAI_DIR "${MK_SOURCE_DIR}/examples/qwen3-30B/op_fai")
## 2.2 收集 op_fai 目录下的源文件（仅 op_fai.cpp）
#file(GLOB OP_FAI_SOURCES "${OP_FAI_DIR}/*.cpp")
## 2.3 验证 op_fai 文件是否存在
#if(NOT OP_FAI_SOURCES OR NOT EXISTS "${OP_FAI_DIR}/op_fai.cpp")
#    message(FATAL_ERROR "op_fai 独立目录或文件不存在！请检查路径：${OP_FAI_DIR}")
#endif()
#message(STATUS "已找到 op_fai 独立目录：${OP_FAI_DIR}")
#message(STATUS "op_fai 源文件：${OP_FAI_SOURCES}")
#
# -------------------------- 步骤 3：创建目标（全局源文件 + op_fai 独立源文件）--------------------------
#add_executable(${TARGET_NAME} ${SOURCE_FILES} ${OP_FAI_SOURCES})

add_executable(${TARGET_NAME} ${SOURCE_FILES})
# 编译选项
target_compile_options(${TARGET_NAME} PRIVATE
        -O2
        -std=c++17
        -g
)

target_include_directories(${TARGET_NAME} PRIVATE
        "${ASCEND_TOOLKIT_HOME}/aarch64-linux/include"
        "${ASCEND_TOOLKIT_HOME}/tools/tikicpulib/lib/include"
        "${MK_INCLUDE_DIR}"
        "${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/experiment/msprof"
        "${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/aclnn/opdev"
        "${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/aclnn"
        "${MK_SOURCE_DIR}/examples/qwen3-30B/common"
        "${MK_SOURCE_DIR}/examples/qwen3-30B/op"
        "${MK_SOURCE_DIR}/examples/qwen3-30B/graph"
        "${MK_SOURCE_DIR}/examples/fai"
        "${MK_SOURCE_DIR}/examples/add_rms_norm/tiling"
        "${MK_SOURCE_DIR}/examples/rms_norm/tiling"
        "${MK_SOURCE_DIR}/examples/attn_gqa/tiling"
        "${MK_SOURCE_DIR}/examples/moe_compute_expert_tokens/tiling"
        "${MK_SOURCE_DIR}/examples/moe_finalize_routing_v2/tiling"
        "${MK_SOURCE_DIR}/examples/moe_gating_topk_softmax/tiling"
        "${MK_SOURCE_DIR}/examples/moe_init_routing/tiling"
        "${MK_SOURCE_DIR}/examples/swiglu_forward/tiling"
        "${MK_SOURCE_DIR}/examples/qwen3-30B/op_fai"
        "${MK_SOURCE_DIR}/examples/allreduce_shmem/tiling"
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

target_link_directories(${TARGET_NAME} PRIVATE
        "${ASCEND_TOOLKIT_HOME}/aarch64-linux/lib64"
        "${MK_OUTPUT_DIR}/lib"
        "/usr/local/Ascend/driver/lib64/common/"
        "${SHMEM_INSTALL_DIR}/shmem/lib"
        "${SHMEM_INSTALL_DIR}/memfabric_hybrid/lib"
)

target_link_libraries(${TARGET_NAME} PRIVATE
        ascendcl
        runtime
        mega
        stdc++
        nnopbase
        m
        platform
        tiling_api
        register
        ascendalog
        securec
        mf_smem
        mf_hybm_core
        shmem
)
# -------------------------- 步骤 5：仅为 op_fai.cpp 追加 Python/Conda 专属配置--------------------------
# 5.1 手动指定 Conda Python 和 numpy 路径（之前通过终端命令获取的实际路径）
set(CONDA_PYTHON_EXECUTABLE "/home/deepseek/opt/conda/bin/python3")
set(CONDA_PYTHON_INCLUDE "/home/deepseek/opt/conda/include/python3.13")  # 步骤 1 获得的 Python 头文件路径
set(CONDA_PYTHON_LIB_DIR "/home/deepseek/opt/conda/lib")  # 步骤 1 获得的 Python 库路径
set(CONDA_PYTHON_LIB "/home/deepseek/opt/conda/lib/libpython3.13.so")  # 步骤 1 获得的 Python 库文件
set(CONDA_NUMPY_INCLUDE "/home/deepseek/opt/conda/lib/python3.13/site-packages/numpy/_core/include")  # 步骤 1 获得的 numpy 头文件路径

# 5.2 为 op_fai.cpp 追加编译选项（如需要传递 Python 路径宏）
target_compile_options(${TARGET_NAME} PRIVATE
        -DPYTHONDIR="${CONDA_PYTHON_EXECUTABLE}"
        -DMK_SOURCE_DIR="${MK_SOURCE_DIR}"
)

# 5.3 为 op_fai.cpp 追加 Python 和 numpy 头文件路径（仅该文件能找到）
target_include_directories(${TARGET_NAME} PRIVATE
        ${CONDA_PYTHON_INCLUDE}
        ${CONDA_NUMPY_INCLUDE}
)

# 5.4 追加 Conda Python 库路径（确保链接时能找到 libpython3.13.so）
target_link_directories(${TARGET_NAME} PRIVATE
        ${CONDA_PYTHON_LIB_DIR}
)

# 5.5 链接 Conda Python 库（仅目标依赖，不影响其他文件）
target_link_libraries(${TARGET_NAME} PRIVATE
        ${CONDA_PYTHON_LIB}
)

# 5.6 （可选）Linux 运行时路径配置（避免 op_fai.cpp 运行时找不到 libpython3.13.so）
if(UNIX AND NOT APPLE)
    set_target_properties(${TARGET_NAME} PROPERTIES
        INSTALL_RPATH "${CONDA_PYTHON_LIB_DIR}:${ASCEND_TOOLKIT_HOME}/aarch64-linux/lib64"
        BUILD_WITH_INSTALL_RPATH ON
    )
endif()

set_target_properties(${TARGET_NAME} PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${BUILD_DIR}"
)

add_dependencies(${TARGET_NAME} build_libmega)

install(TARGETS ${TARGET_NAME}
        DESTINATION "${MK_OUTPUT_DIR}/examples/qwen3-30B"
)
message(STATUS "BUILD_KERNELS = ${BUILD_KERNELS}")
if(BUILD_KERNELS STREQUAL "ON")
    add_subdirectory(kernel)
endif()
