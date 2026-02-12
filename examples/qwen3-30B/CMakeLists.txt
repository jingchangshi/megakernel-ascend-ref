set(MQ_OUTPUT_DIR ${MK_OUTPUT_DIR}/examples/qwen3-30B)
set(MOE_CB_SRC ${MK_SOURCE_DIR}/src/cb.cpp)

add_library(qwen3-30B_cb SHARED ${MOE_CB_SRC})

target_include_directories(qwen3-30B_cb PRIVATE
        "${ASCEND_TOOLKIT_HOME}/aarch64-linux/include"
        "${ASCEND_TOOLKIT_HOME}/tools/tikicpulib/lib/include"
        "${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/experiment/msprof"
        "${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/aclnn/opdev"
        "${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/aclnn"
        "${ASCEND_TOOLKIT_HOME}/include"
        "${ASCEND_TOOLKIT_HOME}/include/experiment/runtime"
        "${ASCEND_TOOLKIT_HOME}/include/experiment/msprof"
        "${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/interface"
        "${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw"
        "${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/impl"
)
target_compile_options(qwen3-30B_cb PRIVATE
        -O2
        -DENABLE_PROFILE
        ${LIBMEGA_EXTRA_FLAGS}
)
install(TARGETS qwen3-30B_cb
    LIBRARY DESTINATION ${MK_OUTPUT_DIR}/examples/qwen3-30B
)

# 生成lib文件给pybind使用
set(TARGET_NAME "qwen3_30B_mk")
set(BUILD_DIR "${MK_BUILD_DIR}/examples/qwen3-30B")
set(SHMEM_INSTALL_DIR /usr/local/Ascend/shmem/latest)

file(GLOB_RECURSE SOURCE_FILES
        # "${MK_SOURCE_DIR}/examples/qwen3-30B/main.cpp"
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
        # securec
        mf_smem
        mf_hybm_core
        shmem
)

set_target_properties(${TARGET_NAME} PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${BUILD_DIR}"
)

add_dependencies(${TARGET_NAME} build_libmega)

install(TARGETS ${TARGET_NAME}
        DESTINATION "${MK_OUTPUT_DIR}/examples/qwen3-30B"
)

# 生成可执行文件
set(EXE_NAME "test_qwen3_30B")

file(GLOB_RECURSE EXE_SOURCE_FILES
        "${MK_SOURCE_DIR}/examples/qwen3-30B/main.cpp"
)

add_executable(${EXE_NAME} ${EXE_SOURCE_FILES})

# 编译选项
target_compile_options(${EXE_NAME} PRIVATE
        -O2
        -std=c++17
        -g
        ${LIBMEGA_EXTRA_FLAGS}
)

target_include_directories(${EXE_NAME} PRIVATE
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

target_link_directories(${EXE_NAME} PRIVATE
        "${ASCEND_TOOLKIT_HOME}/aarch64-linux/lib64"
        "${MK_OUTPUT_DIR}/lib"
        "/usr/local/Ascend/driver/lib64/common/"
)

target_link_libraries(${EXE_NAME} PRIVATE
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
        #securec
        qwen3_30B_mk
)

set_target_properties(${EXE_NAME} PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${BUILD_DIR}"
)

add_dependencies(${EXE_NAME} build_libmega)

install(TARGETS ${EXE_NAME}
        DESTINATION "${MK_OUTPUT_DIR}/examples/qwen3-30B"
)

# pybind
list(APPEND CMAKE_PREFIX_PATH ${pybind11_DIR})
find_package(pybind11 REQUIRED)

pybind11_add_module(mega_pybind service.cpp)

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
)

target_compile_options(mega_pybind PRIVATE
        -O2
        -std=c++17
#        -g
        ${LIBMEGA_EXTRA_FLAGS}
)

target_link_libraries(mega_pybind PRIVATE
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
        #securec
        qwen3_30B_mk
)
add_dependencies(mega_pybind build_libmega)

install(TARGETS mega_pybind LIBRARY DESTINATION ${MQ_OUTPUT_DIR})
install(FILES ${MK_SOURCE_DIR}/accurary_compare.py DESTINATION ${MK_OUTPUT_DIR})
message(STATUS "BUILD_KERNELS = ${BUILD_KERNELS}")
if(BUILD_KERNELS STREQUAL "ON")
    add_subdirectory(kernel)
endif()
