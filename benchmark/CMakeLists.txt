add_subdirectory(kernel)

get_property(ALL_BUILD_TARGETS GLOBAL PROPERTY STANDARDKERNEL_BUILD_TARGETS)
get_property(ALL_LIB_TARGETS   GLOBAL PROPERTY STANDARDKERNEL_LIB_TARGETS)

set(BENCHMARK_SRC ${MK_SOURCE_DIR}/benchmark/main.cpp)

add_executable(benchmark ${BENCHMARK_SRC})

target_compile_options(benchmark PRIVATE
    -O2
    # -g
    -std=c++17
)

set(JSON_TOOL_HOME ${3RDPARTY_SRD_DIR}/json)
set(CSV_TOOL_HOME ${3RDPARTY_SRD_DIR}/rapidcsv)

target_include_directories(benchmark PRIVATE
    ${ASCEND_TOOLKIT_HOME}/aarch64-linux/include
    ${ASCEND_TOOLKIT_HOME}/tools/tikicpulib/lib/include
    ${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/experiment/msprof
    ${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/aclnn/opdev
    ${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/aclnn
    ${JSON_TOOL_HOME}/include
    ${CSV_TOOL_HOME}/src
)

target_link_directories(benchmark PRIVATE
    ${ASCEND_TOOLKIT_HOME}/aarch64-linux/lib64
    ${MK_OUTPUT_DIR}/lib
    ${MK_BUILD_DIR}/benchmark         # libkernel.so 所在目录
)

target_link_libraries(benchmark PRIVATE
    ascendcl runtime mega stdc++ nnopbase megakernel ${ALL_LIB_TARGETS}
)

set_target_properties(benchmark PROPERTIES
    BUILD_RPATH "${KERNEL_BUILD_DIR}"             # 构建时 rpath
    INSTALL_RPATH "${MK_OUTPUT_DIR}/benchmark"    # 安装后 rpath
    RUNTIME_OUTPUT_DIRECTORY "${MK_BUILD_DIR}/benchmark"  # 二进制输出目录
)

add_dependencies(benchmark build_libmega build_megakernel ${ALL_BUILD_TARGETS})

install(TARGETS benchmark
    RUNTIME DESTINATION ${MK_OUTPUT_DIR}/benchmark/
)
