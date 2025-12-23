add_subdirectory(kernel)

get_property(ALL_BUILD_TARGETS GLOBAL PROPERTY STANDARDKERNEL_BUILD_TARGETS)
get_property(ALL_LIB_TARGETS   GLOBAL PROPERTY STANDARDKERNEL_LIB_TARGETS)

set(BENCHMARK_SRC ${MK_SOURCE_DIR}/benchmark/main.cpp)

set(BENCHMARK_BUILD_DIR ${MK_BUILD_DIR}/benchmark)
file(MAKE_DIRECTORY ${BENCHMARK_BUILD_DIR})

set(BENCHMARK_EXE ${BENCHMARK_BUILD_DIR}/benchmark)

set(JSON_TOOL_HOME ${3RDPARTY_SRD_DIR}/json)
set(CSV_TOOL_HOME  ${3RDPARTY_SRD_DIR}/rapidcsv)

# ===== ccec 编译 + 链接参数 =====
set(BENCHMARK_CCEC_FLAGS
    -O2
    -std=c++17
)

set(BENCHMARK_INCLUDE_FLAGS
    -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include
    -I${ASCEND_TOOLKIT_HOME}/tools/tikicpulib/lib/include
    -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/experiment/msprof
    -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/aclnn/opdev
    -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/aclnn
    -I${JSON_TOOL_HOME}/include
    -I${CSV_TOOL_HOME}/src
)

set(BENCHMARK_LINK_DIR
    -L${ASCEND_TOOLKIT_HOME}/aarch64-linux/lib64
    -L${MK_OUTPUT_DIR}/lib
    -L${MK_BUILD_DIR}/benchmark   # libmegakernel.so 所在目录
)

set(BENCHMARK_LINK_LIBS
    -lascendcl
    -lruntime
    -lmega
    -lnnopbase
    -lmegakernel
    -lstdc++
    -lm
    ${ALL_LIB_TARGETS}
)

add_custom_command(
  OUTPUT ${BENCHMARK_EXE}
  COMMAND ${CCEC}
          ${BENCHMARK_CCEC_FLAGS}
          ${BENCHMARK_INCLUDE_FLAGS}
          ${BENCHMARK_SRC}
          ${BENCHMARK_LINK_DIR}
          ${BENCHMARK_LINK_LIBS}
          -Wl,-rpath,${MK_OUTPUT_DIR}/benchmark
        #   -Wl,-rpath,${MK_BUILD_DIR}/benchmark
          -o ${BENCHMARK_EXE}
  WORKING_DIRECTORY ${BENCHMARK_BUILD_DIR}
  DEPENDS
      ${BENCHMARK_SRC}
      build_libmega
      build_megakernel
      ${ALL_BUILD_TARGETS}
  VERBATIM
)

add_custom_target(benchmark ALL
  DEPENDS ${BENCHMARK_EXE}
)

install(PROGRAMS ${BENCHMARK_EXE}
  DESTINATION ${MK_OUTPUT_DIR}/benchmark/
)
