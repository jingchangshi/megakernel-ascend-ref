file(GLOB GRAPH_OPT_SRC optimizer/*.cpp)
add_library(mk_system_builder
    buffer/buffer_manager.cpp
    launch_planner.cpp
    graph/graph.cpp
    graph_cache.cpp
    memory_planner.cpp
    ${GRAPH_OPT_SRC}
    registry/op_builder.cpp
    registry/op_registry.cpp
    registry/op_schema.cpp
    tiling/tile_graph_builder.cpp
    tiling/tile_graph_debug.cpp
    tiling/partition.cpp
    fusion/kernel_fusion.cpp
)

if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64")
    set(ARCH_PREFIX "aarch64-linux")
    set(CROSS_COMPILE ON)
else()
    set(ARCH_PREFIX "x86_64-linux")
    set(CROSS_COMPILE OFF)
endif()

set_target_properties(mk_system_builder PROPERTIES
    POSITION_INDEPENDENT_CODE ON
)

target_include_directories(mk_system_builder
    PUBLIC
        "${MK_SOURCE_DIR}/blade/builder/include"
        "${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/pkg_inc/runtime/runtime"
        "${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/include"
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}"
)

target_compile_definitions(mk_system_builder
    PRIVATE
        MK_BUILD_DIR="${PROJECT_BINARY_DIR}"
        MK_PROJECT_SOURCE_DIR="${MK_SOURCE_DIR}"
        ASCEND_TOOLKIT_HOME="${ASCEND_TOOLKIT_HOME}"
        TRDPARTY_SRC_DIR="${3RDPARTY_SRC_DIR}"
)

target_compile_options(mk_system_builder PRIVATE
    -O2
    -std=c++17
    ${LIBMEGA_EXTRA_FLAGS}
)

set_target_properties(mk_system_builder PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    LIBRARY_OUTPUT_DIRECTORY "${MK_OUTPUT_DIR}/lib"
)

set(MK_CALLBACK_COMMON_INCLUDES
    "${MK_SOURCE_DIR}/blade/builder/include"
    "${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/include"
    "${ASCEND_TOOLKIT_HOME}/tools/tikicpulib/lib/include"
    "${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/include/experiment/msprof"
    "${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/include/experiment/msprof/toolchain"
    "${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/include/aclnn/opdev"
    "${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/include/aclnn"
    "${ASCEND_TOOLKIT_HOME}/include"
    "${ASCEND_TOOLKIT_HOME}/include/experiment/runtime"
    "${ASCEND_TOOLKIT_HOME}/include/experiment/msprof"
    "${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/interface"
    "${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw"
    "${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/impl"
    "${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/pkg_inc/runtime/runtime"
    "${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/tikcpp/tikcfw"
)

set(CB_SRC "${CMAKE_CURRENT_SOURCE_DIR}/launch_plan/callback.cpp")
set(CB_TARGET "default_callback")

if(NOT EXISTS "${CB_SRC}")
    message(FATAL_ERROR "Callback source not found: ${CB_SRC}")
endif()

add_library(${CB_TARGET} SHARED ${CB_SRC})

target_compile_options(${CB_TARGET}
    PRIVATE
        -O2
)

target_include_directories(${CB_TARGET}
    PRIVATE
        ${MK_CALLBACK_COMMON_INCLUDES}
)

target_link_libraries(${CB_TARGET}
    PRIVATE
        mk_system_builder
)

install(TARGETS ${CB_TARGET}
    LIBRARY DESTINATION ${MK_OUTPUT_DIR}
)