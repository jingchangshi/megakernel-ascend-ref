file(GLOB GRAPH_OPT_SRC optimizer/*.cpp)
add_library(mk_system_builder SHARED
    buffer/buffer_manager.cpp
    launch_planner.cpp
    graph/graph.cpp
    graph_cache.cpp
    memory_planner.cpp
    ${GRAPH_OPT_SRC}
    registry/op_builder.cpp
    registry/op_registry.cpp
    registry/op_schema.cpp
    registry/kernel_operator.cpp
    tiling/tile_graph_builder.cpp
    tiling/tile_graph_debug.cpp
    tiling/partition.cpp
    fusion/kernel_fusion.cpp
    fusion/static_fusion_cache.cpp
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
        "${MK_SOURCE_DIR}/blade/runtime/include"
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

include(CheckCXXCompilerFlag)
check_cxx_compiler_flag(
    "-mno-outline-atomics"
    SUPPORTS_MNO_OUTLINE_ATOMICS
)

if(SUPPORTS_MNO_OUTLINE_ATOMICS)
    target_compile_options(mk_system_builder PRIVATE -mno-outline-atomics)
endif()

target_compile_options(mk_system_builder PRIVATE
    -O2
    -std=c++17
    ${LIBMEGA_EXTRA_FLAGS}
)

set_target_properties(mk_system_builder PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    LIBRARY_OUTPUT_DIRECTORY "${MK_OUTPUT_DIR}/lib"
)

install(TARGETS mk_system_builder
    LIBRARY DESTINATION ${MK_OUTPUT_DIR}/lib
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

# Callbacks are loaded on AICPU, even when the builder itself runs on host.
# Use the same device toolchain as the manager for both native and x86 builds.
file(GLOB_RECURSE MK_CALLBACK_HEADERS CONFIGURE_DEPENDS
    "${MK_SOURCE_DIR}/blade/builder/include/*.h"
    "${MK_SOURCE_DIR}/examples/callbacks/*.h")

function(mk_add_callback CB_NAME CB_SRC)
    set(CB_SO_PATH "${CMAKE_CURRENT_BINARY_DIR}/lib${CB_NAME}.so")
    foreach(inc ${MK_CALLBACK_COMMON_INCLUDES})
        list(APPEND CB_INC_FLAGS "-I${inc}")
    endforeach()
    add_custom_command(
        OUTPUT ${CB_SO_PATH}
        COMMAND "${AICPU_MANAGER_GXX}"
                -O2 -fPIC -shared -std=c++17
                ${MK_AICPU_COMPILE_FLAGS}
                ${LIBMEGA_EXTRA_FLAGS}
                ${CB_INC_FLAGS}
                ${CB_SRC}
                -o ${CB_SO_PATH}
        DEPENDS ${CB_SRC} ${MK_CALLBACK_HEADERS} ${AICPU_MANAGER_GXX}
        COMMENT "Building AICPU callback ${CB_NAME}"
        VERBATIM
    )
    add_custom_target(${CB_NAME} ALL DEPENDS ${CB_SO_PATH})
    # Retain the previous cross-build target names for scripts.
    add_custom_target(build_${CB_NAME} DEPENDS ${CB_NAME})
    install(FILES ${CB_SO_PATH} DESTINATION ${MK_OUTPUT_DIR})
endfunction()

mk_add_callback(default_callback "${CMAKE_CURRENT_SOURCE_DIR}/launch_plan/callback.cpp")
mk_add_callback(print_callback "${MK_SOURCE_DIR}/examples/callbacks/print_callback/print_callback.cpp")
mk_add_callback(skip_inactive_callback "${MK_SOURCE_DIR}/examples/callbacks/skip_inactive_callback/skip_inactive_callback.cpp")
