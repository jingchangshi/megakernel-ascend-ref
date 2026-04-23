add_library(mk_system_atrt
    buffer/buffer_manager.cpp
    launch_planner.cpp
    graph/graph.cpp
    graph_cache.cpp
    memory_planner.cpp
    optimizer/op_graph_optimizer.cpp
    optimizer/tile_graph_optimizer.cpp
    registry/op_builder.cpp
    registry/op_registry.cpp
    registry/op_schema.cpp
    runtime/callback.cpp
    runtime/cb_ctx.cpp
    tiling/tile_graph_builder.cpp
    tiling/tile_graph_debug.cpp
    tiling/partition.cpp
    fusion/kernel_fusion.cpp
)

set_target_properties(mk_system_atrt PROPERTIES
    POSITION_INDEPENDENT_CODE ON
)

target_include_directories(mk_system_atrt
    PUBLIC
        "${MK_SOURCE_DIR}/system/include"
        "${ASCEND_TOOLKIT_HOME}/aarch64-linux/pkg_inc/runtime/runtime"
        "${ASCEND_TOOLKIT_HOME}/aarch64-linux/include"
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}"
)

target_compile_definitions(mk_system_atrt
    PRIVATE
        MK_BUILD_DIR="${PROJECT_BINARY_DIR}"
        MK_PROJECT_SOURCE_DIR="${MK_SOURCE_DIR}"
        ASCEND_TOOLKIT_HOME="${ASCEND_TOOLKIT_HOME}"
        TRDPARTY_SRC_DIR="${3RDPARTY_SRC_DIR}"
)