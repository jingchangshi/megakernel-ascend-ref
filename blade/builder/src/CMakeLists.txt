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

set(CB_SRC "${CMAKE_CURRENT_SOURCE_DIR}/launch_plan/callback.cpp")
set(CB_TARGET "default_callback")

if(NOT CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64")
    message(STATUS "Cross-compiling ${CB_TARGET} for aarch64 (x86 host)")

    get_filename_component(CB_SRC_ABS "${CB_SRC}" ABSOLUTE)
    set(CB_SO_PATH "${CMAKE_CURRENT_BINARY_DIR}/lib${CB_TARGET}.so")

    foreach(inc ${MK_CALLBACK_COMMON_INCLUDES})
        list(APPEND CB_INC_FLAGS "-I${inc}")
    endforeach()

    add_custom_command(
        OUTPUT ${CB_SO_PATH}
        COMMAND "${AARCH64_CROSS_CXX}"
                #${AARCH64_CROSS_B_FLAGS}
                -O2 -fPIC -shared -std=c++17
                #-static-libstdc++ -static-libgcc
                ${LIBMEGA_EXTRA_FLAGS}
                ${CB_INC_FLAGS}
                ${CB_SRC_ABS}
                -o ${CB_SO_PATH}
        DEPENDS ${CB_SRC_ABS}
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        COMMENT "Cross-compiling ${CB_TARGET} for aarch64 (x86 host)"
        VERBATIM
    )

    add_custom_target(build_${CB_TARGET} ALL
        DEPENDS ${CB_SO_PATH}
    )

    install(FILES ${CB_SO_PATH}
        DESTINATION ${MK_OUTPUT_DIR}
    )
else()
    add_library(${CB_TARGET} SHARED ${CB_SRC})

    target_compile_options(${CB_TARGET}
        PRIVATE
            -O2
            ${LIBMEGA_EXTRA_FLAGS}
    )

    target_include_directories(${CB_TARGET}
        PRIVATE
            ${MK_CALLBACK_COMMON_INCLUDES}
    )

    install(TARGETS ${CB_TARGET}
        LIBRARY DESTINATION ${MK_OUTPUT_DIR}
    )
endif()


function(mk_add_callback CB_NAME)
    set(CB_SRC "${MK_SOURCE_DIR}/examples/callbacks/${CB_NAME}/${CB_NAME}.cpp")
    set(CB_TARGET "${CB_NAME}")

    foreach(inc ${MK_CALLBACK_COMMON_INCLUDES})
        list(APPEND CB_INC_FLAGS "-I${inc}")
    endforeach()
    if(NOT CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64")
        message(STATUS "Cross-compiling ${CB_TARGET} for aarch64 (x86 host)")

        get_filename_component(CB_SRC_ABS "${CB_SRC}" ABSOLUTE)
        set(CB_SO_PATH "${CMAKE_CURRENT_BINARY_DIR}/lib${CB_TARGET}.so")
        add_custom_command(
            OUTPUT ${CB_SO_PATH}
            COMMAND "${AARCH64_CROSS_CXX}"
                    #${AARCH64_CROSS_B_FLAGS}
                    -O2 -fPIC -shared -std=c++17
                    #-static-libstdc++ -static-libgcc
                    ${LIBMEGA_EXTRA_FLAGS}
                    ${CB_INC_FLAGS}
                    ${CB_SRC_ABS}
                    -o ${CB_SO_PATH}
            DEPENDS ${CB_SRC_ABS}
            WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
            COMMENT "Cross-compiling ${CB_TARGET} for aarch64 (x86 host)"
            VERBATIM
        )

        add_custom_target(build_${CB_TARGET} ALL
            DEPENDS ${CB_SO_PATH}
        )

        install(FILES ${CB_SO_PATH}
            DESTINATION ${MK_OUTPUT_DIR}
        )
    else()
        add_library(${CB_TARGET} SHARED ${CB_SRC})

        target_compile_options(${CB_TARGET}
            PRIVATE
                -O2
                ${LIBMEGA_EXTRA_FLAGS}
        )

        target_include_directories(${CB_TARGET}
            PRIVATE
                ${MK_CALLBACK_COMMON_INCLUDES}
        )

        install(TARGETS ${CB_TARGET}
            LIBRARY DESTINATION ${MK_OUTPUT_DIR}
        )
    endif()
endfunction()

mk_add_callback(print_callback)
mk_add_callback(skip_inactive_callback)