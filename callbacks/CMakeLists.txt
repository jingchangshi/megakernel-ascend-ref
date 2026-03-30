# callbacks/CMakeLists.txt

set(MK_CALLBACK_OUTPUT_DIR "${MK_OUTPUT_DIR}/callbacks")

set(MK_CALLBACK_COMMON_COMPILE_OPTIONS
    -O2
    ${LIBMEGA_EXTRA_FLAGS}
)

set(MK_CALLBACK_COMMON_INCLUDES
    "${MK_SOURCE_DIR}/system/include"
    "${CMAKE_CURRENT_SOURCE_DIR}"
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
    "${ASCEND_TOOLKIT_HOME}/aarch64-linux/pkg_inc/runtime/runtime"
    "${ASCEND_TOOLKIT_HOME}/aarch64-linux/tikcpp/tikcfw"
)

function(mk_add_callback CB_NAME)
    set(CB_SRC "${CMAKE_CURRENT_SOURCE_DIR}/${CB_NAME}.cpp")
    set(CB_TARGET "${CB_NAME}")

    if(NOT EXISTS "${CB_SRC}")
        message(FATAL_ERROR "Callback source not found: ${CB_SRC}")
    endif()

    add_library(${CB_TARGET} SHARED ${CB_SRC})

    target_compile_options(${CB_TARGET}
        PRIVATE
            ${MK_CALLBACK_COMMON_COMPILE_OPTIONS}
    )

    target_include_directories(${CB_TARGET}
        PRIVATE
            ${MK_CALLBACK_COMMON_INCLUDES}
    )

    target_link_libraries(${CB_TARGET}
        PRIVATE
            mk_system_atrt
    )

    install(TARGETS ${CB_TARGET}
        LIBRARY DESTINATION ${MK_CALLBACK_OUTPUT_DIR}
    )
endfunction()

# mk_add_callback(skip_inactive)
# mk_add_callback(swizzle_barrier)
mk_add_callback(default_callback)
mk_add_callback(print_callback)