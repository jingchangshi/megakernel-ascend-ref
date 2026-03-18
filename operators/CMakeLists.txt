add_library(mk_operators)

target_include_directories(mk_operators
    PUBLIC
        "${PROJECT_SOURCE_DIR}"
        "${PROJECT_SOURCE_DIR}/system/include"
)

target_link_libraries(mk_operators
    PUBLIC
        mk_system_atrt
)

set(MK_OPERATOR_OUTPUT_DIR "${MK_OUTPUT_DIR}/operators")

set(MK_CCE_COMMON_INCLUDES
    -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw
    -I${ASCEND_TOOLKIT_HOME}/acllib/include
    -I${ASCEND_TOOLKIT_HOME}/
    -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/impl
    -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/interface
    -I${3RDPARTY_SRD_DIR}/catlass/include
)

set(MK_CCE_COMMON_FLAGS
    -c
    -O2
    -x cce
    -std=c++17
    --cce-aicore-only
)

function(mk_add_operator OP_NAME ARCH_KIND)
    if(ARCH_KIND STREQUAL "cube")
        set(KERNEL_ARCH "dav-c220-cube")
    elseif(ARCH_KIND STREQUAL "vec")
        set(KERNEL_ARCH "dav-c220-vec")
    elseif(ARCH_KIND STREQUAL "mix")
        set(KERNEL_ARCH "dav-c220")
    else()
        message(FATAL_ERROR "Unknown ARCH_KIND=${ARCH_KIND}, expected cube/vec/mix")
    endif()

    set(REGISTER_SRC "${CMAKE_CURRENT_SOURCE_DIR}/register_${OP_NAME}.cpp")
    set(KERNEL_SRC   "${CMAKE_CURRENT_SOURCE_DIR}/kernel/${OP_NAME}.cpp")
    set(KERNEL_OBJ   "${CMAKE_CURRENT_BINARY_DIR}/${OP_NAME}.o")

    target_sources(mk_operators
        PRIVATE
            ${REGISTER_SRC}
    )

    add_custom_command(
        OUTPUT ${KERNEL_OBJ}
        COMMAND ${CCEC}
                ${MK_CCE_COMMON_FLAGS}
                --cce-aicore-arch=${KERNEL_ARCH}
                ${MK_CCE_COMMON_INCLUDES}
                -o ${KERNEL_OBJ}
                ${KERNEL_SRC}
        DEPENDS ${KERNEL_SRC}
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        COMMENT "Building ${OP_NAME} kernel object: ${KERNEL_OBJ}"
        VERBATIM
    )

    add_custom_target(build_${OP_NAME}_kernel ALL
        DEPENDS ${KERNEL_OBJ}
    )

    install(FILES ${KERNEL_OBJ}
        DESTINATION ${MK_OPERATOR_OUTPUT_DIR}/${OP_NAME}
    )
endfunction()

add_subdirectory(matmul)