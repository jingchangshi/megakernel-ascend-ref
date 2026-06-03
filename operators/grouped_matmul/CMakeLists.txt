set(OP_NAME grouped_matmul)
set(KERNEL_ARCH "dav-c220-cube")

set(REGISTER_SRC "${CMAKE_CURRENT_SOURCE_DIR}/register_grouped_matmul.cpp")
file(GLOB TILING_SRC "${CMAKE_CURRENT_SOURCE_DIR}/tiling/*.cpp")
set(KERNEL_SRC "${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/tiled_grouped_matmul_op.cpp")

set(KERNEL_TMP_OBJ "${CMAKE_CURRENT_BINARY_DIR}/${OP_NAME}.tmp.o")
set(KERNEL_OBJ "${CMAKE_CURRENT_BINARY_DIR}/${OP_NAME}.o")

target_sources(mk_operators
    PRIVATE
        ${REGISTER_SRC}
        ${TILING_SRC}
)

add_custom_command(
    OUTPUT ${KERNEL_OBJ}
    COMMAND ${CCEC}
            ${MK_CCE_COMMON_FLAGS}
            --cce-aicore-arch=${KERNEL_ARCH}
            ${MK_CCE_COMMON_INCLUDES}
            -o ${KERNEL_TMP_OBJ}
            ${KERNEL_SRC}
    COMMAND ${ASCEND_LD}
            -m aicorelinux
            -Ttext=0
            -static
            -o ${KERNEL_OBJ}
            ${KERNEL_TMP_OBJ}
    DEPENDS ${KERNEL_SRC}
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    COMMENT "Building ${OP_NAME} kernel object: ${KERNEL_OBJ}"
    VERBATIM
)

add_custom_target(build_${OP_NAME}_kernel ALL
    DEPENDS ${KERNEL_OBJ}
)

install(FILES ${KERNEL_OBJ}
    DESTINATION ${MK_OUTPUT_DIR}/operators/${OP_NAME}
)
