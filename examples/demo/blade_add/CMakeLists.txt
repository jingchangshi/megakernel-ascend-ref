set(MK_CCE_COMMON_DEFINES
    -DCATLASS_ARCH=2201
)
set(SHMEM_INSTALL_DIR "$ENV{SHMEM_HOME_PATH}")
message("OP SHMEM_INSTALL_DIR:${SHMEM_INSTALL_DIR}")

set(MK_CCE_COMMON_INCLUDES
    -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw
    -I${ASCEND_TOOLKIT_HOME}/acllib/include
    -I${ASCEND_TOOLKIT_HOME}
    -I${ASCEND_TOOLKIT_HOME}/include
    -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/impl
    -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/interface
    -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/pkg_inc/runtime/runtime
    -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include
    -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/aclnn/opdev
    -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/tikcpp/tikcfw
    -I${3RDPARTY_SRC_DIR}/catlass/include
    -I${ASCEND_TOOLKIT_HOME}/opp/built-in/op_impl/ai_core/tbe/impl/ascendc/common/catlass/include
    -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/graph/
    -I${SHMEM_INSTALL_DIR}/shmem/include
    -I${SHMEM_INSTALL_DIR}/memfabric_hybrid/include/smem/device
    -I${SHMEM_INSTALL_DIR}/shmem/src/device
)

set(MK_CCE_COMMON_FLAGS
    -c
    -O2
    -xcce
    -std=c++17
    --cce-aicore-only
    -Wno-macro-redefined
    #-D__ENABLE_ASCENDC_PRINTF__
    #-DASCENDC_DUMP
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
    set(KERNEL_SRC "${CMAKE_CURRENT_SOURCE_DIR}/${OP_NAME}.cpp")

    set(KERNEL_TMP_OBJ "${CMAKE_CURRENT_BINARY_DIR}/${OP_NAME}.tmp.o")

    set(KERNEL_OBJ "${CMAKE_CURRENT_BINARY_DIR}/${OP_NAME}.o")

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
                ${MK_CCE_COMMON_DEFINES}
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
        DESTINATION ${MK_OUTPUT_DIR}/examples/operators/${OP_NAME}
    )
endfunction()

function(mk_add_example EXAMPLE_NAME)
    set(EXAMPLE_SRC ${CMAKE_CURRENT_SOURCE_DIR}/${EXAMPLE_NAME}.cpp)

    set(${EXAMPLE_NAME}_FLAGS
        -O2
        -xcce
        -std=c++17
    )

    set(${EXAMPLE_NAME}_INCLUDE_DIR
        -I${MK_SOURCE_DIR}/blade/builder/include
        -I${MK_SOURCE_DIR}/blade/runtime/include
        -I${MK_SOURCE_DIR}/examples/callbacks
        -I${CMAKE_CURRENT_SOURCE_DIR}
        -I${ASCEND_TOOLKIT_HOME}
        -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include
        -I${ASCEND_TOOLKIT_HOME}/tools/tikicpulib/lib/include
        -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/experiment/msprof
        -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/aclnn/opdev
        -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/aclnn
        -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw
        -I${ASCEND_TOOLKIT_HOME}/acllib/include
        -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/impl
        -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/interface
        -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/pkg_inc
        -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/tikcpp/tikcfw
    )

    set(${EXAMPLE_NAME}_EXE "${CMAKE_CURRENT_BINARY_DIR}/${EXAMPLE_NAME}_exe")

    set(RPATH_VALUE "\$ORIGIN:${MK_OUTPUT_DIR}/lib:${CMAKE_BINARY_DIR}/blade/runtime/core:${CMAKE_CURRENT_SOURCE_DIR}")

    add_custom_command(
        OUTPUT ${${EXAMPLE_NAME}_EXE}

        COMMAND ${CCEC}
            ${${EXAMPLE_NAME}_FLAGS}
            ${${EXAMPLE_NAME}_INCLUDE_DIR}
            ${EXAMPLE_SRC}

            -L${ASCEND_TOOLKIT_HOME}/aarch64-linux/lib64
            -L${MK_OUTPUT_DIR}/lib
            -L${CMAKE_BINARY_DIR}/blade/builder/src
            -L${CMAKE_BINARY_DIR}/blade/runtime
            -L${CMAKE_BINARY_DIR}/examples/operators
            -L${CMAKE_CURRENT_BINARY_DIR}
            -L${CMAKE_CURRENT_SOURCE_DIR}

            -Wl,--disable-new-dtags
            -Wl,-rpath,${RPATH_VALUE}

            -Wl,--whole-archive
            -lmk_operators
            -Wl,--no-whole-archive

            -lmk_system_builder
            -lascendcl
            -lruntime
            -lmega
            -lstdc++
            -lnnopbase
            -lm
            -lasrtc
            -lascendalog
            -lacl_rtc
            -lascend_dump
            -lascendc_runtime

            -o ${${EXAMPLE_NAME}_EXE}

        DEPENDS
            ${EXAMPLE_SRC}
            build_libmega
            mk_operators
            mk_system_builder

        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        COMMENT "Building ${EXAMPLE_NAME} executable: ${${EXAMPLE_NAME}_EXE}"
        VERBATIM
    )

    add_custom_target(build_${EXAMPLE_NAME} ALL
        DEPENDS ${${EXAMPLE_NAME}_EXE}
    )

    install(PROGRAMS ${${EXAMPLE_NAME}_EXE}
        DESTINATION ${MK_OUTPUT_DIR}/examples/operators/add
    )
endfunction()

mk_add_operator(add vec)

mk_add_example(main)
