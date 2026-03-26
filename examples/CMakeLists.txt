function(mk_add_example EXAMPLE_NAME)
    set(EXAMPLE_SRC ${CMAKE_CURRENT_SOURCE_DIR}/${EXAMPLE_NAME}.cpp)

    set(${EXAMPLE_NAME}_FLAGS
        -O2
        -g
        -xcce
        -std=c++17
    )

    set(${EXAMPLE_NAME}_INCLUDE_DIR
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
        -I${MK_INCLUDE_DIR}
        -I${MK_SOURCE_DIR}
    )

    set(${EXAMPLE_NAME}_EXE ${EXAMPLE_NAME}_exe)
    set(${EXAMPLE_NAME}_BUILD_DIR ${MK_BUILD_DIR}/examples)

    file(MAKE_DIRECTORY ${${EXAMPLE_NAME}_BUILD_DIR})

    add_custom_target(build_${EXAMPLE_NAME} ALL
        COMMAND ${CCEC} ${${EXAMPLE_NAME}_FLAGS}
            ${${EXAMPLE_NAME}_INCLUDE_DIR}
            -L${ASCEND_TOOLKIT_HOME}/aarch64-linux/lib64
            -L${MK_OUTPUT_DIR}/lib
            -L${CMAKE_BINARY_DIR}/system/src/atrt
            -L${CMAKE_BINARY_DIR}/system/src/core
            -L${CMAKE_BINARY_DIR}/operators
            -Wl,-rpath,${CMAKE_BINARY_DIR}/system/src/core
            -lascendcl -lruntime -lmega -lstdc++ -lnnopbase
            -lasrtc -lascendalog -lacl_rtc
            -lascend_dump -lascendc_runtime
            -lmk_operators
            -lmk_system_atrt
            -o ${${EXAMPLE_NAME}_EXE} ${EXAMPLE_SRC}
        WORKING_DIRECTORY ${${EXAMPLE_NAME}_BUILD_DIR}
        VERBATIM
    )

    add_dependencies(build_${EXAMPLE_NAME}
        build_libmega
        mk_operators
        mk_system_atrt
    )

    install(PROGRAMS ${${EXAMPLE_NAME}_BUILD_DIR}/${${EXAMPLE_NAME}_EXE}
        DESTINATION ${MK_OUTPUT_DIR}/examples
    )
endfunction()

mk_add_example(matmul)