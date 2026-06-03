function(mk_add_example EXAMPLE_NAME)
    set(EXAMPLE_SRC ${CMAKE_CURRENT_SOURCE_DIR}/${EXAMPLE_NAME}.cpp)

    set(${EXAMPLE_NAME}_FLAGS
        -O2
        -g
        -xcce
        -std=c++17
    )

    set(MK_BUILD_DIR ${CMAKE_BINARY_DIR})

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

    set(RPATH_VALUE "\$ORIGIN/../lib:${CMAKE_BINARY_DIR}/system/src/core")

    add_custom_target(build_${EXAMPLE_NAME} ALL
        COMMAND ${CCEC} ${${EXAMPLE_NAME}_FLAGS}
            ${${EXAMPLE_NAME}_INCLUDE_DIR}
            ${EXAMPLE_SRC}
            -L${ASCEND_TOOLKIT_HOME}/aarch64-linux/lib64
            -L${MK_OUTPUT_DIR}/lib
            -L${CMAKE_BINARY_DIR}/system/src/atrt
            -L${CMAKE_BINARY_DIR}/system/src/core
            -L${CMAKE_BINARY_DIR}/operators
            -Wl,--disable-new-dtags
            -Wl,-rpath,${RPATH_VALUE}
            -Wl,--whole-archive -lmk_operators -Wl,--no-whole-archive
            -lmk_system_atrt
            -lascendcl -lruntime -lmega -lstdc++ -lnnopbase -lm
            -lasrtc -lascendalog -lacl_rtc
            -lascend_dump -lascendc_runtime
            -o ${${EXAMPLE_NAME}_EXE}
        WORKING_DIRECTORY ${${EXAMPLE_NAME}_BUILD_DIR}
        VERBATIM
    )

    add_dependencies(build_${EXAMPLE_NAME}
        build_libmega
        mk_operators
        mk_system_atrt
    )
endfunction()

mk_add_example(matmul)
mk_add_example(grouped_matmul)
mk_add_example(add_rms_norm)
mk_add_example(rms_norm)
mk_add_example(gather_v2)
mk_add_example(swiglu_forward)
mk_add_example(rope)
mk_add_example(reshape_and_cache_nd)
mk_add_example(moe_init_routing)
mk_add_example(moe_finalize_routing_v2)
mk_add_example(moe_compute_expert_tokens)
mk_add_example(moe_gating_topk_softmax)
mk_add_example(mega_fai)
mk_add_example(all_reduce)
mk_add_example(all_gather)
add_subdirectory(qwen3-30B)