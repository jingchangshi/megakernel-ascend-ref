add_library(mk_operators)
set_target_properties(mk_operators PROPERTIES POSITION_INDEPENDENT_CODE ON)

target_include_directories(mk_operators
    PUBLIC
        "${MK_SOURCE_DIR}/blade/builder/include"
        "${MK_SOURCE_DIR}/blade/runtime/include"
        "${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/graph/"
)

target_compile_options(mk_operators
    PRIVATE
        ${LIBMEGA_EXTRA_FLAGS}
)

target_link_libraries(mk_operators
    PUBLIC
        mk_system_builder
)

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
    # -D__ENABLE_ASCENDC_PRINTF__
    # -DASCENDC_DUMP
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

    set(REGISTER_SRC "${CMAKE_CURRENT_SOURCE_DIR}/${OP_NAME}/register/register_${OP_NAME}.cpp")
    file(GLOB TILING_SRC "${CMAKE_CURRENT_SOURCE_DIR}/${OP_NAME}/register/op_host/*.cpp")
    set(KERNEL_SRC "${CMAKE_CURRENT_SOURCE_DIR}/${OP_NAME}/register/op_kernel/${OP_NAME}.cpp")
    file(GLOB KERNEL_HEADERS "${CMAKE_CURRENT_SOURCE_DIR}/${OP_NAME}/register/op_kernel/*.hpp")

    set(KERNEL_TMP_OBJ "${CMAKE_CURRENT_BINARY_DIR}/${OP_NAME}/register/${OP_NAME}.tmp.o")

    set(KERNEL_OBJ "${CMAKE_CURRENT_BINARY_DIR}/${OP_NAME}/register/${OP_NAME}.o")

    target_sources(mk_operators
        PRIVATE
            ${REGISTER_SRC}
            ${TILING_SRC}
    )

    add_custom_command(
        OUTPUT ${KERNEL_OBJ}

        COMMAND ${CMAKE_COMMAND} -E make_directory
            "${CMAKE_CURRENT_BINARY_DIR}/${OP_NAME}/register"
        
        COMMAND ${CCEC}
                ${MK_CCE_COMMON_FLAGS}
                ${LIBMEGA_EXTRA_FLAGS}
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
        DEPENDS ${KERNEL_SRC} ${KERNEL_HEADERS}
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
    set(EXAMPLE_SRC ${CMAKE_CURRENT_SOURCE_DIR}/${EXAMPLE_NAME}/${EXAMPLE_NAME}.cpp)

    set(${EXAMPLE_NAME}_FLAGS
        # -g
        -O2
        -xcce
        -std=c++17
    )

    set(MK_BUILD_DIR ${CMAKE_BINARY_DIR})

    set(${EXAMPLE_NAME}_INCLUDE_DIR
        -I${MK_SOURCE_DIR}/blade/builder/include
        -I${MK_SOURCE_DIR}/blade/runtime/include
        -I${MK_SOURCE_DIR}/examples/callbacks
        -I${CMAKE_CURRENT_SOURCE_DIR}/${EXAMPLE_NAME}/register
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

    set(${EXAMPLE_NAME}_EXE ${EXAMPLE_NAME}_exe)
    set(${EXAMPLE_NAME}_BUILD_DIR ${MK_BUILD_DIR}/examples/operators)

    file(MAKE_DIRECTORY ${${EXAMPLE_NAME}_BUILD_DIR})

    set(RPATH_VALUE "\$ORIGIN/../lib:${CMAKE_BINARY_DIR}/blade/runtime/core")

    add_custom_target(build_${EXAMPLE_NAME} ALL
        COMMAND ${CCEC} ${${EXAMPLE_NAME}_FLAGS}
            ${${EXAMPLE_NAME}_INCLUDE_DIR}
            ${EXAMPLE_SRC}
            -L${ASCEND_TOOLKIT_HOME}/aarch64-linux/lib64
            -L${MK_OUTPUT_DIR}/lib
            -L${CMAKE_BINARY_DIR}/blade/builder/src
            -L${CMAKE_BINARY_DIR}/blade/runtime
            -L${CMAKE_BINARY_DIR}/examples/operators
            -Wl,--disable-new-dtags
            -Wl,-rpath,${RPATH_VALUE}
            -Wl,--whole-archive -lmk_operators -Wl,--no-whole-archive
            -lmk_system_builder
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
        mk_system_builder
    )
endfunction()
# all_reduce 和 all_gather 需要 shmem
set(SHMEM_INSTALL_DIR $ENV{SHMEM_HOME_PATH})
message("SHMEM_INSTALL_DIR:${SHMEM_INSTALL_DIR}")
if(SHMEM_INSTALL_DIR)
    # 自定义目标和 add_custom_target 共用 shmem
    set(SHMEM_INC_FLAGS
            -I${SHMEM_INSTALL_DIR}/shmem/include
            -I${SHMEM_INSTALL_DIR}/shmem/include/host
            -I${SHMEM_INSTALL_DIR}/shmem/include/host_device
            -I${SHMEM_INSTALL_DIR}/shmem/include/device
    )
    set(SHMEM_LIB_FLAGS
            -L${SHMEM_INSTALL_DIR}/shmem/lib
            -lshmem
    )
endif()

function(mk_add_example_with_shmem EXAMPLE_NAME)

    set(MK_BUILD_DIR ${CMAKE_BINARY_DIR})


    set(EXAMPLE_SRC ${CMAKE_CURRENT_SOURCE_DIR}/${EXAMPLE_NAME}/${EXAMPLE_NAME}.cpp)
    set(MK_BUILD_DIR ${CMAKE_BINARY_DIR})

    set(${EXAMPLE_NAME}_EXE ${EXAMPLE_NAME}_exe)
    set(${EXAMPLE_NAME}_BUILD_DIR ${MK_BUILD_DIR}/examples/operators)
    file(MAKE_DIRECTORY ${${EXAMPLE_NAME}_BUILD_DIR})
    set(RPATH_VALUE "\$ORIGIN/../lib:${CMAKE_BINARY_DIR}/blade/runtime/core")

    add_custom_target(build_${EXAMPLE_NAME} ALL
            COMMAND ${CCEC} -O2 -g -xcce -std=c++17
            -I${MK_SOURCE_DIR}/blade/builder/include
            -I${MK_SOURCE_DIR}/blade/runtime/include
            -I${MK_SOURCE_DIR}/examples/callbacks
            -I${CMAKE_CURRENT_SOURCE_DIR}/${EXAMPLE_NAME}/register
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
            ${SHMEM_INC_FLAGS}
            ${EXAMPLE_SRC}
            -L${ASCEND_TOOLKIT_HOME}/aarch64-linux/lib64
            -L${MK_OUTPUT_DIR}/lib
            -L${CMAKE_BINARY_DIR}/blade/builder/src
            -L${CMAKE_BINARY_DIR}/blade/runtime
            -L${CMAKE_BINARY_DIR}/examples/operators
            ${SHMEM_LIB_FLAGS}
            -Wl,--disable-new-dtags
            -Wl,-rpath,${RPATH_VALUE}
            -Wl,--whole-archive -lmk_operators -Wl,--no-whole-archive
            -lmk_system_builder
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
            mk_system_builder
    )
endfunction()

mk_add_operator(matmul cube)
mk_add_operator(grouped_matmul cube)
mk_add_operator(add_rms_norm vec)
mk_add_operator(rms_norm vec)
mk_add_operator(gather_v2 vec)
mk_add_operator(swiglu_forward vec)
mk_add_operator(rope vec)
mk_add_operator(reshape_and_cache_nd vec)
mk_add_operator(moe_init_routing vec)
mk_add_operator(moe_finalize_routing_v2 vec)
mk_add_operator(moe_compute_expert_tokens vec)
mk_add_operator(moe_gating_topk_softmax vec)
mk_add_operator(flash_attention_infer mix)
# mk_add_operator(all_reduce vec)
# mk_add_operator(all_gather vec)
mk_add_operator(rain_fusion_attention mix)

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
mk_add_example(flash_attention_infer)
mk_add_example(rain_fusion_attention)
# mk_add_example_with_shmem(all_reduce)
# mk_add_example_with_shmem(all_gather)
