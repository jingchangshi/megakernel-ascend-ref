set(MOE_CB_SRC ${MK_SOURCE_DIR}/src/cb.cpp)

add_library(moe_cb SHARED ${MOE_CB_SRC})

install(TARGETS moe_cb
    LIBRARY DESTINATION ${MK_OUTPUT_DIR}/examples/moe
)

set(MOE_TEST_SRC
        ${MK_SOURCE_DIR}/examples/moe/test_moe_demo.cpp
        ${MK_SOURCE_DIR}/examples/moe/moe_init_routing/tiling/*
        ${MK_SOURCE_DIR}/examples/moe/moe_compute_expert_tokens/tiling/*
        #${MK_SOURCE_DIR}/examples/moe_init_routing/v35/*
)
set(MOE_TEST_FLAGS
    -O2
    -g
    -x cce
    -std=c++17
    --cce-aicore-arch=dav-c220-vec
)

set(MOE_TEST_INCLUDE_DIR
        -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include
        -I${ASCEND_TOOLKIT_HOME}/tools/tikicpulib/lib/include
        -I${MK_INCLUDE_DIR}
        -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/experiment/msprof
        -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/aclnn/opdev
        -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/aclnn
)

set(MOE_TEST_LINK_DIR
        -L${ASCEND_TOOLKIT_HOME}/aarch64-linux/lib64
        -L${MK_OUTPUT_DIR}/lib
        -L/usr/local/Ascend/driver/lib64/common/
)

set(MOE_TEST_LINK_LIBRARIES
        -lascendcl -lruntime -lmega -lstdc++ -lnnopbase -lm
        -lplatform -ltiling_api -lregister -lascendalog -lsecurec
)

set(MOE_TEST_EXE test_moe)
set(MOE_TEST_BUILD_DIR ${MK_BUILD_DIR}/examples/moe)

add_custom_target(build_test_moe ALL
    COMMAND ${CCEC} ${MOE_TEST_FLAGS} ${MOE_TEST_INCLUDE_DIR} ${MOE_TEST_LINK_DIR}
            ${MOE_TEST_LINK_LIBRARIES} -o ${MOE_TEST_EXE} ${MOE_TEST_SRC}
    WORKING_DIRECTORY ${MOE_TEST_BUILD_DIR}
)

add_dependencies(build_test_moe build_libmega)

install(PROGRAMS ${MOE_TEST_BUILD_DIR}/${MOE_TEST_EXE}
        DESTINATION ${MK_OUTPUT_DIR}/examples/moe
)

# moe_init_routing 算子

set(MOE_INIT_KERNEL_SRC ${MK_SOURCE_DIR}/examples/moe/moe_init_routing/moe_init_routing_apt.cpp)

set(MOE_INIT_KERNEL_FLAGS
        -c
        -O2
        -g
        -x cce
        -std=c++17
        --cce-aicore-only
        --cce-aicore-arch=dav-c220-vec
)

set(MOE_INIT_KERNEL_INCLUDE_DIR
        -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw
        -I${ASCEND_TOOLKIT_HOME}/acllib/include
        -I${ASCEND_TOOLKIT_HOME}/
        -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/impl
        -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/interface
        -I${MK_SOURCE_DIR}/examples/moe/moe_init_routing/kernel/
        -I${MK_SOURCE_DIR}/examples/moe/moe_init_routing/tiling/
        -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/aclnn/opdev
        -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/aclnn
)

set(MOE_INIT_KERNEL_OBJ ${MOE_TEST_BUILD_DIR}/moe_init_routing.o)
add_custom_target(build_moe_init_routing ALL
        COMMAND ${CCEC} ${MOE_INIT_KERNEL_FLAGS} ${MOE_INIT_KERNEL_INCLUDE_DIR} -o ${MOE_INIT_KERNEL_OBJ} ${MOE_INIT_KERNEL_SRC}
        WORKING_DIRECTORY ${MOE_TEST_BUILD_DIR}
)

install(FILES ${MOE_INIT_KERNEL_OBJ}
        DESTINATION ${MK_OUTPUT_DIR}/examples/moe
)

#moe_compute_expert_tokens 算子

set(MOE_COMPUTE_EXPERT_TOKENS_KERNEL_SRC ${MK_SOURCE_DIR}/examples/moe/moe_compute_expert_tokens/kernel/moe_compute_expert_tokens.cpp)
set(MOE_COMPUTE_EXPERT_TOKENS_KERNEL_FLAGS
        -c
        -O2
        -g
        -x cce
        -std=c++17
        --cce-aicore-only
        --cce-aicore-arch=dav-c220-vec
        --cce-enable-print
)

set(MOE_COMPUTE_EXPERT_TOKENS_KERNEL_INCLUDE_DIR
        -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw
        -I${ASCEND_TOOLKIT_HOME}/acllib/include
        -I${ASCEND_TOOLKIT_HOME}/
        -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/impl
        -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/interface
        -I${CATLASS_MK_SRC_DIR}/3rdparty/catlass/include
)

set(MOE_COMPUTE_EXPERT_TOKENS_KERNEL_OBJ ${MOE_TEST_BUILD_DIR}/moe_compute_expert_tokens.o)
add_custom_target(build_tile_moe_compute_expert_tokens_op ALL
        COMMAND ${CCEC} ${MOE_COMPUTE_EXPERT_TOKENS_KERNEL_FLAGS} ${MOE_COMPUTE_EXPERT_TOKENS_KERNEL_INCLUDE_DIR} -o ${MOE_COMPUTE_EXPERT_TOKENS_KERNEL_OBJ} ${MOE_COMPUTE_EXPERT_TOKENS_KERNEL_SRC}
        WORKING_DIRECTORY ${MOE_TEST_BUILD_DIR}
)

install(FILES ${MOE_COMPUTE_EXPERT_TOKENS_KERNEL_OBJ}
        DESTINATION ${MK_OUTPUT_DIR}/examples/moe
)

# grouped matmul
set(GROUPED_MATMUL_KERNEL_SRC ${MK_SOURCE_DIR}/examples/grouped_matmul/tiled_grouped_matmul_op.cpp)
set(GROUPED_MATMUL_KERNEL_FLAGS
    -c
    -O2
    -g
    -x cce
    -std=c++17
    --cce-aicore-only
    --cce-aicore-arch=dav-c220-cube
)

set(CATLASS_MK_SRC_DIR ${3RDPARTY_SRD_DIR}/test/tileops)
set(GROUPED_MATMUL_KERNEL_INCLUDE_DIR
    -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw
    -I${ASCEND_TOOLKIT_HOME}/acllib/include
    -I${ASCEND_TOOLKIT_HOME}/
    -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/impl
    -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/interface
    -I${CATLASS_MK_SRC_DIR}/3rdparty/catlass/include
)

set(GROUPED_MATMUL_KERNEL_OBJ ${MOE_TEST_BUILD_DIR}/tiled_grouped_matmul_op.o)
add_custom_target(build_tiled_grouped_matmul_op ALL
    COMMAND ${CCEC} ${GROUPED_MATMUL_KERNEL_FLAGS} ${GROUPED_MATMUL_KERNEL_INCLUDE_DIR} -o ${GROUPED_MATMUL_KERNEL_OBJ} ${GROUPED_MATMUL_KERNEL_SRC}
    WORKING_DIRECTORY ${MOE_TEST_BUILD_DIR}
)

install(FILES ${GROUPED_MATMUL_KERNEL_OBJ}
    DESTINATION ${MK_OUTPUT_DIR}/examples/moe
)