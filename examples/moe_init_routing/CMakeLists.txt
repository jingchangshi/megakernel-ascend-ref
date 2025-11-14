set(MOE_INIT_CB_SRC ${MK_SOURCE_DIR}/src/cb.cpp)

add_library(moe_init_cb SHARED ${MOE_INIT_CB_SRC})

install(TARGETS moe_init_cb
    LIBRARY DESTINATION ${MK_OUTPUT_DIR}/examples/moe_init_routing
)

set(MOE_INIT_TEST_SRC
        ${MK_SOURCE_DIR}/examples/moe_init_routing/test_moe_init_routing.cpp
        ${MK_SOURCE_DIR}/examples/moe_init_routing/tiling/*
        #${MK_SOURCE_DIR}/examples/moe_init_routing/v35/*
)
set(MOE_INIT_TEST_FLAGS
    -O2
    -g
    -x cce
    -std=c++17
    --cce-aicore-arch=dav-c220-vec
)

set(MOE_INIT_TEST_INCLUDE_DIR
        -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include
        -I${ASCEND_TOOLKIT_HOME}/tools/tikicpulib/lib/include
        -I${MK_INCLUDE_DIR}
        -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/experiment/msprof
        -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/aclnn/opdev
        -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/aclnn
)

set(MOE_INIT_TEST_LINK_DIR
        -L${ASCEND_TOOLKIT_HOME}/aarch64-linux/lib64
        -L${MK_OUTPUT_DIR}/lib
        -L/usr/local/Ascend/driver/lib64/common/
)

set(MOE_INIT_TEST_LINK_LIBRARIES
        -lascendcl -lruntime -lmega -lstdc++ -lnnopbase -lm
        -lplatform -ltiling_api -lregister -lascendalog -lsecurec
)

set(MOE_INIT_TEST_EXE test_moe_init)
set(MOE_INIT_TEST_BUILD_DIR ${MK_BUILD_DIR}/examples/moe_init_routing)

add_custom_target(build_test_moe_init ALL
    COMMAND ${CCEC} ${MOE_INIT_TEST_FLAGS} ${MOE_INIT_TEST_INCLUDE_DIR} ${MOE_INIT_TEST_LINK_DIR}
            ${MOE_INIT_TEST_LINK_LIBRARIES} -o ${MOE_INIT_TEST_EXE} ${MOE_INIT_TEST_SRC}
    WORKING_DIRECTORY ${MOE_INIT_TEST_BUILD_DIR}
)

add_dependencies(build_test_moe_init build_libmega)

install(PROGRAMS ${MOE_INIT_TEST_BUILD_DIR}/${MOE_INIT_TEST_EXE}
        DESTINATION ${MK_OUTPUT_DIR}/examples/moe_init_routing
)

set(MOE_INIT_KERNEL_SRC ${MK_SOURCE_DIR}/examples/moe_init_routing/moe_init_routing_apt.cpp)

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
        -I${MK_SOURCE_DIR}/examples/moe_init_routing/kernel/
        -I${MK_SOURCE_DIR}/examples/moe_init_routing/tiling/
        -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/aclnn/opdev
        -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/aclnn
)

set(MOE_INIT_KERNEL_OBJ ${MK_DEMO_BUILD_DIR}/moe_init_routing.o)
add_custom_target(build_moe_init_routing ALL
        COMMAND ${CCEC} ${MOE_INIT_KERNEL_FLAGS} ${MOE_INIT_KERNEL_INCLUDE_DIR} -o ${MOE_INIT_KERNEL_OBJ} ${MOE_INIT_KERNEL_SRC}
        WORKING_DIRECTORY ${MK_DEMO_BUILD_DIR}
)

install(FILES ${MOE_INIT_KERNEL_OBJ}
        DESTINATION ${MK_OUTPUT_DIR}/examples/moe_init_routing
)

# block sort算子 
set(MOE_BLOCK_SORT_KERNEL_SRC ${MK_SOURCE_DIR}/examples/moe_init_routing/moe_block_sort.cpp)
set(MOE_BLOCK_SORT_KERNEL_OBJ ${MK_DEMO_BUILD_DIR}/moe_block_sort.o)
add_custom_target(build_moe_block_sort ALL
        COMMAND ${CCEC} ${MOE_INIT_KERNEL_FLAGS} ${MOE_INIT_KERNEL_INCLUDE_DIR} -o ${MOE_BLOCK_SORT_KERNEL_OBJ} ${MOE_BLOCK_SORT_KERNEL_SRC}
        WORKING_DIRECTORY ${MK_DEMO_BUILD_DIR}
)

install(FILES ${MOE_BLOCK_SORT_KERNEL_OBJ}
        DESTINATION ${MK_OUTPUT_DIR}/examples/moe_init_routing
)

# merge sort算子 
set(MOE_MERGE_SORT_KERNEL_SRC ${MK_SOURCE_DIR}/examples/moe_init_routing/moe_merge_sort.cpp)
set(MOE_MERGE_SORT_KERNEL_OBJ ${MK_DEMO_BUILD_DIR}/moe_merge_sort.o)
add_custom_target(build_moe_merge_sort ALL
        COMMAND ${CCEC} ${MOE_INIT_KERNEL_FLAGS} ${MOE_INIT_KERNEL_INCLUDE_DIR} -o ${MOE_MERGE_SORT_KERNEL_OBJ} ${MOE_MERGE_SORT_KERNEL_SRC}
        WORKING_DIRECTORY ${MK_DEMO_BUILD_DIR}
)

install(FILES ${MOE_MERGE_SORT_KERNEL_OBJ}
        DESTINATION ${MK_OUTPUT_DIR}/examples/moe_init_routing
)

# merge sort out算子 
set(MOE_MERGE_SORT_OUT_KERNEL_SRC ${MK_SOURCE_DIR}/examples/moe_init_routing/moe_merge_sort_out.cpp)
set(MOE_MERGE_SORT_OUT_KERNEL_OBJ ${MK_DEMO_BUILD_DIR}/moe_merge_sort_out.o)
add_custom_target(build_moe_merge_sort_out ALL
        COMMAND ${CCEC} ${MOE_INIT_KERNEL_FLAGS} ${MOE_INIT_KERNEL_INCLUDE_DIR} -o ${MOE_MERGE_SORT_OUT_KERNEL_OBJ} ${MOE_MERGE_SORT_OUT_KERNEL_SRC}
        WORKING_DIRECTORY ${MK_DEMO_BUILD_DIR}
)

install(FILES ${MOE_MERGE_SORT_OUT_KERNEL_OBJ}
        DESTINATION ${MK_OUTPUT_DIR}/examples/moe_init_routing
)

# src_to_dst算子 
set(MOE_SRC_TO_DST_KERNEL_SRC ${MK_SOURCE_DIR}/examples/moe_init_routing/moe_src_to_dst.cpp)
set(MOE_SRC_TO_DST_KERNEL_OBJ ${MK_DEMO_BUILD_DIR}/moe_src_to_dst.o)
add_custom_target(build_moe_src_to_dst ALL
        COMMAND ${CCEC} ${MOE_INIT_KERNEL_FLAGS} ${MOE_INIT_KERNEL_INCLUDE_DIR} -o ${MOE_SRC_TO_DST_KERNEL_OBJ} ${MOE_SRC_TO_DST_KERNEL_SRC}
        WORKING_DIRECTORY ${MK_DEMO_BUILD_DIR}
)

install(FILES ${MOE_SRC_TO_DST_KERNEL_OBJ}
        DESTINATION ${MK_OUTPUT_DIR}/examples/moe_init_routing
)

# gather out算子 
set(MOE_GATHER_OUT_KERNEL_SRC ${MK_SOURCE_DIR}/examples/moe_init_routing/moe_gather_out.cpp)
set(MOE_GATHER_OUT_KERNEL_OBJ ${MK_DEMO_BUILD_DIR}/moe_gather_out.o)
add_custom_target(build_moe_gather_out ALL
        COMMAND ${CCEC} ${MOE_INIT_KERNEL_FLAGS} ${MOE_INIT_KERNEL_INCLUDE_DIR} -o ${MOE_GATHER_OUT_KERNEL_OBJ} ${MOE_GATHER_OUT_KERNEL_SRC}
        WORKING_DIRECTORY ${MK_DEMO_BUILD_DIR}
)

install(FILES ${MOE_GATHER_OUT_KERNEL_OBJ}
        DESTINATION ${MK_OUTPUT_DIR}/examples/moe_init_routing
)