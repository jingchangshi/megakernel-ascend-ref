set(MOE_FINAL_ROUTING_CB_SRC ${MK_SOURCE_DIR}/examples/moe_finalize_routing_v2/cb.cpp)

add_library(moe_finalize_routing_cb SHARED ${MOE_FINAL_ROUTING_CB_SRC})

install(TARGETS moe_finalize_routing_cb
    LIBRARY DESTINATION ${MK_OUTPUT_DIR}/examples/moe_finalize_routing_v2
)

set(MOE_FINAL_ROUTING_DEMO_SRC
        ${MK_SOURCE_DIR}/examples/moe_finalize_routing_v2/moe_finalize_routing_demo.cpp
        ${MK_SOURCE_DIR}/examples/moe_finalize_routing_v2/tiling/*
)
set(MOE_FINAL_ROUTING_DEMO_FLAGS
    -g
    -O2
    --cce-aicore-arch=dav-c220-vec
    -x cce 
    -std=c++17
)

set(MOE_FINAL_ROUTING_DEMO_INCLUDE_DIR
    -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include 
    -I${ASCEND_TOOLKIT_HOME}/tools/tikicpulib/lib/include
    -I${MK_INCLUDE_DIR}
    -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/experiment/msprof
    -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/aclnn/opdev
)

set(MOE_FINAL_ROUTING_DEMO_LINK_DIR
    -L${ASCEND_TOOLKIT_HOME}/aarch64-linux/lib64
    -L${MK_OUTPUT_DIR}/lib
)

set(MOE_FINAL_ROUTING_DEMO_LINK_LIBRARIES
    -lascendcl -lruntime -lmega -lstdc++ -lnnopbase
)

set(MOE_FINAL_ROUTING_DEMO_EXE moe_final_routing_demo_exe)
set(MK_MOE_FINAL_ROUTING_BUILD_DIR ${MK_BUILD_DIR}/examples/moe_finalize_routing_v2)

add_custom_target(build_moe_final_routing_demo ALL
    COMMAND ${CCEC} ${MOE_FINAL_ROUTING_DEMO_FLAGS} ${MOE_FINAL_ROUTING_DEMO_INCLUDE_DIR} ${MOE_FINAL_ROUTING_DEMO_SRC}
            ${MOE_FINAL_ROUTING_DEMO_LINK_DIR} ${MOE_FINAL_ROUTING_DEMO_LINK_LIBRARIES} -o ${MOE_FINAL_ROUTING_DEMO_EXE}
    WORKING_DIRECTORY ${MK_MOE_FINAL_ROUTING_BUILD_DIR}
)

add_dependencies(build_moe_final_routing_demo build_libmega)

install(PROGRAMS ${MK_MOE_FINAL_ROUTING_BUILD_DIR}/${MOE_FINAL_ROUTING_DEMO_EXE}
    DESTINATION ${MK_OUTPUT_DIR}/examples/moe_finalize_routing_v2
)

set(MOE_FINAL_ROUTING_SRC ${MK_SOURCE_DIR}/examples/moe_finalize_routing_v2/kernel/moe_finalize_routing_v2.cpp)
set(MOE_FINAL_ROUTING_FLAGS
    -c 
    -O2
    -g 
    -x cce 
    -std=c++17
    --cce-aicore-only
    --cce-aicore-arch=dav-c220-vec
)

set(MOE_FINAL_ROUTING_INCLUDE_DIR
    -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw
    -I${ASCEND_TOOLKIT_HOME}/acllib/include
    -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/impl
    -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/interface
)

set(MOE_FINAL_ROUTING_OBJ ${MK_MOE_FINAL_ROUTING_BUILD_DIR}/moe_finalize_routing_demo.o)
add_custom_target(build_moe_final_routing_op ALL
    COMMAND ${CCEC} ${MOE_FINAL_ROUTING_FLAGS} ${MOE_FINAL_ROUTING_INCLUDE_DIR} -o ${MOE_FINAL_ROUTING_OBJ} ${MOE_FINAL_ROUTING_SRC}
    WORKING_DIRECTORY ${MK_MOE_FINAL_ROUTING_BUILD_DIR}
)

install(FILES ${MOE_FINAL_ROUTING_OBJ}
    DESTINATION ${MK_OUTPUT_DIR}/examples/moe_finalize_routing_v2
)

