function(build_moe_finalize_routing_v2 target_name install_path)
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

set(MOE_FINAL_ROUTING_OBJ ${MOE_TEST_BUILD_DIR}/${target_name}.o)
add_custom_target(build_${target_name} ALL
        COMMAND ${CCEC} ${MOE_FINAL_ROUTING_FLAGS} ${MOE_FINAL_ROUTING_INCLUDE_DIR} -o ${MOE_FINAL_ROUTING_OBJ} ${MOE_FINAL_ROUTING_SRC}
        WORKING_DIRECTORY ${MOE_TEST_BUILD_DIR}
)

install(FILES ${MOE_FINAL_ROUTING_OBJ}
        DESTINATION ${MK_OUTPUT_DIR}/${install_path}
)

ENDFUNCTION()