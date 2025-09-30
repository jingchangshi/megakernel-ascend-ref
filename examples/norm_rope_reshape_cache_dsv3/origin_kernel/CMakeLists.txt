set(ORIGIN_DEMO_SRC 
    ${MK_SOURCE_DIR}/examples/norm_rope_reshape_cache_dsv3/origin_kernel/origin_norm_rope_reshape_cache_demo.cpp
    ${MK_SOURCE_DIR}/examples/norm_rope_reshape_cache_dsv3/tiling/*
)
set(ORIGIN_DEMO_FLAGS
    -g
    -O2
    --cce-aicore-arch=dav-c220-vec
    -x cce
    -std=c++17
)

set(ORIGIN_DEMO_INCLUDE_DIR
    -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include 
    -I${ASCEND_TOOLKIT_HOME}/tools/tikicpulib/lib/include
    -I${MK_INCLUDE_DIR}
    -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/experiment/msprof
    -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/aclnn/opdev
    -I${MK_SOURCE_DIR}/mki/include
)

set(ORIGIN_DEMO_LINK_DIR
    -L${ASCEND_TOOLKIT_HOME}/aarch64-linux/lib64
    -L${MK_OUTPUT_DIR}/lib
    -L/usr/local/Ascend/driver/lib64/common/
)

set(ORIGIN_DEMO_LINK_LIBRARIES
    -lascendcl -lruntime -lstdc++ -lnnopbase
    -lplatform -ltiling_api -lregister -lascendalog -lsecurec -lm
)

set(ORIGIN_DEMO_EXE origin_demo_exe)
set(MK_ORIGIN_BUILD_DIR ${MK_BUILD_DIR}/examples/norm_rope_reshape_cache_dsv3/origin_kernel)

add_custom_target(build_origin_demo ALL
    COMMAND ${CCEC} ${ORIGIN_DEMO_FLAGS} ${ORIGIN_DEMO_INCLUDE_DIR} ${ORIGIN_DEMO_SRC} 
            ${ORIGIN_DEMO_LINK_DIR} ${ORIGIN_DEMO_LINK_LIBRARIES} -o ${ORIGIN_DEMO_EXE}
    WORKING_DIRECTORY ${MK_ORIGIN_BUILD_DIR}
)


install(PROGRAMS ${MK_ORIGIN_BUILD_DIR}/${ORIGIN_DEMO_EXE}
    DESTINATION ${MK_OUTPUT_DIR}/examples/norm_rope_reshape_cache_dsv3/origin_kernel
)

set(ORIGIN_SRC ${MK_SOURCE_DIR}/examples/norm_rope_reshape_cache_dsv3/origin_kernel/origin_norm_rope_reshape_cache_kernel.cpp)
set(ORIGIN_FLAGS
    -c 
    -O2
    -g 
    -x cce 
    -std=c++17
    --cce-aicore-only
    --cce-aicore-arch=dav-c220-vec
)

set(ORIGIN_INCLUDE_DIR
    -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw
    -I${ASCEND_TOOLKIT_HOME}/acllib/include
    -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/impl
    -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/interface
)

set(ORIGIN_OBJ ${MK_ORIGIN_BUILD_DIR}/origin_kernel.o)
add_custom_target(build_norm_origin ALL
    COMMAND ${CCEC} ${ORIGIN_FLAGS} ${ORIGIN_INCLUDE_DIR} -o ${ORIGIN_OBJ} ${ORIGIN_SRC}
    WORKING_DIRECTORY ${MK_DEMO_BUILD_DIR}
)

install(FILES ${ORIGIN_OBJ}
    DESTINATION ${MK_OUTPUT_DIR}/examples/norm_rope_reshape_cache_dsv3/origin_kernel
)

